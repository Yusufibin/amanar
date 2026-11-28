//! Anomalies thermiques : points chauds NASA FIRMS (VIIRS/MODIS), regroupement DBSCAN, persistance.

use crate::geo::{BBox, LonLat, haversine_m};
use crate::http::HttpClient;
use chrono::{Duration, NaiveDate, NaiveTime};
use serde::Serialize;
use std::collections::{BTreeSet, HashMap};

#[derive(Debug, thiserror::Error)]
pub enum ThermalError {
    #[error("CSV FIRMS invalide : {0}")]
    Csv(String),
    #[error("FIRMS : {0}")]
    Api(String),
    #[error(transparent)]
    Http(#[from] crate::http::HttpError),
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Hotspot {
    pub pos: LonLat,
    pub date: NaiveDate,
    pub time: Option<NaiveTime>,
    /// Puissance radiative du feu (MW).
    pub frp: f64,
    /// Température de brillance (K) : bright_ti4 (VIIRS) ou brightness (MODIS).
    pub brightness: f64,
    /// Confiance normalisée 0..1 (VIIRS l/n/h → 0.3/0.6/0.9 ; MODIS 0-100 → /100).
    pub confidence: f64,
    pub night: bool,
    pub satellite: String,
    pub source: String,
}

fn conf(s: &str) -> f64 {
    match s.trim().to_ascii_lowercase().as_str() {
        "l" | "low" => 0.3,
        "n" | "nominal" => 0.6,
        "h" | "high" => 0.9,
        other => other
            .parse::<f64>()
            .map(|v| (v / 100.0).clamp(0.0, 1.0))
            .unwrap_or(0.5),
    }
}

/// Analyse un CSV FIRMS (API « area » ou export d'archive), VIIRS ou MODIS.
pub fn parse_firms_csv(text: &str, source: &str) -> Result<Vec<Hotspot>, ThermalError> {
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if !trimmed.to_ascii_lowercase().starts_with("latitude") && !trimmed.contains(',') {
        return Err(ThermalError::Api(
            trimmed.lines().next().unwrap_or("").to_string(),
        ));
    }
    let mut rdr = csv::ReaderBuilder::new()
        .flexible(true)
        .trim(csv::Trim::All)
        .from_reader(text.as_bytes());
    let headers = rdr
        .headers()
        .map_err(|e| ThermalError::Csv(e.to_string()))?
        .clone();
    let col = |names: &[&str]| {
        names
            .iter()
            .find_map(|n| headers.iter().position(|h| h.eq_ignore_ascii_case(n)))
    };
    let (Some(ilat), Some(ilon), Some(idate)) =
        (col(&["latitude"]), col(&["longitude"]), col(&["acq_date"]))
    else {
        return Err(ThermalError::Csv(format!(
            "colonnes latitude/longitude/acq_date absentes : {headers:?}"
        )));
    };
    let itime = col(&["acq_time"]);
    let ifrp = col(&["frp"]);
    let ibright = col(&["bright_ti4", "brightness"]);
    let iconf = col(&["confidence"]);
    let idn = col(&["daynight"]);
    let isat = col(&["satellite"]);
    let mut out = Vec::new();
    for (line, rec) in rdr.records().enumerate() {
        let rec = rec.map_err(|e| ThermalError::Csv(format!("ligne {} : {e}", line + 2)))?;
        let get = |i: Option<usize>| i.and_then(|i| rec.get(i)).unwrap_or("");
        let (Ok(lat), Ok(lon)) = (
            get(Some(ilat)).parse::<f64>(),
            get(Some(ilon)).parse::<f64>(),
        ) else {
            continue;
        };
        let Ok(date) = NaiveDate::parse_from_str(get(Some(idate)), "%Y-%m-%d") else {
            continue;
        };
        let time = {
            let t = get(itime);
            let t = format!("{:0>4}", t.trim());
            NaiveTime::parse_from_str(&t, "%H%M").ok()
        };
        out.push(Hotspot {
            pos: LonLat::new(lon, lat),
            date,
            time,
            frp: get(ifrp).parse().unwrap_or(0.0),
            brightness: get(ibright).parse().unwrap_or(f64::NAN),
            confidence: conf(get(iconf)),
            night: get(idn).eq_ignore_ascii_case("N"),
            satellite: get(isat).to_string(),
            source: source.to_string(),
        });
    }
    Ok(out)
}

pub const FIRMS_API: &str = "https://firms.modaps.eosdis.nasa.gov/api/area/csv";

/// Télécharge les points chauds FIRMS sur une emprise et une période (requêtes de 5 jours max).
pub fn fetch_firms(
    http: &HttpClient,
    base: &str,
    map_key: &str,
    sources: &[String],
    bbox: &BBox,
    start: NaiveDate,
    end: NaiveDate,
) -> Result<Vec<Hotspot>, ThermalError> {
    let mut all = Vec::new();
    for src in sources {
        let mut day = start;
        while day <= end {
            let span = ((end - day).num_days() + 1).clamp(1, 5);
            let url = format!(
                "{base}/{map_key}/{src}/{:.5},{:.5},{:.5},{:.5}/{span}/{day}",
                bbox.min_lon, bbox.min_lat, bbox.max_lon, bbox.max_lat
            );
            let text = http.get_text(&url)?;
            match parse_firms_csv(&text, src) {
                Ok(h) => all.extend(h),
                Err(ThermalError::Api(msg)) if msg.to_ascii_lowercase().contains("invalid") => {
                    return Err(ThermalError::Api(format!("{src} : {msg}")));
                }
                Err(e) => log::warn!("FIRMS {src} {day} : {e}"),
            }
            day += Duration::days(span);
        }
    }
    Ok(dedupe(
        all.into_iter()
            .filter(|h| bbox.contains(h.pos) && h.date >= start && h.date <= end)
            .collect(),
    ))
}

/// Supprime les doublons (même source, même date/heure, même position à 1e-4°).
pub fn dedupe(mut v: Vec<Hotspot>) -> Vec<Hotspot> {
    let mut seen = std::collections::HashSet::new();
    v.retain(|h| {
        seen.insert((
            h.satellite.clone(),
            h.date,
            h.time,
            (h.pos.lon * 1e4).round() as i64,
            (h.pos.lat * 1e4).round() as i64,
        ))
    });
    v
}

/// DBSCAN géographique (distance haversine) avec index en grille. Renvoie un label par point
/// (None = bruit).
pub fn dbscan(points: &[LonLat], eps_m: f64, min_pts: usize) -> Vec<Option<usize>> {
    let n = points.len();
    let mut labels: Vec<Option<usize>> = vec![None; n];
    if n == 0 {
        return labels;
    }
    let cell_deg = (eps_m / 111_320.0).max(1e-9);
    let max_lat = points
        .iter()
        .map(|p| p.lat.abs())
        .fold(0.0, f64::max)
        .min(85.0);
    let cell_lon = cell_deg / max_lat.to_radians().cos();
    let key = |p: &LonLat| {
        (
            (p.lon / cell_lon).floor() as i64,
            (p.lat / cell_deg).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, p) in points.iter().enumerate() {
        grid.entry(key(p)).or_default().push(i);
    }
    let region = |i: usize| -> Vec<usize> {
        let (kx, ky) = key(&points[i]);
        let mut out = Vec::new();
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(c) = grid.get(&(kx + dx, ky + dy)) {
                    out.extend(
                        c.iter()
                            .copied()
                            .filter(|&j| haversine_m(points[i], points[j]) <= eps_m),
                    );
                }
            }
        }
        out
    };
    let mut visited = vec![false; n];
    let mut cluster = 0usize;
    for i in 0..n {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        let nb = region(i);
        if nb.len() < min_pts {
            continue;
        }
        labels[i] = Some(cluster);
        let mut queue = nb;
        let mut qi = 0;
        while qi < queue.len() {
            let j = queue[qi];
            qi += 1;
            if labels[j].is_none() {
                labels[j] = Some(cluster);
            }
            if visited[j] {
                continue;
            }
            visited[j] = true;
            let nb2 = region(j);
            if nb2.len() >= min_pts {
                queue.extend(nb2);
            }
        }
        cluster += 1;
    }
    labels
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub enum ThermalPattern {
    /// Détections répétées, nocturnes, faible FRP, sur une petite zone : activité humaine persistante
    /// (foyers, groupes électrogènes, orpaillage, torchères…).
    PersistentLowIntensity,
    /// Grande étendue et/ou forte FRP sur peu de jours : feu de brousse / brûlis agricole probable.
    WildfireLikely,
    Indeterminate,
}

#[derive(Debug, Clone, Serialize)]
pub struct ThermalCluster {
    pub id: usize,
    pub centroid: LonLat,
    pub detections: usize,
    pub distinct_days: usize,
    pub first: NaiveDate,
    pub last: NaiveDate,
    pub max_frp: f64,
    pub mean_frp: f64,
    pub night_fraction: f64,
    /// Rayon maximal autour du centroïde (m).
    pub radius_m: f64,
    pub pattern: ThermalPattern,
    /// Score de persistance 0..1 (jours distincts, nuit, faible dispersion).
    pub persistence: f64,
}

pub fn cluster_hotspots(hs: &[Hotspot], eps_m: f64, min_pts: usize) -> Vec<ThermalCluster> {
    let pts: Vec<LonLat> = hs.iter().map(|h| h.pos).collect();
    let labels = dbscan(&pts, eps_m, min_pts);
    let mut groups: HashMap<usize, Vec<&Hotspot>> = HashMap::new();
    for (h, l) in hs.iter().zip(labels) {
        if let Some(l) = l {
            groups.entry(l).or_default().push(h);
        }
    }
    let mut out: Vec<ThermalCluster> = groups
        .into_values()
        .map(|g| {
            let n = g.len() as f64;
            let centroid = LonLat::new(
                g.iter().map(|h| h.pos.lon).sum::<f64>() / n,
                g.iter().map(|h| h.pos.lat).sum::<f64>() / n,
            );
            let days: BTreeSet<NaiveDate> = g.iter().map(|h| h.date).collect();
            let max_frp = g.iter().map(|h| h.frp).fold(0.0, f64::max);
            let mean_frp = g.iter().map(|h| h.frp).sum::<f64>() / n;
            let night_fraction = g.iter().filter(|h| h.night).count() as f64 / n;
            let radius_m = g
                .iter()
                .map(|h| haversine_m(centroid, h.pos))
                .fold(0.0, f64::max);
            let distinct_days = days.len();
            let span_days = (*days.last().unwrap() - *days.first().unwrap()).num_days() + 1;
            let pattern = if distinct_days >= 3 && mean_frp < 15.0 && radius_m < 1500.0 {
                ThermalPattern::PersistentLowIntensity
            } else if (radius_m > 3000.0 || max_frp > 50.0) && span_days <= 7 {
                ThermalPattern::WildfireLikely
            } else {
                ThermalPattern::Indeterminate
            };
            let persistence = ((distinct_days as f64 / 10.0).min(1.0) * 0.6
                + night_fraction * 0.2
                + (1.0 - (radius_m / 3000.0).min(1.0)) * 0.2)
                .clamp(0.0, 1.0);
            ThermalCluster {
                id: 0,
                centroid,
                detections: g.len(),
                distinct_days,
                first: *days.first().unwrap(),
                last: *days.last().unwrap(),
                max_frp,
                mean_frp,
                night_fraction,
                radius_m,
                pattern,
                persistence,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        b.persistence
            .partial_cmp(&a.persistence)
            .unwrap()
            .then(b.detections.cmp(&a.detections))
    });
    for (i, c) in out.iter_mut().enumerate() {
        c.id = i + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIIRS: &str = "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight
15.50123,2.40211,330.5,0.39,0.36,2026-03-01,0130,N,VIIRS,n,2.0NRT,290.1,3.2,N
15.50150,2.40230,331.0,0.39,0.36,2026-03-02,0124,N,VIIRS,h,2.0NRT,291.0,2.1,N
not_a_number,2.4,1,1,1,2026-03-02,0124,N,VIIRS,h,2.0NRT,291.0,2.1,N
15.501,2.402,329.9,0.39,0.36,2026-03-05,1312,N,VIIRS,l,2.0NRT,300.0,4.0,D
";

    const MODIS: &str = "latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_t31,frp,daynight
14.1,1.2,320.1,1.0,1.0,2026-01-10,1030,Terra,MODIS,85,6.1NRT,300.2,25.5,D
";

    #[test]
    fn analyse_viirs() {
        let h = parse_firms_csv(VIIRS, "VIIRS_SNPP_NRT").unwrap();
        assert_eq!(h.len(), 3, "ligne invalide ignorée");
        assert_eq!(h[0].date.to_string(), "2026-03-01");
        assert_eq!(h[0].time.unwrap().to_string(), "01:30:00");
        assert!(h[0].night && !h[2].night);
        assert_eq!(h[1].confidence, 0.9);
        assert_eq!(h[2].confidence, 0.3);
        assert_eq!(h[0].frp, 3.2);
        assert_eq!(h[0].brightness, 330.5);
    }

    #[test]
    fn analyse_modis_et_erreurs() {
        let h = parse_firms_csv(MODIS, "MODIS_NRT").unwrap();
        assert_eq!(h[0].confidence, 0.85);
        assert_eq!(h[0].brightness, 320.1);
        assert!(parse_firms_csv("", "x").unwrap().is_empty());
        assert!(matches!(
            parse_firms_csv("Invalid MAP_KEY.", "x"),
            Err(ThermalError::Api(_))
        ));
        assert!(matches!(
            parse_firms_csv("a,b\n1,2\n", "x"),
            Err(ThermalError::Csv(_))
        ));
        // en-tête seul
        assert!(
            parse_firms_csv("latitude,longitude,acq_date\n", "x")
                .unwrap()
                .is_empty()
        );
        // heure sur 3 chiffres (ex. 0045 → "45")
        let h = parse_firms_csv(
            "latitude,longitude,acq_date,acq_time\n1,2,2026-01-01,45\n",
            "x",
        )
        .unwrap();
        assert_eq!(h[0].time.unwrap().to_string(), "00:45:00");
    }

    #[test]
    fn dedoublonnage() {
        let mut h = parse_firms_csv(VIIRS, "a").unwrap();
        h.extend(parse_firms_csv(VIIRS, "b").unwrap());
        assert_eq!(dedupe(h).len(), 3);
    }

    #[test]
    fn dbscan_deux_groupes_et_bruit() {
        let mut pts = Vec::new();
        for i in 0..10 {
            pts.push(LonLat::new(2.0 + i as f64 * 0.001, 15.0)); // ~107 m d'écart
            pts.push(LonLat::new(3.0, 16.0 + i as f64 * 0.001));
        }
        pts.push(LonLat::new(5.0, 18.0)); // isolé
        let l = dbscan(&pts, 300.0, 3);
        assert!(l[20].is_none());
        assert_eq!(l[0], l[18]);
        assert_eq!(l[1], l[19]);
        assert_ne!(l[0], l[1]);
        let distinct: BTreeSet<_> = l.iter().flatten().collect();
        assert_eq!(distinct.len(), 2);
        assert!(dbscan(&[], 100.0, 2).is_empty());
        // min_pts trop élevé → tout est bruit
        assert!(dbscan(&pts, 300.0, 50).iter().all(Option::is_none));
    }

    #[test]
    fn dbscan_frontiere_de_cellule() {
        // Deux points à 50 m de part et d'autre d'une frontière de cellule.
        let a = LonLat::new(0.0, 0.0);
        let b = LonLat::new(-0.00045, 0.0);
        let l = dbscan(&[a, b], 100.0, 2);
        assert_eq!(l, vec![Some(0), Some(0)]);
    }

    fn hs(lon: f64, lat: f64, day: u32, frp: f64, night: bool) -> Hotspot {
        Hotspot {
            pos: LonLat::new(lon, lat),
            date: NaiveDate::from_ymd_opt(2026, 3, day).unwrap(),
            time: None,
            frp,
            brightness: 330.0,
            confidence: 0.6,
            night,
            satellite: "N".into(),
            source: "t".into(),
        }
    }

    #[test]
    fn motifs_thermiques() {
        let mut v = Vec::new();
        for d in 1..=8 {
            v.push(hs(2.4, 15.5 + d as f64 * 1e-4, d, 2.0, true));
        }
        for i in 0..20 {
            v.push(hs(1.0 + i as f64 * 0.004, 14.0, 10, 80.0, false));
        }
        let c = cluster_hotspots(&v, 1000.0, 3);
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].pattern, ThermalPattern::PersistentLowIntensity);
        assert_eq!(c[0].distinct_days, 8);
        assert_eq!(c[0].night_fraction, 1.0);
        assert_eq!(c[0].id, 1);
        assert_eq!(c[1].pattern, ThermalPattern::WildfireLikely);
        assert!(c[0].persistence > c[1].persistence);
    }
}
