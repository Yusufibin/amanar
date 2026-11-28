//! Analyse : à partir des composites avant/après, produit couches de changement et détections.

use crate::acled::{AcledEvent, context_near};
use crate::change::{
    Mask, change_vector_magnitude, extract_regions, log_ratio_db, mean_filter, robust_z,
};
use crate::fusion::{
    Confidence, Detection, DetectionKind, Evidence, Geometry, ScoreParams, classify_region,
    confidence, score,
};
use crate::geo::{LonLat, haversine_m};
use crate::indices::{brightness, ndvi};
use crate::raster::{Grid, Raster};
use crate::sensors::Composite;
use crate::thermal::{Hotspot, ThermalCluster, ThermalPattern, cluster_hotspots};
use crate::tracks::{Track, TrackParams, detect_tracks};
use chrono::NaiveDate;
use serde::Serialize;

#[derive(Debug, Clone)]
pub struct AnalysisParams {
    pub score: ScoreParams,
    pub min_area_m2: f64,
    pub max_area_m2: f64,
    pub tracks: TrackParams,
    pub detect_tracks: bool,
    pub sar_smooth_radius: usize,
    pub thermal_eps_m: f64,
    pub thermal_min_pts: usize,
    pub acled_radius_km: f64,
}

impl Default for AnalysisParams {
    fn default() -> Self {
        Self {
            score: ScoreParams::default(),
            min_area_m2: 400.0,
            max_area_m2: 2_000_000.0,
            tracks: TrackParams::default(),
            detect_tracks: true,
            sar_smooth_radius: 1,
            thermal_eps_m: 750.0,
            thermal_min_pts: 2,
            acled_radius_km: 25.0,
        }
    }
}

pub struct AnalysisInputs<'a> {
    pub grid: Grid,
    pub optical: Option<(&'a Composite, &'a Composite)>,
    pub sar: Option<(&'a Composite, &'a Composite)>,
    pub lst: Option<(&'a Composite, &'a Composite)>,
    pub hotspots: &'a [Hotspot],
    pub acled: &'a [AcledEvent],
    /// Fenêtre temporelle du contexte ACLED (début période avant → fin période après).
    pub context_window: (NaiveDate, NaiveDate),
}

#[derive(Debug, Clone, Default)]
pub struct Layers {
    pub optical_z: Option<Raster>,
    pub dndvi: Option<Raster>,
    pub dbrightness: Option<Raster>,
    pub sar_db: Option<Raster>,
    pub sar_z: Option<Raster>,
    pub lst_delta: Option<Raster>,
    pub lst_z: Option<Raster>,
    pub change_mask: Option<Raster>,
    /// 1 = eau (MNDWI > 0 ou VV < -20 dB) à l'une des deux dates : exclue de la détection.
    pub water: Option<Raster>,
}

impl Layers {
    pub fn named(&self) -> Vec<(&'static str, &Raster)> {
        let mut v = Vec::new();
        for (n, r) in [
            ("optical_z", &self.optical_z),
            ("dndvi", &self.dndvi),
            ("dbrightness", &self.dbrightness),
            ("sar_db", &self.sar_db),
            ("sar_z", &self.sar_z),
            ("lst_delta_k", &self.lst_delta),
            ("lst_z", &self.lst_z),
            ("change_mask", &self.change_mask),
            ("water_mask", &self.water),
        ] {
            if let Some(r) = r {
                v.push((n, r));
            }
        }
        v
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Summary {
    pub detections: usize,
    pub by_confidence: [usize; 3],
    pub changed_area_km2: f64,
    pub new_tracks_km: f64,
    pub thermal_clusters: usize,
    pub hotspots: usize,
}

pub struct AnalysisResult {
    pub detections: Vec<Detection>,
    pub layers: Layers,
    pub tracks: Vec<Track>,
    pub thermal: Vec<ThermalCluster>,
    pub summary: Summary,
}

fn pair<'a>(
    c: &'a Option<(&Composite, &Composite)>,
    band: &str,
) -> Option<(&'a Raster, &'a Raster)> {
    let (b, a) = c.as_ref()?;
    Some((b.band(band)?, a.band(band)?))
}

/// Distance (m) d'un point à une polyligne lon/lat (plan tangent local).
pub fn point_polyline_distance_m(p: LonLat, line: &[LonLat]) -> f64 {
    let kx = 111_320.0 * p.lat.to_radians().cos();
    let ky = 110_540.0;
    let to_xy = |q: &LonLat| ((q.lon - p.lon) * kx, (q.lat - p.lat) * ky);
    if line.len() == 1 {
        return haversine_m(p, line[0]);
    }
    let mut best = f64::INFINITY;
    for w in line.windows(2) {
        let (a, b) = (to_xy(&w[0]), to_xy(&w[1]));
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let l2 = dx * dx + dy * dy;
        let t = if l2 == 0.0 {
            0.0
        } else {
            ((-a.0) * dx + (-a.1) * dy) / l2
        }
        .clamp(0.0, 1.0);
        let (x, y) = (a.0 + t * dx, a.1 + t * dy);
        best = best.min((x * x + y * y).sqrt());
    }
    best
}

fn opt_mean(v: (f64, f64)) -> Option<f64> {
    v.0.is_finite().then_some(v.0)
}

pub fn analyze(inp: &AnalysisInputs, p: &AnalysisParams) -> AnalysisResult {
    let g = inp.grid;
    let mut layers = Layers::default();
    let k = p.score.z_threshold as f32;

    // --- Optique
    let s2_bands = ["blue", "green", "red", "nir", "swir16", "swir22"];
    let opt_pairs: Vec<(&Raster, &Raster)> = s2_bands
        .iter()
        .filter_map(|b| pair(&inp.optical, b))
        .collect();
    if !opt_pairs.is_empty() {
        layers.optical_z = Some(robust_z(&change_vector_magnitude(&opt_pairs)));
    }
    if let (Some((rb, ra)), Some((nb, na))) = (pair(&inp.optical, "red"), pair(&inp.optical, "nir"))
    {
        layers.dndvi = Some(ndvi(ra, na).zip_map(&ndvi(rb, nb), |a, b| a - b));
    }
    let vis: Vec<(&Raster, &Raster)> = ["blue", "green", "red", "swir16"]
        .iter()
        .filter_map(|b| pair(&inp.optical, b))
        .collect();
    if !vis.is_empty() {
        let bb = brightness(&vis.iter().map(|x| x.0).collect::<Vec<_>>());
        let ba = brightness(&vis.iter().map(|x| x.1).collect::<Vec<_>>());
        layers.dbrightness = Some(ba.zip_map(&bb, |a, b| a - b));
    }

    // --- SAR (VV de préférence, VH à défaut)
    if let Some((vb, va)) = pair(&inp.sar, "vv").or_else(|| pair(&inp.sar, "vh")) {
        let (vb, va) = (
            mean_filter(vb, p.sar_smooth_radius),
            mean_filter(va, p.sar_smooth_radius),
        );
        let db = log_ratio_db(&vb, &va);
        layers.sar_z = Some(robust_z(&db));
        layers.sar_db = Some(db);
    }

    // --- Thermique Landsat (LST)
    if let Some((lb, la)) = pair(&inp.lst, "lwir11") {
        let d = la.zip_map(lb, |a, b| a - b);
        layers.lst_z = Some(robust_z(&d));
        layers.lst_delta = Some(d);
    }

    // --- Masque d'eau (fleuve, mares, rizières inondées) : dynamique hydrologique, pas d'intérêt ici.
    let mut water = Mask::new(g.width, g.height);
    if let (Some((gb, ga)), Some((sb, sa))) =
        (pair(&inp.optical, "green"), pair(&inp.optical, "swir16"))
    {
        for (gr, sw) in [(gb, sb), (ga, sa)] {
            water = water.or(&Mask::threshold(
                &crate::indices::normalized_difference(gr, sw),
                0.0,
            ));
        }
    }
    if let Some((vb, va)) = pair(&inp.sar, "vv") {
        for v in [vb, va] {
            water = water.or(&Mask::from_fn(v, |x| {
                x.is_finite() && x > 0.0 && 10.0 * x.log10() < -20.0
            }));
        }
    }
    let water = water.dilate();
    layers.water = Some(Raster::new(
        g,
        water
            .data
            .iter()
            .map(|&b| if b { 1.0 } else { 0.0 })
            .collect(),
    ));
    let ndvi_max = match (pair(&inp.optical, "red"), pair(&inp.optical, "nir")) {
        (Some((rb, ra)), Some((nb, na))) => {
            Some(ndvi(rb, nb).zip_map(&ndvi(ra, na), |a, b| a.max(b)))
        }
        _ => None,
    };

    // --- Masque de changement
    let mut mask = Mask::new(g.width, g.height);
    if let Some(z) = &layers.optical_z {
        mask = mask.or(&Mask::threshold(z, k));
    }
    if let (Some(z), Some(db)) = (&layers.sar_z, &layers.sar_db) {
        let m = Mask::threshold(z, k).and(&Mask::threshold(db, p.score.sar_min_db as f32));
        mask = mask.or(&m);
    }
    let px_area = g.pixel_area_m2();
    let min_px = ((p.min_area_m2 / px_area).ceil() as usize).max(1);
    let max_px = ((p.max_area_m2 / px_area).ceil() as usize).max(min_px);
    if min_px >= 9 {
        mask = mask.open();
    }
    mask = mask.close();
    let not_water = Mask {
        width: g.width,
        height: g.height,
        data: water.data.iter().map(|w| !w).collect(),
    };
    mask = mask.and(&not_water);
    layers.change_mask = Some(Raster::new(
        g,
        mask.data
            .iter()
            .map(|&b| if b { 1.0 } else { 0.0 })
            .collect(),
    ));
    let regions = extract_regions(&mask, &g, min_px, max_px);

    // --- Pistes (sur la brillance optique)
    let mut tracks = Vec::new();
    if p.detect_tracks && !vis.is_empty() {
        let ba = brightness(&vis.iter().map(|x| x.1).collect::<Vec<_>>());
        let bb = brightness(&vis.iter().map(|x| x.0).collect::<Vec<_>>());
        tracks = detect_tracks(&ba, Some(&bb), &p.tracks);
    }
    let new_tracks: Vec<&Track> = tracks.iter().filter(|t| t.is_new).collect();

    // --- Points chauds
    let thermal = cluster_hotspots(inp.hotspots, p.thermal_eps_m, p.thermal_min_pts);

    let (cs, ce) = inp.context_window;
    let acled_ctx = |c: LonLat| {
        if inp.acled.is_empty() {
            None
        } else {
            Some(context_near(inp.acled, c, p.acled_radius_km, cs, ce))
        }
    };
    let nearest_thermal = |c: LonLat| {
        thermal
            .iter()
            .map(|t| (t, haversine_m(c, t.centroid)))
            .filter(|(_, d)| *d <= 1000.0)
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
    };
    let nearest_track = |c: LonLat| {
        new_tracks
            .iter()
            .map(|t| point_polyline_distance_m(c, &t.points))
            .filter(|d| *d <= 1000.0)
            .fold(None, |acc: Option<f64>, d| {
                Some(acc.map_or(d, |a| a.min(d)))
            })
    };

    let mut dets = Vec::new();
    for r in &regions {
        let sample = |l: &Option<Raster>| l.as_ref().and_then(|x| opt_mean(r.sample(x)));
        let mut ev = Evidence {
            optical_z: sample(&layers.optical_z),
            dndvi: sample(&layers.dndvi),
            dbrightness: sample(&layers.dbrightness),
            sar_db: sample(&layers.sar_db),
            sar_z: sample(&layers.sar_z),
            lst_delta_k: sample(&layers.lst_delta),
            lst_z: sample(&layers.lst_z),
            elongation: Some(r.elongation),
            ndvi_max: ndvi_max.as_ref().and_then(|x| opt_mean(r.sample(x))),
            ..Default::default()
        };
        if let Some((t, d)) = nearest_thermal(r.centroid) {
            ev.thermal_cluster = Some(t.id);
            ev.thermal_persistence = Some(t.persistence);
            ev.thermal_distance_m = Some(d);
        }
        ev.new_track_distance_m = nearest_track(r.centroid);
        ev.acled = acled_ctx(r.centroid);
        let kind = classify_region(&ev, &p.score);
        let (s, sensors) = score(kind, &ev, Some(r.area_m2), &p.score);
        dets.push(Detection {
            id: String::new(),
            kind,
            geometry: Geometry::Polygon(r.polygon.clone()),
            centroid: r.centroid,
            area_m2: Some(r.area_m2),
            length_m: None,
            score: s,
            confidence: confidence(s, sensors.len()),
            sensors,
            evidence: ev,
            caveats: kind.caveats().into_iter().map(String::from).collect(),
        });
    }
    for t in &new_tracks {
        let mid = t.points[t.points.len() / 2];
        let ev = Evidence {
            optical_z: Some(t.response_z),
            acled: acled_ctx(mid),
            ..Default::default()
        };
        let kind = DetectionKind::NewTrack;
        let (s, sensors) = score(kind, &ev, None, &p.score);
        dets.push(Detection {
            id: String::new(),
            kind,
            geometry: Geometry::LineString(t.points.clone()),
            centroid: mid,
            area_m2: None,
            length_m: Some(t.length_m),
            score: s * 0.8,
            confidence: confidence(s * 0.8, sensors.len()),
            sensors,
            evidence: ev,
            caveats: kind.caveats().into_iter().map(String::from).collect(),
        });
    }
    for t in &thermal {
        let kind = if t.pattern == ThermalPattern::PersistentLowIntensity {
            DetectionKind::ThermalPersistent
        } else {
            DetectionKind::ThermalOther
        };
        let ev = Evidence {
            thermal_cluster: Some(t.id),
            thermal_persistence: Some(t.persistence),
            thermal_distance_m: Some(0.0),
            acled: acled_ctx(t.centroid),
            ..Default::default()
        };
        let (s, sensors) = score(kind, &ev, None, &p.score);
        dets.push(Detection {
            id: String::new(),
            kind,
            geometry: Geometry::Point(t.centroid),
            centroid: t.centroid,
            area_m2: None,
            length_m: None,
            score: s,
            confidence: confidence(s, sensors.len()),
            sensors,
            evidence: ev,
            caveats: kind.caveats().into_iter().map(String::from).collect(),
        });
    }
    dets.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (i, d) in dets.iter_mut().enumerate() {
        d.id = format!("AMN-{:04}", i + 1);
    }

    let summary = Summary {
        detections: dets.len(),
        by_confidence: [
            dets.iter()
                .filter(|d| d.confidence == Confidence::Faible)
                .count(),
            dets.iter()
                .filter(|d| d.confidence == Confidence::Moyenne)
                .count(),
            dets.iter()
                .filter(|d| d.confidence == Confidence::Elevee)
                .count(),
        ],
        changed_area_km2: regions.iter().map(|r| r.area_m2).sum::<f64>() / 1e6 + 0.0,
        new_tracks_km: new_tracks.iter().map(|t| t.length_m).sum::<f64>() / 1000.0 + 0.0,
        thermal_clusters: thermal.len(),
        hotspots: inp.hotspots.len(),
    };
    AnalysisResult {
        detections: dets,
        layers,
        tracks,
        thermal,
        summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::Crs;
    use crate::sensors::{SceneInfo, Sensor};
    use std::collections::BTreeMap;

    #[test]
    fn distance_point_polyligne() {
        let line = vec![LonLat::new(2.0, 15.0), LonLat::new(2.1, 15.0)];
        let d = point_polyline_distance_m(LonLat::new(2.05, 15.001), &line);
        assert!((d - 110.5).abs() < 2.0, "{d}");
        let d = point_polyline_distance_m(LonLat::new(1.99, 15.0), &line);
        assert!((d - 1075.0).abs() < 10.0, "{d}");
        let d = point_polyline_distance_m(LonLat::new(2.0, 15.0), &line[..1]);
        assert_eq!(d, 0.0);
    }

    fn comp(sensor: Sensor, bands: Vec<(&str, Raster)>) -> Composite {
        Composite {
            sensor,
            bands: bands
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect::<BTreeMap<_, _>>(),
            scenes: vec![SceneInfo {
                date: NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(),
                items: vec![],
                valid_fraction: 1.0,
                cloud_cover: None,
            }],
        }
    }

    fn noise(g: Grid, seed: u64, base: f32, amp: f32) -> Raster {
        let mut s = seed | 1;
        Raster::new(
            g,
            (0..g.len())
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    base + amp * (((s % 1000) as f32 / 1000.0) - 0.5)
                })
                .collect(),
        )
    }

    #[test]
    fn analyse_synthetique_camp_sar_et_optique() {
        let g = Grid::new(
            Crs::Utm {
                zone: 31,
                north: true,
            },
            400_000.0,
            1_720_000.0,
            10.0,
            10.0,
            120,
            120,
        );
        let bands = ["blue", "green", "red", "nir", "swir16", "swir22"];
        let base = [0.10, 0.15, 0.25, 0.30, 0.40, 0.35];
        let mk = |seed: u64| -> Vec<(&str, Raster)> {
            bands
                .iter()
                .zip(base)
                .enumerate()
                .map(|(i, (b, v))| (*b, noise(g, seed + i as u64 * 31, v, 0.01)))
                .collect()
        };
        let before = comp(Sensor::Sentinel2, mk(1));
        let mut after_b = mk(100);
        // Camp : carré 8x8 px (6 400 m²) plus brillant
        for (_, r) in after_b.iter_mut() {
            for y in 50..58 {
                for x in 60..68 {
                    let v = r.get(x, y);
                    r.set(x, y, v + 0.12);
                }
            }
        }
        let after = comp(Sensor::Sentinel2, after_b);
        let sb = comp(Sensor::Sentinel1, vec![("vv", noise(g, 7, 0.02, 0.004))]);
        let mut va = noise(g, 8, 0.02, 0.004);
        for y in 50..58 {
            for x in 60..68 {
                va.set(x, y, 0.2);
            }
        }
        let sa = comp(Sensor::Sentinel1, vec![("vv", va)]);
        let hot = [Hotspot {
            pos: g.center_lonlat(64, 54),
            date: NaiveDate::from_ymd_opt(2026, 3, 1).unwrap(),
            time: None,
            frp: 2.0,
            brightness: 330.0,
            confidence: 0.6,
            night: true,
            satellite: "N".into(),
            source: "t".into(),
        }];
        let mut hots = Vec::new();
        for d in 1..6 {
            let mut h = hot[0].clone();
            h.date = NaiveDate::from_ymd_opt(2026, 3, d).unwrap();
            hots.push(h);
        }
        let inp = AnalysisInputs {
            grid: g,
            optical: Some((&before, &after)),
            sar: Some((&sb, &sa)),
            lst: None,
            hotspots: &hots,
            acled: &[],
            context_window: (
                NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(),
                NaiveDate::from_ymd_opt(2026, 4, 1).unwrap(),
            ),
        };
        let res = analyze(&inp, &AnalysisParams::default());
        let top = &res.detections[0];
        assert_eq!(
            top.kind,
            DetectionKind::NewStructure,
            "{:?}",
            res.detections
                .iter()
                .map(|d| (d.kind, d.score))
                .collect::<Vec<_>>()
        );
        assert_eq!(top.confidence, Confidence::Elevee);
        assert!(
            top.sensors.contains(&"optique".to_string())
                && top.sensors.contains(&"sar".to_string())
        );
        assert!(
            top.sensors.contains(&"thermique_firms".to_string()),
            "{:?}",
            top.sensors
        );
        let a = top.area_m2.unwrap();
        assert!((4000.0..10000.0).contains(&a), "{a}");
        let c = g.crs.from_lonlat(top.centroid);
        let expected = g.center(64, 54);
        assert!(
            (c.0 - expected.0).abs() < 15.0 && (c.1 - expected.1).abs() < 15.0,
            "centroïde {c:?} vs {expected:?}"
        );
        assert_eq!(top.id, "AMN-0001");
        assert!(
            res.detections
                .iter()
                .any(|d| d.kind == DetectionKind::ThermalPersistent)
        );
        // pas de fausses alarmes de confiance élevée ailleurs
        let high = res
            .detections
            .iter()
            .filter(|d| d.confidence == Confidence::Elevee)
            .count();
        assert_eq!(
            high,
            1,
            "{:?}",
            res.detections
                .iter()
                .map(|d| (d.kind, d.score, d.area_m2))
                .collect::<Vec<_>>()
        );
        assert!(res.layers.named().len() >= 5);
        assert_eq!(res.summary.by_confidence[2], 1);
    }

    #[test]
    fn analyse_sans_donnees() {
        let g = Grid::new(
            Crs::Utm {
                zone: 31,
                north: true,
            },
            0.0,
            1000.0,
            10.0,
            10.0,
            10,
            10,
        );
        let inp = AnalysisInputs {
            grid: g,
            optical: None,
            sar: None,
            lst: None,
            hotspots: &[],
            acled: &[],
            context_window: (
                NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(),
                NaiveDate::from_ymd_opt(2026, 4, 1).unwrap(),
            ),
        };
        let r = analyze(&inp, &AnalysisParams::default());
        assert!(r.detections.is_empty());
        assert_eq!(r.summary.detections, 0);
    }
}
