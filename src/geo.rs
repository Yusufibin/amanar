//! Géodésie : WGS84, projection UTM (série de Krüger d'ordre 6), distances,
//! et primitives géométriques (enveloppe convexe, simplification, polygones).

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

pub const WGS84_A: f64 = 6_378_137.0;
pub const WGS84_F: f64 = 1.0 / 298.257_223_563;
pub const EARTH_MEAN_RADIUS_M: f64 = 6_371_008.8;
const UTM_K0: f64 = 0.9996;
const UTM_E0: f64 = 500_000.0;
const UTM_N0_SOUTH: f64 = 10_000_000.0;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum GeoError {
    #[error("bbox invalide : {0}")]
    InvalidBBox(String),
    #[error("EPSG non supporté : {0} (seuls 4326 et UTM 326xx/327xx le sont)")]
    UnsupportedEpsg(u32),
    #[error("coordonnée hors domaine : {0}")]
    OutOfDomain(String),
}

/// Point géographique en degrés décimaux.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LonLat {
    pub lon: f64,
    pub lat: f64,
}

impl LonLat {
    pub const fn new(lon: f64, lat: f64) -> Self {
        Self { lon, lat }
    }
}

/// Emprise géographique (lon/lat WGS84).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub min_lon: f64,
    pub min_lat: f64,
    pub max_lon: f64,
    pub max_lat: f64,
}

impl BBox {
    pub fn new(min_lon: f64, min_lat: f64, max_lon: f64, max_lat: f64) -> Result<Self, GeoError> {
        let b = Self {
            min_lon,
            min_lat,
            max_lon,
            max_lat,
        };
        b.validate()?;
        Ok(b)
    }

    pub fn validate(&self) -> Result<(), GeoError> {
        let vals = [self.min_lon, self.min_lat, self.max_lon, self.max_lat];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(GeoError::InvalidBBox("valeurs non finies".into()));
        }
        if !(-180.0..=180.0).contains(&self.min_lon) || !(-180.0..=180.0).contains(&self.max_lon) {
            return Err(GeoError::InvalidBBox("longitude hors [-180, 180]".into()));
        }
        if !(-90.0..=90.0).contains(&self.min_lat) || !(-90.0..=90.0).contains(&self.max_lat) {
            return Err(GeoError::InvalidBBox("latitude hors [-90, 90]".into()));
        }
        if self.min_lon >= self.max_lon || self.min_lat >= self.max_lat {
            return Err(GeoError::InvalidBBox(
                "min doit être strictement inférieur à max".into(),
            ));
        }
        Ok(())
    }

    pub fn center(&self) -> LonLat {
        LonLat::new(
            (self.min_lon + self.max_lon) / 2.0,
            (self.min_lat + self.max_lat) / 2.0,
        )
    }

    pub fn contains(&self, p: LonLat) -> bool {
        p.lon >= self.min_lon
            && p.lon <= self.max_lon
            && p.lat >= self.min_lat
            && p.lat <= self.max_lat
    }

    pub fn intersects(&self, o: &BBox) -> bool {
        self.min_lon <= o.max_lon
            && o.min_lon <= self.max_lon
            && self.min_lat <= o.max_lat
            && o.min_lat <= self.max_lat
    }

    /// Agrandit l'emprise d'une marge en kilomètres (approximation locale).
    pub fn buffer_km(&self, km: f64) -> BBox {
        let dlat = km / 111.32;
        let lat_ref = self.min_lat.abs().max(self.max_lat.abs()).min(89.0);
        let dlon = km / (111.32 * lat_ref.to_radians().cos());
        BBox {
            min_lon: (self.min_lon - dlon).max(-180.0),
            min_lat: (self.min_lat - dlat).max(-90.0),
            max_lon: (self.max_lon + dlon).min(180.0),
            max_lat: (self.max_lat + dlat).min(90.0),
        }
    }

    /// Surface approximative en km² (sphère).
    pub fn area_km2(&self) -> f64 {
        let r = EARTH_MEAN_RADIUS_M / 1000.0;
        let dlon = (self.max_lon - self.min_lon).to_radians();
        r * r * dlon * (self.max_lat.to_radians().sin() - self.min_lat.to_radians().sin()).abs()
    }

    pub fn to_array(&self) -> [f64; 4] {
        [self.min_lon, self.min_lat, self.max_lon, self.max_lat]
    }

    pub fn from_points(points: &[LonLat]) -> Option<BBox> {
        let first = points.first()?;
        let mut b = BBox {
            min_lon: first.lon,
            min_lat: first.lat,
            max_lon: first.lon,
            max_lat: first.lat,
        };
        for p in points {
            b.min_lon = b.min_lon.min(p.lon);
            b.min_lat = b.min_lat.min(p.lat);
            b.max_lon = b.max_lon.max(p.lon);
            b.max_lat = b.max_lat.max(p.lat);
        }
        Some(b)
    }
}

impl FromStr for BBox {
    type Err = GeoError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let parts: Vec<&str> = s.split(',').map(str::trim).collect();
        if parts.len() != 4 {
            return Err(GeoError::InvalidBBox(format!(
                "4 valeurs attendues (min_lon,min_lat,max_lon,max_lat), reçu « {s} »"
            )));
        }
        let mut v = [0.0; 4];
        for (i, p) in parts.iter().enumerate() {
            v[i] = p
                .parse::<f64>()
                .map_err(|_| GeoError::InvalidBBox(format!("« {p} » n'est pas un nombre")))?;
        }
        BBox::new(v[0], v[1], v[2], v[3])
    }
}

impl fmt::Display for BBox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{},{},{},{}",
            self.min_lon, self.min_lat, self.max_lon, self.max_lat
        )
    }
}

/// Système de coordonnées supporté.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Crs {
    Wgs84,
    Utm { zone: u8, north: bool },
}

impl Crs {
    pub fn from_epsg(epsg: u32) -> Result<Crs, GeoError> {
        match epsg {
            4326 => Ok(Crs::Wgs84),
            32601..=32660 => Ok(Crs::Utm {
                zone: (epsg - 32600) as u8,
                north: true,
            }),
            32701..=32760 => Ok(Crs::Utm {
                zone: (epsg - 32700) as u8,
                north: false,
            }),
            other => Err(GeoError::UnsupportedEpsg(other)),
        }
    }

    /// Accepte "EPSG:32631", "32631" ou un entier.
    pub fn parse(code: &str) -> Result<Crs, GeoError> {
        let digits = code
            .trim()
            .trim_start_matches("EPSG:")
            .trim_start_matches("epsg:");
        let epsg: u32 = digits.parse().map_err(|_| GeoError::UnsupportedEpsg(0))?;
        Crs::from_epsg(epsg)
    }

    pub fn epsg(&self) -> u32 {
        match *self {
            Crs::Wgs84 => 4326,
            Crs::Utm { zone, north: true } => 32600 + zone as u32,
            Crs::Utm { zone, north: false } => 32700 + zone as u32,
        }
    }

    /// Zone UTM « naturelle » pour un point (sans les exceptions norvégiennes, hors Sahel).
    pub fn utm_for(p: LonLat) -> Crs {
        let lon = if p.lon >= 180.0 { p.lon - 360.0 } else { p.lon };
        let zone = (((lon + 180.0) / 6.0).floor() as i32 + 1).clamp(1, 60) as u8;
        Crs::Utm {
            zone,
            north: p.lat >= 0.0,
        }
    }

    pub fn is_geographic(&self) -> bool {
        matches!(self, Crs::Wgs84)
    }

    /// Projette lon/lat vers ce CRS (x, y).
    pub fn from_lonlat(&self, p: LonLat) -> (f64, f64) {
        match *self {
            Crs::Wgs84 => (p.lon, p.lat),
            Crs::Utm { zone, north } => utm_forward(p, zone, north),
        }
    }

    /// Inverse : (x, y) dans ce CRS vers lon/lat.
    pub fn to_lonlat(&self, x: f64, y: f64) -> LonLat {
        match *self {
            Crs::Wgs84 => LonLat::new(x, y),
            Crs::Utm { zone, north } => utm_inverse(x, y, zone, north),
        }
    }
}

impl fmt::Display for Crs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EPSG:{}", self.epsg())
    }
}

struct TmConsts {
    a_rect: f64,
    e: f64,
    alpha: [f64; 6],
    beta: [f64; 6],
}

fn tm_consts() -> &'static TmConsts {
    use std::sync::OnceLock;
    static C: OnceLock<TmConsts> = OnceLock::new();
    C.get_or_init(|| {
        let f = WGS84_F;
        let n = f / (2.0 - f);
        let n2 = n * n;
        let n3 = n2 * n;
        let n4 = n3 * n;
        let n5 = n4 * n;
        let n6 = n5 * n;
        let a_rect = WGS84_A / (1.0 + n) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);
        let alpha = [
            n / 2.0 - 2.0 / 3.0 * n2 + 5.0 / 16.0 * n3 + 41.0 / 180.0 * n4 - 127.0 / 288.0 * n5
                + 7891.0 / 37800.0 * n6,
            13.0 / 48.0 * n2 - 3.0 / 5.0 * n3 + 557.0 / 1440.0 * n4 + 281.0 / 630.0 * n5
                - 1983433.0 / 1935360.0 * n6,
            61.0 / 240.0 * n3 - 103.0 / 140.0 * n4
                + 15061.0 / 26880.0 * n5
                + 167603.0 / 181440.0 * n6,
            49561.0 / 161280.0 * n4 - 179.0 / 168.0 * n5 + 6601661.0 / 7257600.0 * n6,
            34729.0 / 80640.0 * n5 - 3418889.0 / 1995840.0 * n6,
            212378941.0 / 319334400.0 * n6,
        ];
        let beta = [
            n / 2.0 - 2.0 / 3.0 * n2 + 37.0 / 96.0 * n3 - 1.0 / 360.0 * n4 - 81.0 / 512.0 * n5
                + 96199.0 / 604800.0 * n6,
            1.0 / 48.0 * n2 + 1.0 / 15.0 * n3 - 437.0 / 1440.0 * n4 + 46.0 / 105.0 * n5
                - 1118711.0 / 3870720.0 * n6,
            17.0 / 480.0 * n3 - 37.0 / 840.0 * n4 - 209.0 / 4480.0 * n5 + 5569.0 / 90720.0 * n6,
            4397.0 / 161280.0 * n4 - 11.0 / 504.0 * n5 - 830251.0 / 7257600.0 * n6,
            4583.0 / 161280.0 * n5 - 108847.0 / 3991680.0 * n6,
            20648693.0 / 638668800.0 * n6,
        ];
        TmConsts {
            a_rect,
            e: (f * (2.0 - f)).sqrt(),
            alpha,
            beta,
        }
    })
}

fn central_meridian(zone: u8) -> f64 {
    zone as f64 * 6.0 - 183.0
}

/// Projection UTM directe (Karney 2011, précision sub-millimétrique dans la zone).
pub fn utm_forward(p: LonLat, zone: u8, north: bool) -> (f64, f64) {
    let c = tm_consts();
    let phi = p.lat.to_radians();
    let mut dlon = p.lon - central_meridian(zone);
    if dlon > 180.0 {
        dlon -= 360.0;
    } else if dlon < -180.0 {
        dlon += 360.0;
    }
    let lam = dlon.to_radians();
    let sin_phi = phi.sin();
    let t = (sin_phi.atanh() - c.e * (c.e * sin_phi).atanh()).sinh();
    let xi_p = t.atan2(lam.cos());
    let eta_p = (lam.sin() / (1.0 + t * t).sqrt()).atanh();
    let mut xi = xi_p;
    let mut eta = eta_p;
    for (j, a) in c.alpha.iter().enumerate() {
        let k = 2.0 * (j as f64 + 1.0);
        xi += a * (k * xi_p).sin() * (k * eta_p).cosh();
        eta += a * (k * xi_p).cos() * (k * eta_p).sinh();
    }
    let x = UTM_E0 + UTM_K0 * c.a_rect * eta;
    let y = UTM_K0 * c.a_rect * xi + if north { 0.0 } else { UTM_N0_SOUTH };
    (x, y)
}

/// Projection UTM inverse.
pub fn utm_inverse(x: f64, y: f64, zone: u8, north: bool) -> LonLat {
    let c = tm_consts();
    let n0 = if north { 0.0 } else { UTM_N0_SOUTH };
    let xi = (y - n0) / (UTM_K0 * c.a_rect);
    let eta = (x - UTM_E0) / (UTM_K0 * c.a_rect);
    let mut xi_p = xi;
    let mut eta_p = eta;
    for (j, b) in c.beta.iter().enumerate() {
        let k = 2.0 * (j as f64 + 1.0);
        xi_p -= b * (k * xi).sin() * (k * eta).cosh();
        eta_p -= b * (k * xi).cos() * (k * eta).sinh();
    }
    let sinh_eta = eta_p.sinh();
    let sin_xi = xi_p.sin();
    let cos_xi = xi_p.cos();
    let tau_p = sin_xi / (sinh_eta * sinh_eta + cos_xi * cos_xi).sqrt();
    let lam = sinh_eta.atan2(cos_xi);
    // Newton sur tau = tan(phi)
    let e = c.e;
    let e2 = e * e;
    let mut tau = tau_p;
    for _ in 0..8 {
        let s = (1.0 + tau * tau).sqrt();
        let sigma = (e * (e * tau / s).atanh()).sinh();
        let tau_i = tau * (1.0 + sigma * sigma).sqrt() - sigma * s;
        let dtau = (tau_p - tau_i) / (1.0 + tau_i * tau_i).sqrt() * (1.0 + (1.0 - e2) * tau * tau)
            / ((1.0 - e2) * s);
        tau += dtau;
        if dtau.abs() < 1e-14 {
            break;
        }
    }
    let lat = tau.atan().to_degrees();
    let mut lon = central_meridian(zone) + lam.to_degrees();
    if lon > 180.0 {
        lon -= 360.0;
    } else if lon < -180.0 {
        lon += 360.0;
    }
    LonLat::new(lon, lat)
}

/// Distance orthodromique (haversine) en mètres.
pub fn haversine_m(a: LonLat, b: LonLat) -> f64 {
    let (p1, p2) = (a.lat.to_radians(), b.lat.to_radians());
    let dp = p2 - p1;
    let dl = (b.lon - a.lon).to_radians();
    let h = (dp / 2.0).sin().powi(2) + p1.cos() * p2.cos() * (dl / 2.0).sin().powi(2);
    2.0 * EARTH_MEAN_RADIUS_M * h.sqrt().min(1.0).asin()
}

/// Point 2D générique (coordonnées projetées ou pixel).
pub type Pt = (f64, f64);

fn cross(o: Pt, a: Pt, b: Pt) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

/// Enveloppe convexe (chaîne monotone d'Andrew), sens anti-horaire, sans répétition du premier point.
pub fn convex_hull(points: &[Pt]) -> Vec<Pt> {
    let mut pts: Vec<Pt> = points
        .iter()
        .copied()
        .filter(|p| p.0.is_finite() && p.1.is_finite())
        .collect();
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let mut lower: Vec<Pt> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Pt> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Aire signée (formule du lacet) ; positive si anti-horaire.
pub fn ring_signed_area(ring: &[Pt]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        s += a.0 * b.1 - b.0 * a.1;
    }
    s / 2.0
}

/// Test point-dans-polygone (règle pair-impair).
pub fn point_in_ring(p: Pt, ring: &[Pt]) -> bool {
    let mut inside = false;
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = ring[i];
        let (xj, yj) = ring[j];
        if ((yi > p.1) != (yj > p.1)) && (p.0 < (xj - xi) * (p.1 - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn perp_dist(p: Pt, a: Pt, b: Pt) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    if len2 == 0.0 {
        return ((p.0 - a.0).powi(2) + (p.1 - a.1).powi(2)).sqrt();
    }
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0);
    let (px, py) = (a.0 + t * dx, a.1 + t * dy);
    ((p.0 - px).powi(2) + (p.1 - py).powi(2)).sqrt()
}

/// Simplification de Douglas-Peucker (itérative, pas de récursion profonde).
pub fn douglas_peucker(line: &[Pt], epsilon: f64) -> Vec<Pt> {
    if line.len() <= 2 {
        return line.to_vec();
    }
    let mut keep = vec![false; line.len()];
    keep[0] = true;
    keep[line.len() - 1] = true;
    let mut stack = vec![(0usize, line.len() - 1)];
    while let Some((s, e)) = stack.pop() {
        if e <= s + 1 {
            continue;
        }
        let (mut idx, mut dmax) = (s, 0.0);
        for i in s + 1..e {
            let d = perp_dist(line[i], line[s], line[e]);
            if d > dmax {
                dmax = d;
                idx = i;
            }
        }
        if dmax > epsilon {
            keep[idx] = true;
            stack.push((s, idx));
            stack.push((idx, e));
        }
    }
    line.iter()
        .zip(keep)
        .filter_map(|(p, k)| k.then_some(*p))
        .collect()
}

/// Longueur d'une polyligne (coordonnées planes).
pub fn polyline_length(line: &[Pt]) -> f64 {
    line.windows(2)
        .map(|w| ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt())
        .sum()
}

/// Longueur d'une polyligne géographique en mètres.
pub fn polyline_length_m(line: &[LonLat]) -> f64 {
    line.windows(2).map(|w| haversine_m(w[0], w[1])).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bbox_parse_ok_et_erreurs() {
        let b: BBox = "2.3, 15.4, 2.5, 15.6".parse().unwrap();
        assert_eq!(b.to_array(), [2.3, 15.4, 2.5, 15.6]);
        assert!("2.3,15.4,2.5".parse::<BBox>().is_err());
        assert!("a,15.4,2.5,15.6".parse::<BBox>().is_err());
        assert!("2.5,15.4,2.3,15.6".parse::<BBox>().is_err());
        assert!("2.3,15.4,2.3,15.6".parse::<BBox>().is_err());
        assert!("2.3,95,2.5,96".parse::<BBox>().is_err());
        assert!("NaN,1,2,3".parse::<BBox>().is_err());
        assert_eq!(b.to_string().parse::<BBox>().unwrap(), b);
    }

    #[test]
    fn bbox_ops() {
        let b = BBox::new(0.0, 0.0, 1.0, 1.0).unwrap();
        assert!(b.contains(LonLat::new(0.5, 0.5)));
        assert!(!b.contains(LonLat::new(1.5, 0.5)));
        assert!(b.intersects(&BBox::new(0.9, 0.9, 2.0, 2.0).unwrap()));
        assert!(!b.intersects(&BBox::new(1.1, 1.1, 2.0, 2.0).unwrap()));
        // 1°x1° à l'équateur ≈ 12 364 km²
        assert!((b.area_km2() - 12364.0).abs() < 30.0, "{}", b.area_km2());
        let g = b.buffer_km(11.132);
        assert!((g.min_lat + 0.1).abs() < 1e-9);
        assert!(g.min_lon < -0.09);
    }

    #[test]
    fn crs_epsg() {
        assert_eq!(
            Crs::from_epsg(32631).unwrap(),
            Crs::Utm {
                zone: 31,
                north: true
            }
        );
        assert_eq!(
            Crs::from_epsg(32731).unwrap(),
            Crs::Utm {
                zone: 31,
                north: false
            }
        );
        assert_eq!(Crs::parse("EPSG:4326").unwrap(), Crs::Wgs84);
        assert_eq!(Crs::from_epsg(3857), Err(GeoError::UnsupportedEpsg(3857)));
        for e in [4326, 32601, 32660, 32701, 32760] {
            assert_eq!(Crs::from_epsg(e).unwrap().epsg(), e);
        }
        assert_eq!(
            Crs::utm_for(LonLat::new(2.4, 15.5)),
            Crs::Utm {
                zone: 31,
                north: true
            }
        );
        assert_eq!(
            Crs::utm_for(LonLat::new(-3.0, 14.0)),
            Crs::Utm {
                zone: 30,
                north: true
            }
        );
        assert_eq!(
            Crs::utm_for(LonLat::new(-180.0, -1.0)),
            Crs::Utm {
                zone: 1,
                north: false
            }
        );
        assert_eq!(
            Crs::utm_for(LonLat::new(180.0, 1.0)),
            Crs::Utm {
                zone: 1,
                north: true
            }
        );
    }

    #[test]
    fn utm_meridien_central_et_equateur() {
        let (x, y) = utm_forward(LonLat::new(3.0, 0.0), 31, true);
        assert!((x - 500_000.0).abs() < 1e-6 && y.abs() < 1e-6);
        let (_, ys) = utm_forward(LonLat::new(3.0, 0.0), 31, false);
        assert!((ys - 10_000_000.0).abs() < 1e-6);
    }

    #[test]
    fn utm_valeurs_de_reference() {
        // CN Tower (exemple classique) : 43.642567 N, 79.387139 O → 17T 630084 4833439
        let (x, y) = utm_forward(LonLat::new(-79.387139, 43.642567), 17, true);
        assert!((x - 630_084.0).abs() < 1.0, "x={x}");
        assert!((y - 4_833_439.0).abs() < 1.0, "y={y}");
        // Pôle de référence : 1° de latitude sur le méridien central ≈ 110 574 m * k0
        let (_, y1) = utm_forward(LonLat::new(3.0, 1.0), 31, true);
        assert!((y1 - 110_574.389 * 0.9996).abs() < 1.0, "y1={y1}");
    }

    #[test]
    fn utm_aller_retour_sahel() {
        for &(lon, lat) in &[
            (2.4, 15.5),
            (0.0, 12.0),
            (5.99, 20.0),
            (-2.0, 10.0),
            (-16.9, 14.7),
        ] {
            let crs = Crs::utm_for(LonLat::new(lon, lat));
            let (x, y) = crs.from_lonlat(LonLat::new(lon, lat));
            let p = crs.to_lonlat(x, y);
            assert!(
                (p.lon - lon).abs() < 1e-9 && (p.lat - lat).abs() < 1e-9,
                "{p:?} vs {lon},{lat}"
            );
        }
    }

    #[test]
    fn haversine_connu() {
        // 1° de latitude ≈ 111.195 km sur la sphère moyenne
        let d = haversine_m(LonLat::new(0.0, 0.0), LonLat::new(0.0, 1.0));
        assert!((d - 111_195.0).abs() < 5.0, "{d}");
        assert_eq!(
            haversine_m(LonLat::new(2.0, 15.0), LonLat::new(2.0, 15.0)),
            0.0
        );
        // antipodes : pas de NaN
        let d = haversine_m(LonLat::new(0.0, 0.0), LonLat::new(180.0, 0.0));
        assert!((d - std::f64::consts::PI * EARTH_MEAN_RADIUS_M).abs() < 1.0);
    }

    #[test]
    fn enveloppe_convexe() {
        let pts = vec![
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
            (0.5, 0.5),
            (0.5, 0.0),
        ];
        let h = convex_hull(&pts);
        assert_eq!(h.len(), 4);
        assert!((ring_signed_area(&h) - 1.0).abs() < 1e-12);
        assert_eq!(convex_hull(&[(1.0, 1.0), (1.0, 1.0)]).len(), 1);
        // colinéaires
        assert_eq!(convex_hull(&[(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]).len(), 2);
    }

    #[test]
    fn point_dans_polygone() {
        let sq = vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)];
        assert!(point_in_ring((1.0, 1.0), &sq));
        assert!(!point_in_ring((3.0, 1.0), &sq));
        assert!(!point_in_ring((1.0, 1.0), &sq[..2]));
    }

    #[test]
    fn simplification() {
        let line: Vec<Pt> = (0..=100)
            .map(|i| {
                (
                    i as f64,
                    if i <= 50 {
                        i as f64 / 10.0
                    } else {
                        (100 - i) as f64 / 10.0
                    },
                )
            })
            .collect();
        let s = douglas_peucker(&line, 1.0);
        assert_eq!(s, vec![(0.0, 0.0), (50.0, 5.0), (100.0, 0.0)]);
        let s = douglas_peucker(&line, 10.0);
        assert_eq!(s.len(), 2);
        assert!((polyline_length(&[(0.0, 0.0), (3.0, 4.0)]) - 5.0).abs() < 1e-12);
    }
}
