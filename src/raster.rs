//! Grilles géoréférencées et rasters mono-bande f32 (NaN = pas de donnée).

use crate::geo::{BBox, Crs, LonLat};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Grille nord en haut : origine = coin supérieur gauche du pixel (0, 0).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Grid {
    pub crs: Crs,
    pub x0: f64,
    pub y0: f64,
    /// Taille du pixel en x (> 0).
    pub res_x: f64,
    /// Taille du pixel en y (> 0 ; y décroît vers le bas).
    pub res_y: f64,
    pub width: usize,
    pub height: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resampling {
    Nearest,
    Bilinear,
    /// Moyenne des pixels source dont le centre tombe dans le pixel cible (même CRS).
    Average,
}

impl Grid {
    pub fn new(
        crs: Crs,
        x0: f64,
        y0: f64,
        res_x: f64,
        res_y: f64,
        width: usize,
        height: usize,
    ) -> Self {
        assert!(
            res_x > 0.0 && res_y > 0.0,
            "résolution strictement positive requise"
        );
        Self {
            crs,
            x0,
            y0,
            res_x,
            res_y,
            width,
            height,
        }
    }

    pub fn len(&self) -> usize {
        self.width * self.height
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Coordonnées monde d'une position pixel fractionnaire (0,0 = coin supérieur gauche).
    pub fn pixel_to_world(&self, col: f64, row: f64) -> (f64, f64) {
        (self.x0 + col * self.res_x, self.y0 - row * self.res_y)
    }

    /// Centre du pixel (col, row).
    pub fn center(&self, col: usize, row: usize) -> (f64, f64) {
        self.pixel_to_world(col as f64 + 0.5, row as f64 + 0.5)
    }

    pub fn center_lonlat(&self, col: usize, row: usize) -> LonLat {
        let (x, y) = self.center(col, row);
        self.crs.to_lonlat(x, y)
    }

    /// Position pixel fractionnaire d'un point monde.
    pub fn world_to_pixel(&self, x: f64, y: f64) -> (f64, f64) {
        ((x - self.x0) / self.res_x, (self.y0 - y) / self.res_y)
    }

    /// (xmin, ymin, xmax, ymax) dans le CRS de la grille.
    pub fn bounds(&self) -> (f64, f64, f64, f64) {
        let (x1, y1) = self.pixel_to_world(self.width as f64, self.height as f64);
        (self.x0, y1, x1, self.y0)
    }

    /// Emprise lon/lat (échantillonnage des bords pour tenir compte de la courbure UTM).
    pub fn lonlat_bbox(&self) -> BBox {
        let mut pts = Vec::with_capacity(84);
        let steps = 20;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let (w, h) = (self.width as f64, self.height as f64);
            for (c, r) in [(t * w, 0.0), (t * w, h), (0.0, t * h), (w, t * h)] {
                let (x, y) = self.pixel_to_world(c, r);
                pts.push(self.crs.to_lonlat(x, y));
            }
        }
        BBox::from_points(&pts).expect("grille non vide")
    }

    /// Grille couvrant une emprise lon/lat dans un CRS donné, alignée sur des multiples de `res`
    /// (ce qui garantit l'alignement avec les tuiles Sentinel-2 / Landsat).
    pub fn for_bbox(bbox: &BBox, crs: Crs, res: f64) -> Grid {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let steps = 20;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let lon = bbox.min_lon + t * (bbox.max_lon - bbox.min_lon);
            let lat = bbox.min_lat + t * (bbox.max_lat - bbox.min_lat);
            for p in [
                LonLat::new(lon, bbox.min_lat),
                LonLat::new(lon, bbox.max_lat),
                LonLat::new(bbox.min_lon, lat),
                LonLat::new(bbox.max_lon, lat),
            ] {
                let (x, y) = crs.from_lonlat(p);
                xs.push(x);
                ys.push(y);
            }
        }
        let fmin = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
        let fmax = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let x0 = (fmin(&xs) / res).floor() * res;
        let y0 = (fmax(&ys) / res).ceil() * res;
        let x1 = (fmax(&xs) / res).ceil() * res;
        let y1 = (fmin(&ys) / res).floor() * res;
        let width = (((x1 - x0) / res).round() as usize).max(1);
        let height = (((y0 - y1) / res).round() as usize).max(1);
        Grid::new(crs, x0, y0, res, res, width, height)
    }

    /// Sous-grille (fenêtre pixel).
    pub fn window(&self, col0: usize, row0: usize, width: usize, height: usize) -> Grid {
        let (x0, y0) = self.pixel_to_world(col0 as f64, row0 as f64);
        Grid {
            x0,
            y0,
            width,
            height,
            ..*self
        }
    }

    /// Fenêtre pixel (col0, row0, w, h) de `self` couvrant la grille `other` (+ marge), bornée.
    /// Renvoie None si pas d'intersection.
    pub fn covering_window(
        &self,
        other: &Grid,
        margin: usize,
    ) -> Option<(usize, usize, usize, usize)> {
        let mut cmin = f64::INFINITY;
        let mut cmax = f64::NEG_INFINITY;
        let mut rmin = f64::INFINITY;
        let mut rmax = f64::NEG_INFINITY;
        let steps = 16;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let (w, h) = (other.width as f64, other.height as f64);
            for (c, r) in [(t * w, 0.0), (t * w, h), (0.0, t * h), (w, t * h)] {
                let (x, y) = other.pixel_to_world(c, r);
                let (sx, sy) = if other.crs == self.crs {
                    (x, y)
                } else {
                    self.crs.from_lonlat(other.crs.to_lonlat(x, y))
                };
                let (pc, pr) = self.world_to_pixel(sx, sy);
                cmin = cmin.min(pc);
                cmax = cmax.max(pc);
                rmin = rmin.min(pr);
                rmax = rmax.max(pr);
            }
        }
        let m = margin as f64;
        let c0 = (cmin.floor() - m).max(0.0);
        let r0 = (rmin.floor() - m).max(0.0);
        let c1 = (cmax.ceil() + m).min(self.width as f64);
        let r1 = (rmax.ceil() + m).min(self.height as f64);
        if !(c1 > c0 && r1 > r0) {
            return None;
        }
        Some((
            c0 as usize,
            r0 as usize,
            (c1 - c0) as usize,
            (r1 - r0) as usize,
        ))
    }

    /// Surface d'un pixel en m² (approximation pour WGS84).
    pub fn pixel_area_m2(&self) -> f64 {
        match self.crs {
            Crs::Utm { .. } => self.res_x * self.res_y,
            Crs::Wgs84 => {
                let lat = (self.y0 - self.res_y * self.height as f64 / 2.0).to_radians();
                let m_per_deg = 111_320.0;
                self.res_x * m_per_deg * lat.cos() * self.res_y * m_per_deg
            }
        }
    }

    pub fn approx_eq(&self, o: &Grid) -> bool {
        let tol = self.res_x.min(o.res_x) * 1e-6;
        self.crs == o.crs
            && self.width == o.width
            && self.height == o.height
            && (self.x0 - o.x0).abs() <= tol
            && (self.y0 - o.y0).abs() <= tol
            && (self.res_x - o.res_x).abs() <= tol
            && (self.res_y - o.res_y).abs() <= tol
    }
}

/// Statistiques robustes d'un raster.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Stats {
    pub count: usize,
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    pub median: f64,
    /// Écart absolu médian (non mis à l'échelle).
    pub mad: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Raster {
    pub grid: Grid,
    pub data: Vec<f32>,
}

impl Raster {
    pub fn new(grid: Grid, data: Vec<f32>) -> Self {
        assert_eq!(
            grid.len(),
            data.len(),
            "taille des données ≠ taille de la grille"
        );
        Self { grid, data }
    }

    pub fn filled(grid: Grid, v: f32) -> Self {
        Self {
            grid,
            data: vec![v; grid.len()],
        }
    }

    pub fn width(&self) -> usize {
        self.grid.width
    }

    pub fn height(&self) -> usize {
        self.grid.height
    }

    #[inline]
    pub fn idx(&self, col: usize, row: usize) -> usize {
        row * self.grid.width + col
    }

    #[inline]
    pub fn get(&self, col: usize, row: usize) -> f32 {
        self.data[row * self.grid.width + col]
    }

    #[inline]
    pub fn set(&mut self, col: usize, row: usize, v: f32) {
        let w = self.grid.width;
        self.data[row * w + col] = v;
    }

    pub fn valid_count(&self) -> usize {
        self.data.iter().filter(|v| v.is_finite()).count()
    }

    pub fn valid_fraction(&self) -> f64 {
        if self.data.is_empty() {
            0.0
        } else {
            self.valid_count() as f64 / self.data.len() as f64
        }
    }

    pub fn map(&self, f: impl Fn(f32) -> f32 + Sync) -> Raster {
        Raster {
            grid: self.grid,
            data: self.data.par_iter().map(|&v| f(v)).collect(),
        }
    }

    pub fn zip_map(&self, other: &Raster, f: impl Fn(f32, f32) -> f32 + Sync) -> Raster {
        assert!(self.grid.approx_eq(&other.grid), "grilles incompatibles");
        Raster {
            grid: self.grid,
            data: self
                .data
                .par_iter()
                .zip(other.data.par_iter())
                .map(|(&a, &b)| f(a, b))
                .collect(),
        }
    }

    /// Applique un masque : là où `mask` est faux, la valeur devient NaN.
    pub fn masked(&self, mask: &[bool]) -> Raster {
        assert_eq!(mask.len(), self.data.len());
        Raster {
            grid: self.grid,
            data: self
                .data
                .iter()
                .zip(mask)
                .map(|(&v, &m)| if m { v } else { f32::NAN })
                .collect(),
        }
    }

    pub fn stats(&self) -> Option<Stats> {
        let mut vals: Vec<f64> = self
            .data
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| v as f64)
            .collect();
        if vals.is_empty() {
            return None;
        }
        let n = vals.len();
        let mean = vals.iter().sum::<f64>() / n as f64;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        let min = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let median = median_in_place(&mut vals);
        let mut dev: Vec<f64> = vals.iter().map(|v| (v - median).abs()).collect();
        let mad = median_in_place(&mut dev);
        Some(Stats {
            count: n,
            mean,
            std: var.sqrt(),
            min,
            max,
            median,
            mad,
        })
    }

    /// Percentile (0..=100) des valeurs valides, interpolation linéaire.
    pub fn percentile(&self, p: f64) -> Option<f64> {
        let mut vals: Vec<f64> = self
            .data
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| v as f64)
            .collect();
        percentile_of(&mut vals, p)
    }

    /// Ré-échantillonne vers une grille cible (reprojection UTM↔UTM↔WGS84 incluse).
    pub fn resample(&self, target: &Grid, method: Resampling) -> Raster {
        if self.grid.approx_eq(target) {
            return self.clone();
        }
        let src = &self.grid;
        let same_crs = src.crs == target.crs;
        let method = if method == Resampling::Average && (!same_crs || target.res_x <= src.res_x) {
            Resampling::Bilinear
        } else {
            method
        };
        let mut out = vec![f32::NAN; target.len()];
        out.par_chunks_mut(target.width)
            .enumerate()
            .for_each(|(row, line)| {
                for (col, slot) in line.iter_mut().enumerate() {
                    let (tx, ty) = target.center(col, row);
                    let (sx, sy) = if same_crs {
                        (tx, ty)
                    } else {
                        src.crs.from_lonlat(target.crs.to_lonlat(tx, ty))
                    };
                    let (pc, pr) = src.world_to_pixel(sx, sy);
                    *slot = match method {
                        Resampling::Nearest => self.sample_nearest(pc, pr),
                        Resampling::Bilinear => self.sample_bilinear(pc - 0.5, pr - 0.5),
                        Resampling::Average => {
                            let half_c = target.res_x / src.res_x / 2.0;
                            let half_r = target.res_y / src.res_y / 2.0;
                            self.sample_average(pc - half_c, pr - half_r, pc + half_c, pr + half_r)
                        }
                    };
                }
            });
        Raster::new(*target, out)
    }

    fn sample_nearest(&self, pc: f64, pr: f64) -> f32 {
        if pc < 0.0 || pr < 0.0 {
            return f32::NAN;
        }
        let (c, r) = (pc.floor() as usize, pr.floor() as usize);
        if c >= self.grid.width || r >= self.grid.height {
            return f32::NAN;
        }
        self.get(c, r)
    }

    /// Bilinéaire sur centres de pixels ; renormalise si des voisins sont NaN.
    fn sample_bilinear(&self, fc: f64, fr: f64) -> f32 {
        let (w, h) = (self.grid.width as i64, self.grid.height as i64);
        if fc < -0.5 || fr < -0.5 || fc > w as f64 - 0.5 || fr > h as f64 - 0.5 {
            return f32::NAN;
        }
        let c0 = fc.floor() as i64;
        let r0 = fr.floor() as i64;
        let (dc, dr) = (fc - c0 as f64, fr - r0 as f64);
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for (oc, or, wt) in [
            (0, 0, (1.0 - dc) * (1.0 - dr)),
            (1, 0, dc * (1.0 - dr)),
            (0, 1, (1.0 - dc) * dr),
            (1, 1, dc * dr),
        ] {
            let (c, r) = ((c0 + oc).clamp(0, w - 1), (r0 + or).clamp(0, h - 1));
            let v = self.get(c as usize, r as usize);
            if v.is_finite() && wt > 0.0 {
                acc += v as f64 * wt;
                wsum += wt;
            }
        }
        if wsum > 1e-12 {
            (acc / wsum) as f32
        } else {
            f32::NAN
        }
    }

    fn sample_average(&self, c0: f64, r0: f64, c1: f64, r1: f64) -> f32 {
        let ci0 = (c0 - 0.5).ceil().max(0.0) as usize;
        let ri0 = (r0 - 0.5).ceil().max(0.0) as usize;
        let ci1 = ((c1 - 0.5).ceil().max(0.0) as usize).min(self.grid.width);
        let ri1 = ((r1 - 0.5).ceil().max(0.0) as usize).min(self.grid.height);
        let mut s = 0.0f64;
        let mut n = 0usize;
        for r in ri0..ri1 {
            for c in ci0..ci1 {
                let v = self.get(c, r);
                if v.is_finite() {
                    s += v as f64;
                    n += 1;
                }
            }
        }
        if n > 0 {
            (s / n as f64) as f32
        } else {
            self.sample_nearest((c0 + c1) / 2.0, (r0 + r1) / 2.0)
        }
    }

    /// Extrait une fenêtre pixel.
    pub fn crop(&self, col0: usize, row0: usize, w: usize, h: usize) -> Raster {
        let grid = self.grid.window(col0, row0, w, h);
        let mut data = Vec::with_capacity(w * h);
        for r in row0..row0 + h {
            let s = r * self.grid.width + col0;
            data.extend_from_slice(&self.data[s..s + w]);
        }
        Raster::new(grid, data)
    }
}

/// Médiane (modifie l'ordre du vecteur).
pub fn median_in_place(v: &mut [f64]) -> f64 {
    let n = v.len();
    assert!(n > 0);
    let mid = n / 2;
    v.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
    let hi = v[mid];
    if n % 2 == 1 {
        hi
    } else {
        let lo = v[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (lo + hi) / 2.0
    }
}

pub fn percentile_of(v: &mut [f64], p: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = p.clamp(0.0, 100.0) / 100.0;
    let pos = p * (v.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    Some(v[lo] + (v[hi] - v[lo]) * (pos - lo as f64))
}

/// Composite médian pixel à pixel (ignore les NaN) — réduit nuages résiduels et chatoiement SAR.
pub fn median_composite(rasters: &[Raster]) -> Option<Raster> {
    let first = rasters.first()?;
    for r in rasters {
        assert!(
            first.grid.approx_eq(&r.grid),
            "grilles incompatibles dans le composite"
        );
    }
    let n = first.data.len();
    let data: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut vals: Vec<f64> = rasters
                .iter()
                .map(|r| r.data[i])
                .filter(|v| v.is_finite())
                .map(f64::from)
                .collect();
            if vals.is_empty() {
                f32::NAN
            } else {
                median_in_place(&mut vals) as f32
            }
        })
        .collect();
    Some(Raster::new(first.grid, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utm31() -> Crs {
        Crs::Utm {
            zone: 31,
            north: true,
        }
    }

    fn ramp(grid: Grid) -> Raster {
        let mut r = Raster::filled(grid, 0.0);
        for row in 0..grid.height {
            for col in 0..grid.width {
                r.set(col, row, (col + 10 * row) as f32);
            }
        }
        r
    }

    #[test]
    fn grille_coordonnees() {
        let g = Grid::new(utm31(), 399_960.0, 1_800_000.0, 10.0, 10.0, 100, 50);
        assert_eq!(g.center(0, 0), (399_965.0, 1_799_995.0));
        assert_eq!(g.world_to_pixel(399_965.0, 1_799_995.0), (0.5, 0.5));
        assert_eq!(g.bounds(), (399_960.0, 1_799_500.0, 400_960.0, 1_800_000.0));
        let w = g.window(10, 5, 20, 20);
        assert_eq!(w.center(0, 0), g.center(10, 5));
        assert_eq!(g.pixel_area_m2(), 100.0);
    }

    #[test]
    fn grille_pour_bbox_alignee() {
        let b = BBox::new(2.3, 15.4, 2.5, 15.6).unwrap();
        let g = Grid::for_bbox(&b, utm31(), 20.0);
        assert_eq!(g.x0 % 20.0, 0.0);
        assert_eq!(g.y0 % 20.0, 0.0);
        // ~0.2° ≈ 21.5 km en x, 22.1 km en y
        assert!((1000..1200).contains(&g.width), "{}", g.width);
        assert!((1050..1200).contains(&g.height), "{}", g.height);
        let ll = g.lonlat_bbox();
        assert!(ll.min_lon <= 2.3 && ll.max_lon >= 2.5 && ll.min_lat <= 15.4 && ll.max_lat >= 15.6);
    }

    #[test]
    fn fenetre_couvrante() {
        let big = Grid::new(utm31(), 0.0, 1000.0, 10.0, 10.0, 100, 100);
        let small = Grid::new(utm31(), 200.0, 800.0, 20.0, 20.0, 5, 5);
        assert_eq!(big.covering_window(&small, 0), Some((20, 20, 10, 10)));
        assert_eq!(big.covering_window(&small, 2), Some((18, 18, 14, 14)));
        let outside = Grid::new(utm31(), 5000.0, 800.0, 20.0, 20.0, 5, 5);
        assert_eq!(big.covering_window(&outside, 0), None);
    }

    #[test]
    fn stats_et_percentiles() {
        let g = Grid::new(utm31(), 0.0, 0.0, 1.0, 1.0, 5, 1);
        let r = Raster::new(g, vec![1.0, 2.0, f32::NAN, 4.0, 100.0]);
        let s = r.stats().unwrap();
        assert_eq!(s.count, 4);
        assert_eq!(s.median, 3.0);
        assert_eq!(s.min, 1.0);
        assert_eq!(s.max, 100.0);
        assert_eq!(s.mad, 1.5);
        assert_eq!(r.percentile(0.0), Some(1.0));
        assert_eq!(r.percentile(100.0), Some(100.0));
        assert_eq!(r.percentile(50.0), Some(3.0));
        assert!(Raster::filled(g, f32::NAN).stats().is_none());
        assert_eq!(r.valid_fraction(), 0.8);
    }

    #[test]
    fn reechantillonnage_identite_et_plus_proche() {
        let g = Grid::new(utm31(), 0.0, 100.0, 10.0, 10.0, 10, 10);
        let r = ramp(g);
        assert_eq!(r.resample(&g, Resampling::Bilinear), r);
        let shifted = g.window(2, 3, 4, 4);
        let n = r.resample(&shifted, Resampling::Nearest);
        assert_eq!(n.get(0, 0), r.get(2, 3));
        let b = r.resample(&shifted, Resampling::Bilinear);
        assert_eq!(b.get(1, 1), r.get(3, 4));
    }

    #[test]
    fn reechantillonnage_bilineaire_rampe() {
        // Rampe linéaire → l'interpolation bilinéaire doit être exacte au milieu.
        let g = Grid::new(utm31(), 0.0, 100.0, 10.0, 10.0, 10, 10);
        let r = ramp(g);
        let half = Grid::new(utm31(), 5.0, 95.0, 10.0, 10.0, 8, 8);
        let b = r.resample(&half, Resampling::Bilinear);
        assert!((b.get(0, 0) - 5.5).abs() < 1e-5, "{}", b.get(0, 0)); // moyenne de 0,1,10,11
    }

    #[test]
    fn reechantillonnage_moyenne() {
        let g = Grid::new(utm31(), 0.0, 20.0, 10.0, 10.0, 2, 2);
        let r = Raster::new(g, vec![1.0, 2.0, 3.0, f32::NAN]);
        let coarse = Grid::new(utm31(), 0.0, 20.0, 20.0, 20.0, 1, 1);
        let a = r.resample(&coarse, Resampling::Average);
        assert!((a.get(0, 0) - 2.0).abs() < 1e-6);
    }

    #[test]
    fn reechantillonnage_hors_emprise_nan() {
        let g = Grid::new(utm31(), 0.0, 100.0, 10.0, 10.0, 10, 10);
        let r = ramp(g);
        let far = Grid::new(utm31(), 10_000.0, 100.0, 10.0, 10.0, 3, 3);
        assert_eq!(r.resample(&far, Resampling::Bilinear).valid_count(), 0);
        assert_eq!(r.resample(&far, Resampling::Nearest).valid_count(), 0);
    }

    #[test]
    fn reprojection_utm_vers_wgs84_et_retour() {
        let b = BBox::new(2.9, 15.0, 3.1, 15.2).unwrap();
        let g = Grid::for_bbox(&b, utm31(), 100.0);
        let mut r = Raster::filled(g, 0.0);
        for row in 0..g.height {
            for col in 0..g.width {
                let (x, y) = g.center(col, row);
                r.set(col, row, ((x - g.x0) / 1000.0 + (g.y0 - y) / 1000.0) as f32);
            }
        }
        let geo = Grid::new(Crs::Wgs84, 2.95, 15.15, 0.001, 0.001, 100, 100);
        let rg = r.resample(&geo, Resampling::Bilinear);
        assert_eq!(rg.valid_count(), 100 * 100);
        // valeur à un point connu
        let p = geo.center_lonlat(50, 50);
        let (x, y) = utm31().from_lonlat(p);
        let expected = (x - g.x0) / 1000.0 + (g.y0 - y) / 1000.0;
        assert!((rg.get(50, 50) as f64 - expected).abs() < 1e-3);
    }

    #[test]
    fn composite_median() {
        let g = Grid::new(utm31(), 0.0, 0.0, 1.0, 1.0, 2, 1);
        let rs = vec![
            Raster::new(g, vec![1.0, f32::NAN]),
            Raster::new(g, vec![100.0, f32::NAN]),
            Raster::new(g, vec![2.0, f32::NAN]),
        ];
        let m = median_composite(&rs).unwrap();
        assert_eq!(m.data[0], 2.0);
        assert!(m.data[1].is_nan());
        assert!(median_composite(&[]).is_none());
    }

    #[test]
    fn crop_et_masque() {
        let g = Grid::new(utm31(), 0.0, 100.0, 10.0, 10.0, 10, 10);
        let r = ramp(g);
        let c = r.crop(2, 3, 3, 2);
        assert_eq!(c.data, vec![32.0, 33.0, 34.0, 42.0, 43.0, 44.0]);
        assert_eq!(c.grid.center(0, 0), g.center(2, 3));
        let m = c.masked(&[true, false, true, true, true, false]);
        assert!(m.data[1].is_nan() && m.data[5].is_nan() && m.data[0] == 32.0);
    }
}
