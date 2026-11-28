//! Détection de changements : scores robustes, seuillage, morphologie, composantes connexes.

use crate::geo::{LonLat, Pt, convex_hull};
use crate::raster::{Grid, Raster};
use rayon::prelude::*;
use serde::Serialize;

/// Score z robuste : (x - médiane) / (1.4826 · MAD). Insensible aux changements eux-mêmes.
pub fn robust_z(r: &Raster) -> Raster {
    let Some(s) = r.stats() else { return r.clone() };
    let sigma = if s.mad > 1e-12 {
        1.4826 * s.mad
    } else if s.std > 1e-12 {
        s.std
    } else {
        1.0
    };
    let med = s.median;
    r.map(move |v| {
        if v.is_finite() {
            ((v as f64 - med) / sigma) as f32
        } else {
            f32::NAN
        }
    })
}

/// Rapport logarithmique SAR en dB : 10·log10(après / avant).
pub fn log_ratio_db(before: &Raster, after: &Raster) -> Raster {
    before.zip_map(after, |b, a| {
        if b > 0.0 && a > 0.0 && a.is_finite() && b.is_finite() {
            10.0 * (a / b).log10()
        } else {
            f32::NAN
        }
    })
}

/// Différence simple après - avant.
pub fn difference(before: &Raster, after: &Raster) -> Raster {
    before.zip_map(after, |b, a| a - b)
}

/// Magnitude du vecteur de changement (CVA) sur plusieurs bandes normalisées.
pub fn change_vector_magnitude(pairs: &[(&Raster, &Raster)]) -> Raster {
    assert!(!pairs.is_empty());
    let zs: Vec<Raster> = pairs
        .iter()
        .map(|(b, a)| robust_z(&difference(b, a)))
        .collect();
    let mut out = zs[0].map(|_| 0.0);
    for (i, v) in out.data.iter_mut().enumerate() {
        let mut s = 0.0f32;
        let mut any_nan = false;
        for z in &zs {
            let x = z.data[i];
            if !x.is_finite() {
                any_nan = true;
                break;
            }
            s += x * x;
        }
        *v = if any_nan {
            f32::NAN
        } else {
            (s / zs.len() as f32).sqrt()
        };
    }
    out
}

/// Seuil d'Otsu sur les valeurs valides (histogramme 256 classes).
pub fn otsu_threshold(r: &Raster) -> Option<f64> {
    let vals: Vec<f64> = r
        .data
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| v as f64)
        .collect();
    if vals.len() < 2 {
        return None;
    }
    let min = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if (max - min).abs() < 1e-12 {
        return None;
    }
    const BINS: usize = 256;
    let mut hist = [0u64; BINS];
    for v in &vals {
        let b = (((v - min) / (max - min)) * (BINS - 1) as f64).round() as usize;
        hist[b.min(BINS - 1)] += 1;
    }
    let total = vals.len() as f64;
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let (mut w_b, mut sum_b, mut best, mut best_t) = (0.0, 0.0, -1.0, 0usize);
    for (t, &c) in hist.iter().enumerate() {
        w_b += c as f64;
        if w_b == 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0.0 {
            break;
        }
        sum_b += t as f64 * c as f64;
        let m_b = sum_b / w_b;
        let m_f = (sum_all - sum_b) / w_f;
        let between = w_b * w_f * (m_b - m_f).powi(2);
        if between > best {
            best = between;
            best_t = t;
        }
    }
    Some(min + (best_t as f64 + 0.5) / (BINS - 1) as f64 * (max - min))
}

/// Filtre moyenneur NaN-tolérant (images intégrales) — réduction du chatoiement SAR.
pub fn mean_filter(r: &Raster, radius: usize) -> Raster {
    let (w, h) = (r.width(), r.height());
    let mut sum = vec![0.0f64; (w + 1) * (h + 1)];
    let mut cnt = vec![0u32; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut rs = 0.0;
        let mut rc = 0u32;
        for x in 0..w {
            let v = r.get(x, y);
            if v.is_finite() {
                rs += v as f64;
                rc += 1;
            }
            let i = (y + 1) * (w + 1) + x + 1;
            sum[i] = sum[i - (w + 1)] + rs;
            cnt[i] = cnt[i - (w + 1)] + rc;
        }
    }
    let mut out = vec![f32::NAN; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, line)| {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        for (x, slot) in line.iter_mut().enumerate() {
            if !r.get(x, y).is_finite() {
                continue;
            }
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            let a = |yy: usize, xx: usize| yy * (w + 1) + xx;
            let s = sum[a(y1, x1)] - sum[a(y0, x1)] - sum[a(y1, x0)] + sum[a(y0, x0)];
            let c = cnt[a(y1, x1)] + cnt[a(y0, x0)] - cnt[a(y0, x1)] - cnt[a(y1, x0)];
            if c > 0 {
                *slot = (s / c as f64) as f32;
            }
        }
    });
    Raster::new(r.grid, out)
}

/// Masque binaire.
#[derive(Debug, Clone, PartialEq)]
pub struct Mask {
    pub width: usize,
    pub height: usize,
    pub data: Vec<bool>,
}

impl Mask {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![false; width * height],
        }
    }

    pub fn from_fn(r: &Raster, f: impl Fn(f32) -> bool) -> Self {
        Self {
            width: r.width(),
            height: r.height(),
            data: r.data.iter().map(|&v| f(v)).collect(),
        }
    }

    /// Pixels où score ≥ seuil (NaN = faux).
    pub fn threshold(r: &Raster, t: f32) -> Self {
        Self::from_fn(r, |v| v.is_finite() && v >= t)
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> bool {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: bool) {
        let w = self.width;
        self.data[y * w + x] = v;
    }

    pub fn count(&self) -> usize {
        self.data.iter().filter(|&&b| b).count()
    }

    pub fn and(&self, o: &Mask) -> Mask {
        Mask {
            width: self.width,
            height: self.height,
            data: self
                .data
                .iter()
                .zip(&o.data)
                .map(|(a, b)| *a && *b)
                .collect(),
        }
    }

    pub fn or(&self, o: &Mask) -> Mask {
        Mask {
            width: self.width,
            height: self.height,
            data: self
                .data
                .iter()
                .zip(&o.data)
                .map(|(a, b)| *a || *b)
                .collect(),
        }
    }

    fn morph(&self, erode: bool) -> Mask {
        let (w, h) = (self.width as isize, self.height as isize);
        let mut out = Mask::new(self.width, self.height);
        for y in 0..h {
            for x in 0..w {
                let mut acc = erode;
                'n: for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (nx, ny) = (x + dx, y + dy);
                        let v = if nx < 0 || ny < 0 || nx >= w || ny >= h {
                            false
                        } else {
                            self.get(nx as usize, ny as usize)
                        };
                        if erode && !v {
                            acc = false;
                            break 'n;
                        }
                        if !erode && v {
                            acc = true;
                            break 'n;
                        }
                    }
                }
                out.set(x as usize, y as usize, acc);
            }
        }
        out
    }

    pub fn erode(&self) -> Mask {
        self.morph(true)
    }

    pub fn dilate(&self) -> Mask {
        self.morph(false)
    }

    /// Ouverture : supprime le bruit poivre.
    pub fn open(&self) -> Mask {
        self.erode().dilate()
    }

    /// Fermeture : comble les petits trous.
    pub fn close(&self) -> Mask {
        self.dilate().erode()
    }

    pub fn dilate_n(&self, n: usize) -> Mask {
        (0..n).fold(self.clone(), |m, _| m.dilate())
    }

    /// Étiquetage 8-connexe (parcours en largeur, pile explicite).
    pub fn components(&self) -> Vec<Vec<(u32, u32)>> {
        let (w, h) = (self.width, self.height);
        let mut seen = vec![false; w * h];
        let mut comps = Vec::new();
        let mut stack = Vec::new();
        for start in 0..w * h {
            if !self.data[start] || seen[start] {
                continue;
            }
            let mut comp = Vec::new();
            seen[start] = true;
            stack.push(start);
            while let Some(i) = stack.pop() {
                let (x, y) = (i % w, i / w);
                comp.push((x as u32, y as u32));
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                        if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                            continue;
                        }
                        let j = ny as usize * w + nx as usize;
                        if self.data[j] && !seen[j] {
                            seen[j] = true;
                            stack.push(j);
                        }
                    }
                }
            }
            comps.push(comp);
        }
        comps
    }
}

/// Région détectée et ses descripteurs géométriques.
#[derive(Debug, Clone, Serialize)]
pub struct Region {
    pub pixels: usize,
    pub area_m2: f64,
    pub centroid: LonLat,
    /// Contour (enveloppe convexe) en lon/lat, anneau fermé.
    pub polygon: Vec<LonLat>,
    /// Allongement : rapport des axes principaux (1 = compact, ≫1 = linéaire).
    pub elongation: f64,
    /// Compacité : surface des pixels / surface de l'enveloppe convexe (0..1).
    pub solidity: f64,
    pub bbox_px: (u32, u32, u32, u32),
    #[serde(skip)]
    pub members: Vec<(u32, u32)>,
}

impl Region {
    pub fn from_pixels(grid: &Grid, members: Vec<(u32, u32)>) -> Region {
        let n = members.len().max(1) as f64;
        let (mut sx, mut sy) = (0.0, 0.0);
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
        for &(x, y) in &members {
            sx += x as f64 + 0.5;
            sy += y as f64 + 0.5;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        let (cx, cy) = (sx / n, sy / n);
        let (mut cxx, mut cyy, mut cxy) = (0.0, 0.0, 0.0);
        for &(x, y) in &members {
            let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
            cxx += dx * dx;
            cyy += dy * dy;
            cxy += dx * dy;
        }
        // + 1/12 : variance d'un pixel unitaire (évite 0 pour une ligne d'un pixel)
        let (cxx, cyy, cxy) = (cxx / n + 1.0 / 12.0, cyy / n + 1.0 / 12.0, cxy / n);
        let tr = cxx + cyy;
        let det = cxx * cyy - cxy * cxy;
        let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
        let (l1, l2) = (tr / 2.0 + disc, (tr / 2.0 - disc).max(1e-12));
        let elongation = (l1 / l2).sqrt();

        let corners: Vec<Pt> = members
            .iter()
            .flat_map(|&(x, y)| {
                let (x, y) = (x as f64, y as f64);
                [(x, y), (x + 1.0, y), (x, y + 1.0), (x + 1.0, y + 1.0)]
            })
            .collect();
        let hull = convex_hull(&corners);
        let hull_area = crate::geo::ring_signed_area(&hull).abs().max(1.0);
        let solidity = (members.len() as f64 / hull_area).min(1.0);
        let mut polygon: Vec<LonLat> = hull
            .iter()
            .map(|&(c, r)| {
                let (wx, wy) = grid.pixel_to_world(c, r);
                grid.crs.to_lonlat(wx, wy)
            })
            .collect();
        if let Some(&f) = polygon.first() {
            polygon.push(f);
        }
        let (wx, wy) = grid.pixel_to_world(cx, cy);
        Region {
            pixels: members.len(),
            area_m2: members.len() as f64 * grid.pixel_area_m2(),
            centroid: grid.crs.to_lonlat(wx, wy),
            polygon,
            elongation,
            solidity,
            bbox_px: (x0, y0, x1, y1),
            members,
        }
    }

    /// Statistique d'un raster sur la région : (moyenne, max) des valeurs valides.
    pub fn sample(&self, r: &Raster) -> (f64, f64) {
        let mut s = 0.0;
        let mut n = 0usize;
        let mut mx = f64::NEG_INFINITY;
        for &(x, y) in &self.members {
            let v = r.get(x as usize, y as usize);
            if v.is_finite() {
                s += v as f64;
                n += 1;
                mx = mx.max(v as f64);
            }
        }
        if n == 0 {
            (f64::NAN, f64::NAN)
        } else {
            (s / n as f64, mx)
        }
    }
}

/// Extrait les régions d'un masque, filtrées par taille (pixels).
pub fn extract_regions(
    mask: &Mask,
    grid: &Grid,
    min_pixels: usize,
    max_pixels: usize,
) -> Vec<Region> {
    let mut regions: Vec<Region> = mask
        .components()
        .into_iter()
        .filter(|c| c.len() >= min_pixels && c.len() <= max_pixels)
        .map(|c| Region::from_pixels(grid, c))
        .collect();
    regions.sort_by_key(|r| std::cmp::Reverse(r.pixels));
    regions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::Crs;

    fn grid(w: usize, h: usize) -> Grid {
        Grid::new(
            Crs::Utm {
                zone: 31,
                north: true,
            },
            400_000.0,
            1_700_000.0,
            10.0,
            10.0,
            w,
            h,
        )
    }

    fn noise(w: usize, h: usize, seed: u64) -> Raster {
        let mut s = seed;
        let data = (0..w * h)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s % 10_000) as f32 / 10_000.0) - 0.5
            })
            .collect();
        Raster::new(grid(w, h), data)
    }

    #[test]
    fn z_robuste_insensible_aux_anomalies() {
        let mut r = noise(100, 100, 1);
        for i in 0..50 {
            r.data[i] = 1000.0;
        }
        let z = robust_z(&r);
        assert!(z.data[0] > 100.0);
        let s = z.stats().unwrap();
        assert!(s.median.abs() < 0.05, "{}", s.median);
        // constante → pas de division par zéro
        let c = Raster::filled(grid(3, 3), 5.0);
        assert!(robust_z(&c).data.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn log_ratio() {
        let g = grid(3, 1);
        let b = Raster::new(g, vec![0.1, 0.1, 0.0]);
        let a = Raster::new(g, vec![0.1, 1.0, 0.5]);
        let lr = log_ratio_db(&b, &a);
        assert_eq!(lr.data[0], 0.0);
        assert!((lr.data[1] - 10.0).abs() < 1e-5);
        assert!(lr.data[2].is_nan());
    }

    #[test]
    fn otsu_bimodal() {
        let g = grid(200, 1);
        let data: Vec<f32> = (0..200)
            .map(|i| {
                if i < 150 {
                    (i % 10) as f32 * 0.01
                } else {
                    5.0 + (i % 10) as f32 * 0.01
                }
            })
            .collect();
        let t = otsu_threshold(&Raster::new(g, data)).unwrap();
        assert!(t > 0.09 && t < 5.0, "{t}");
        assert!(otsu_threshold(&Raster::filled(g, 1.0)).is_none());
        assert!(otsu_threshold(&Raster::filled(g, f32::NAN)).is_none());
    }

    #[test]
    fn filtre_moyen() {
        let g = grid(5, 5);
        let mut r = Raster::filled(g, 1.0);
        r.set(2, 2, 26.0);
        r.set(0, 0, f32::NAN);
        let m = mean_filter(&r, 1);
        assert!((m.get(2, 2) - (8.0 + 26.0) / 9.0).abs() < 1e-5);
        assert!(m.get(0, 0).is_nan(), "le nodata reste nodata");
        assert!(
            (m.get(1, 0) - 1.0).abs() < 1e-6,
            "NaN ignoré dans la moyenne"
        );
        assert_eq!(mean_filter(&r, 0).get(2, 2), 26.0);
    }

    #[test]
    fn morphologie() {
        let mut m = Mask::new(10, 10);
        for y in 3..7 {
            for x in 3..7 {
                m.set(x, y, true);
            }
        }
        m.set(0, 9, true); // bruit isolé
        let o = m.open();
        assert!(!o.get(0, 9));
        assert_eq!(o.count(), 16);
        let mut holed = o.clone();
        holed.set(4, 4, false);
        assert!(holed.close().get(4, 4));
        assert_eq!(m.erode().count(), 4);
        assert_eq!(Mask::new(3, 3).dilate().count(), 0);
        assert_eq!(m.dilate_n(0), m);
    }

    #[test]
    fn composantes_8_connexes() {
        let mut m = Mask::new(6, 6);
        m.set(0, 0, true);
        m.set(1, 1, true); // diagonale → même composante
        m.set(4, 4, true);
        m.set(5, 5, true);
        m.set(5, 0, true);
        let mut c = m.components();
        c.sort_by_key(|v| std::cmp::Reverse(v.len()));
        assert_eq!(c.len(), 3);
        assert_eq!(c[0].len(), 2);
        // grand masque plein : pas de débordement de pile
        let big = Mask {
            width: 1000,
            height: 1000,
            data: vec![true; 1_000_000],
        };
        assert_eq!(big.components().len(), 1);
    }

    #[test]
    fn descripteurs_de_region() {
        let g = grid(50, 50);
        let square: Vec<(u32, u32)> = (10..20)
            .flat_map(|y| (10..20).map(move |x| (x, y)))
            .collect();
        let r = Region::from_pixels(&g, square);
        assert_eq!(r.pixels, 100);
        assert_eq!(r.area_m2, 10_000.0);
        assert!((r.elongation - 1.0).abs() < 0.01);
        assert!(r.solidity > 0.99);
        assert_eq!(r.polygon.first(), r.polygon.last());
        let c = g.crs.from_lonlat(r.centroid);
        assert!((c.0 - 400_150.0).abs() < 1e-3 && (c.1 - 1_699_850.0).abs() < 1e-3);

        let line: Vec<(u32, u32)> = (0..40).map(|x| (x, 5)).collect();
        let l = Region::from_pixels(&g, line);
        assert!(l.elongation > 30.0, "{}", l.elongation);

        let diag: Vec<(u32, u32)> = (0..30).map(|i| (i, i)).collect();
        let d = Region::from_pixels(&g, diag);
        assert!(
            d.elongation > 20.0 && d.solidity < 0.6,
            "{} {}",
            d.elongation,
            d.solidity
        );
    }

    #[test]
    fn extraction_filtree() {
        let g = grid(30, 30);
        let mut m = Mask::new(30, 30);
        for y in 0..5 {
            for x in 0..5 {
                m.set(x, y, true);
            }
        }
        m.set(20, 20, true);
        let rs = extract_regions(&m, &g, 2, 1000);
        assert_eq!(rs.len(), 1);
        assert_eq!(extract_regions(&m, &g, 1, 10).len(), 1);
        let mut v = Raster::filled(g, 2.0);
        v.set(0, 0, 10.0);
        let (mean, max) = rs[0].sample(&v);
        assert!((mean - (24.0 * 2.0 + 10.0) / 25.0).abs() < 1e-9 && max == 10.0);
    }

    #[test]
    fn cva_detecte_changement_multibande() {
        let b1 = noise(60, 60, 3);
        let b2 = noise(60, 60, 4);
        let mut a1 = noise(60, 60, 5);
        let mut a2 = noise(60, 60, 6);
        a1.set(30, 30, 5.0);
        a2.set(30, 30, 5.0);
        let m = change_vector_magnitude(&[(&b1, &a1), (&b2, &a2)]);
        let s = m.stats().unwrap();
        assert!(m.get(30, 30) as f64 > s.median * 5.0);
    }
}
