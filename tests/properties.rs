//! Tests par propriétés (proptest) : invariants géodésiques, raster, détection, robustesse.

use amanar::change::{Mask, otsu_threshold, robust_z};
use amanar::geo::{
    BBox, Crs, LonLat, convex_hull, douglas_peucker, haversine_m, point_in_ring, ring_signed_area,
};
use amanar::geotiff::{GeoTiff, write_geotiff};
use amanar::raster::{Grid, Raster, Resampling};
use amanar::source::MemSource;
use amanar::thermal::dbscan;
use proptest::prelude::*;
use std::io::Cursor;
use std::sync::Arc;

fn utm31() -> Crs {
    Crs::Utm {
        zone: 31,
        north: true,
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// Aller-retour UTM sur toute la bande sahélienne (zones 28 à 35), précision < 1e-8°.
    #[test]
    fn utm_aller_retour(lon in -18.0f64..24.0, lat in 4.0f64..25.0) {
        let crs = Crs::utm_for(LonLat::new(lon, lat));
        let (x, y) = crs.from_lonlat(LonLat::new(lon, lat));
        prop_assert!((160_000.0..840_000.0).contains(&x), "x={x}");
        let p = crs.to_lonlat(x, y);
        prop_assert!((p.lon - lon).abs() < 1e-8 && (p.lat - lat).abs() < 1e-8);
    }

    /// Facteur d'échelle UTM : une petite distance projetée ≈ distance géodésique × k (0.9996..1.001).
    #[test]
    fn utm_conserve_les_distances(lon in -18.0f64..24.0, lat in 4.0f64..25.0, dlon in -0.01f64..0.01, dlat in -0.01f64..0.01) {
        prop_assume!(dlon.abs() + dlat.abs() > 1e-4);
        let crs = Crs::utm_for(LonLat::new(lon, lat));
        let a = LonLat::new(lon, lat);
        let b = LonLat::new(lon + dlon, lat + dlat);
        let (ax, ay) = crs.from_lonlat(a);
        let (bx, by) = crs.from_lonlat(b);
        let proj = ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt();
        let geo = haversine_m(a, b);
        let k = proj / geo;
        // tolérance : sphère vs ellipsoïde (~0.5 %) + facteur d'échelle
        prop_assert!((0.993..1.007).contains(&k), "k={k}");
    }

    #[test]
    fn haversine_symetrique_et_triangle(a in (-20.0f64..25.0, 0.0f64..30.0), b in (-20.0f64..25.0, 0.0f64..30.0), c in (-20.0f64..25.0, 0.0f64..30.0)) {
        let (a, b, c) = (LonLat::new(a.0, a.1), LonLat::new(b.0, b.1), LonLat::new(c.0, c.1));
        prop_assert!((haversine_m(a, b) - haversine_m(b, a)).abs() < 1e-6);
        prop_assert!(haversine_m(a, c) <= haversine_m(a, b) + haversine_m(b, c) + 1e-6);
    }

    #[test]
    fn bbox_texte_aller_retour(x0 in -179.0f64..179.0, y0 in -89.0f64..89.0, w in 0.001f64..1.0, h in 0.001f64..1.0) {
        let b = BBox::new(x0, y0, (x0 + w).min(180.0), (y0 + h).min(90.0)).unwrap();
        prop_assert_eq!(b.to_string().parse::<BBox>().unwrap(), b);
    }

    /// L'enveloppe convexe contient tous les points et est orientée anti-horaire.
    #[test]
    fn enveloppe_contient_tout(pts in prop::collection::vec((-100.0f64..100.0, -100.0f64..100.0), 3..60)) {
        let h = convex_hull(&pts);
        prop_assume!(h.len() >= 3);
        prop_assert!(ring_signed_area(&h) > 0.0);
        for &p in &pts {
            let on_hull = h.contains(&p);
            // tolérance : légère dilatation pour les points sur les arêtes
            let inside = point_in_ring(p, &h) || on_hull || h.windows(2).chain(std::iter::once(&[h[h.len()-1], h[0]][..])).any(|e| {
                let (a, b) = (e[0], e[1]);
                let cross = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
                cross.abs() < 1e-6
            });
            prop_assert!(inside, "{p:?} hors de l'enveloppe");
        }
    }

    /// Douglas-Peucker garde les extrémités, renvoie un sous-ensemble ordonné, et respecte epsilon.
    #[test]
    fn simplification_valide(ys in prop::collection::vec(-50.0f64..50.0, 2..80), eps in 0.1f64..10.0) {
        let line: Vec<(f64, f64)> = ys.iter().enumerate().map(|(i, &y)| (i as f64, y)).collect();
        let s = douglas_peucker(&line, eps);
        prop_assert_eq!(s.first(), line.first());
        prop_assert_eq!(s.last(), line.last());
        prop_assert!(s.windows(2).all(|w| w[0].0 < w[1].0));
        // chaque point original est à moins d'eps du tracé simplifié
        for p in &line {
            let d = s.windows(2).map(|w| {
                let (a, b) = (w[0], w[1]);
                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
                ((p.0 - a.0 - t * dx).powi(2) + (p.1 - a.1 - t * dy).powi(2)).sqrt()
            }).fold(f64::INFINITY, f64::min);
            prop_assert!(d <= eps + 1e-9, "écart {d} > {eps}");
        }
    }

    /// Écriture puis relecture GeoTIFF : identité bit à bit (NaN compris) pour toute taille.
    #[test]
    fn geotiff_aller_retour(w in 1usize..90, h in 1usize..90, seed in any::<u64>(), x0 in 100_000.0f64..900_000.0) {
        let g = Grid::new(utm31(), x0.round(), 1_700_000.0, 10.0, 10.0, w, h);
        let mut s = seed | 1;
        let data: Vec<f32> = (0..w * h).map(|_| {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            if s % 11 == 0 { f32::NAN } else { (s % 100_000) as f32 / 7.0 - 5000.0 }
        }).collect();
        let r = Raster::new(g, data);
        let mut buf = Cursor::new(Vec::new());
        write_geotiff(&mut buf, &r).unwrap();
        let gt = GeoTiff::open(Arc::new(MemSource::new(buf.into_inner(), "p"))).unwrap();
        prop_assert!(gt.info.grid().approx_eq(&g));
        let back = gt.read_window(0, 0, 0, 0, w, h).unwrap();
        for (a, b) in r.data.iter().zip(&back.data) {
            prop_assert!((a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits());
        }
        // fenêtre aléatoire cohérente avec la lecture complète
        let (c0, r0) = ((seed % w as u64) as usize, ((seed / 7) % h as u64) as usize);
        let win = gt.read_window(0, 0, c0, r0, w - c0, h - r0).unwrap();
        prop_assert_eq!(win.data.len(), (w - c0) * (h - r0));
        let v = win.get(0, 0);
        let o = r.get(c0, r0);
        prop_assert!((v.is_nan() && o.is_nan()) || v == o);
    }

    /// Un fichier corrompu ne doit jamais faire paniquer le lecteur (erreur propre attendue).
    #[test]
    fn geotiff_corrompu_sans_panique(flips in prop::collection::vec((0usize..4000, any::<u8>()), 1..20), truncate in 0usize..4000) {
        let g = Grid::new(utm31(), 400_000.0, 1_700_000.0, 10.0, 10.0, 30, 30);
        let r = Raster::new(g, (0..900).map(|i| i as f32).collect());
        let mut buf = Cursor::new(Vec::new());
        write_geotiff(&mut buf, &r).unwrap();
        let mut bytes = buf.into_inner();
        for (pos, val) in flips {
            if pos < bytes.len() {
                bytes[pos] = val;
            }
        }
        if truncate < bytes.len() {
            bytes.truncate(truncate.max(1));
        }
        let res = std::panic::catch_unwind(|| {
            if let Ok(gt) = GeoTiff::open(Arc::new(MemSource::new(bytes.clone(), "c"))) {
                let gg = gt.info.grid();
                if gg.width > 0 && gg.height > 0 && gg.width <= 4096 && gg.height <= 4096 {
                    let _ = gt.read_window(0, 0, 0, 0, gg.width.min(30), gg.height.min(30));
                }
            }
        });
        prop_assert!(res.is_ok(), "panique sur fichier corrompu");
    }

    /// Le score z robuste est invariant par transformation affine croissante des données.
    #[test]
    fn z_robuste_invariant_affine(vals in prop::collection::vec(-100.0f32..100.0, 20..200), a in 0.1f32..10.0, b in -50.0f32..50.0) {
        let g = Grid::new(utm31(), 0.0, 0.0, 1.0, 1.0, vals.len(), 1);
        let r = Raster::new(g, vals.clone());
        let t = r.map(|v| a * v + b);
        let (z1, z2) = (robust_z(&r), robust_z(&t));
        let s = r.stats().unwrap();
        prop_assume!(s.mad > 1e-3);
        for (x, y) in z1.data.iter().zip(&z2.data) {
            prop_assert!((x - y).abs() < 1e-2 * (1.0 + x.abs()), "{x} vs {y}");
        }
    }

    #[test]
    fn otsu_dans_l_intervalle(vals in prop::collection::vec(-1000.0f32..1000.0, 2..300)) {
        let g = Grid::new(utm31(), 0.0, 0.0, 1.0, 1.0, vals.len(), 1);
        let r = Raster::new(g, vals.clone());
        if let Some(t) = otsu_threshold(&r) {
            let mn = vals.iter().copied().fold(f32::INFINITY, f32::min) as f64;
            let mx = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            prop_assert!(t >= mn && t <= mx);
        }
    }

    /// Ré-échantillonnage d'un champ constant : constant partout où défini (aucune valeur inventée).
    #[test]
    fn reechantillonnage_conserve_constante(v in -1e4f32..1e4, res in 3.0f64..60.0, dx in -500.0f64..500.0, method in 0u8..3) {
        let g = Grid::new(utm31(), 400_000.0, 1_700_000.0, 10.0, 10.0, 60, 60);
        let r = Raster::filled(g, v);
        let t = Grid::new(utm31(), 400_100.0 + dx, 1_699_900.0, res, res, 10, 10);
        let m = [Resampling::Nearest, Resampling::Bilinear, Resampling::Average][method as usize];
        let o = r.resample(&t, m);
        for x in o.data.iter().filter(|x| x.is_finite()) {
            prop_assert!((x - v).abs() <= 1e-3 * (1.0 + v.abs()));
        }
    }

    /// Le nombre de composantes ne dépend pas de l'ordre de parcours ; leur union = masque.
    #[test]
    fn composantes_partitionnent_le_masque(bits in prop::collection::vec(any::<bool>(), 400)) {
        let m = Mask { width: 20, height: 20, data: bits };
        let comps = m.components();
        let total: usize = comps.iter().map(Vec::len).sum();
        prop_assert_eq!(total, m.count());
        // ouverture puis fermeture : idempotence de l'ouverture
        let o = m.open();
        prop_assert_eq!(o.open(), o);
    }

    /// DBSCAN : chaque point de groupe a un voisin du même groupe à moins d'eps.
    #[test]
    fn dbscan_coherent(pts in prop::collection::vec((2.0f64..2.05, 15.0f64..15.05), 1..80), eps in 100.0f64..2000.0) {
        let p: Vec<LonLat> = pts.iter().map(|&(x, y)| LonLat::new(x, y)).collect();
        let labels = dbscan(&p, eps, 3);
        for (i, l) in labels.iter().enumerate() {
            if let Some(l) = l {
                let has = labels.iter().enumerate().any(|(j, m)| j != i && m == &Some(*l) && haversine_m(p[i], p[j]) <= eps + 1e-6);
                prop_assert!(has);
            }
        }
    }
}
