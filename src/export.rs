//! Exports : GeoJSON (complet / public agrégé), CSV, aperçus PNG, rapport Markdown.

use crate::fusion::{Confidence, Detection, Geometry};
use crate::geo::{BBox, LonLat};
use crate::raster::Raster;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

fn coord(p: &LonLat, precision: u32) -> Value {
    let f = 10f64.powi(precision as i32);
    json!([(p.lon * f).round() / f, (p.lat * f).round() / f])
}

pub fn geometry_json(g: &Geometry, precision: u32) -> Value {
    match g {
        Geometry::Point(p) => json!({"type": "Point", "coordinates": coord(p, precision)}),
        Geometry::LineString(l) => {
            json!({"type": "LineString", "coordinates": l.iter().map(|p| coord(p, precision)).collect::<Vec<_>>()})
        }
        Geometry::Polygon(r) => {
            json!({"type": "Polygon", "coordinates": [r.iter().map(|p| coord(p, precision)).collect::<Vec<_>>()]})
        }
    }
}

/// GeoJSON complet (usage interne : coordonnées précises).
pub fn detections_geojson(dets: &[Detection], meta: Value) -> Value {
    let features: Vec<Value> = dets
        .iter()
        .map(|d| {
            let mut props = serde_json::to_value(d).unwrap();
            let o = props.as_object_mut().unwrap();
            o.remove("geometry");
            o.insert("label".into(), json!(d.kind.label_fr()));
            o.insert("confidence_label".into(), json!(d.confidence.label()));
            o.insert("score".into(), json!((d.score * 1000.0).round() / 1000.0));
            json!({"type": "Feature", "id": d.id, "geometry": geometry_json(&d.geometry, 6), "properties": props})
        })
        .collect();
    json!({"type": "FeatureCollection", "amanar": meta, "features": features})
}

type Cell = (usize, BTreeMap<String, usize>, Confidence);

/// GeoJSON public : agrégation sur une grille de `cell_km`, sans géométrie précise, sans contexte
/// ACLED, seules les détections de confiance moyenne ou élevée, cellules ≥ `min_count`.
pub fn public_geojson(
    dets: &[Detection],
    aoi: &BBox,
    cell_km: f64,
    min_count: usize,
    period_label: &str,
) -> Value {
    let lat0 = aoi.center().lat;
    let dlat = cell_km / 110.574;
    let dlon = cell_km / (111.320 * lat0.to_radians().cos());
    let mut cells: BTreeMap<(i64, i64), Cell> = BTreeMap::new();
    for d in dets.iter().filter(|d| d.confidence >= Confidence::Moyenne) {
        let key = (
            (d.centroid.lon / dlon).floor() as i64,
            (d.centroid.lat / dlat).floor() as i64,
        );
        let e = cells
            .entry(key)
            .or_insert((0, BTreeMap::new(), Confidence::Faible));
        e.0 += 1;
        *e.1.entry(d.kind.label_fr().to_string()).or_default() += 1;
        e.2 = e.2.max(d.confidence);
    }
    let features: Vec<Value> = cells
        .into_iter()
        .filter(|(_, v)| v.0 >= min_count)
        .map(|((i, j), (n, kinds, conf))| {
            let (x0, y0) = (i as f64 * dlon, j as f64 * dlat);
            let ring = [(x0, y0), (x0 + dlon, y0), (x0 + dlon, y0 + dlat), (x0, y0 + dlat), (x0, y0)];
            json!({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring.iter().map(|(x, y)| json!([(x * 1e4).round() / 1e4, (y * 1e4).round() / 1e4])).collect::<Vec<_>>()]},
                "properties": {"anomalies": n, "types": kinds, "confiance_max": conf.label(), "periode": period_label, "maille_km": cell_km}
            })
        })
        .collect();
    json!({
        "type": "FeatureCollection",
        "amanar_public": {
            "avertissement": "Anomalies de surface agrégées, non vérifiées. Aucune attribution à un acteur. Ne pas utiliser pour désigner des cibles.",
            "maille_km": cell_km,
        },
        "features": features
    })
}

pub fn write_csv(path: &Path, dets: &[Detection]) -> std::io::Result<()> {
    let mut w = csv::Writer::from_path(path)?;
    w.write_record([
        "id",
        "type",
        "libelle",
        "confiance",
        "score",
        "lon",
        "lat",
        "surface_m2",
        "longueur_m",
        "capteurs",
        "optical_z",
        "sar_db",
        "sar_z",
        "dndvi",
        "lst_delta_k",
        "cluster_thermique",
        "acled_evenements",
    ])?;
    let f = |v: Option<f64>| v.map(|x| format!("{x:.3}")).unwrap_or_default();
    for d in dets {
        let e = &d.evidence;
        w.write_record([
            d.id.clone(),
            serde_json::to_value(d.kind)
                .unwrap()
                .as_str()
                .unwrap_or("")
                .to_string(),
            d.kind.label_fr().to_string(),
            d.confidence.label().to_string(),
            format!("{:.3}", d.score),
            format!("{:.6}", d.centroid.lon),
            format!("{:.6}", d.centroid.lat),
            f(d.area_m2),
            f(d.length_m),
            d.sensors.join("+"),
            f(e.optical_z),
            f(e.sar_db),
            f(e.sar_z),
            f(e.dndvi),
            f(e.lst_delta_k),
            e.thermal_cluster.map(|c| c.to_string()).unwrap_or_default(),
            e.acled
                .as_ref()
                .map(|a| a.events_nearby.to_string())
                .unwrap_or_default(),
        ])?;
    }
    w.flush()
}

/// Image RGB 8 bits.
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Rgb {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0; width * height * 3],
        }
    }

    pub fn put(&mut self, x: i64, y: i64, c: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
            let i = (y as usize * self.width + x as usize) * 3;
            self.data[i..i + 3].copy_from_slice(&c);
        }
    }

    pub fn line(&mut self, (x0, y0): (f64, f64), (x1, y1): (f64, f64), c: [u8; 3]) {
        let n = ((x1 - x0).abs().max((y1 - y0).abs()).ceil() as usize).max(1);
        for i in 0..=n {
            let t = i as f64 / n as f64;
            self.put(
                (x0 + t * (x1 - x0)).floor() as i64,
                (y0 + t * (y1 - y0)).floor() as i64,
                c,
            );
        }
    }

    pub fn save_png(&self, path: &Path) -> std::io::Result<()> {
        let f = std::fs::File::create(path)?;
        let mut enc = png::Encoder::new(
            std::io::BufWriter::new(f),
            self.width as u32,
            self.height as u32,
        );
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().map_err(std::io::Error::other)?;
        w.write_image_data(&self.data)
            .map_err(std::io::Error::other)?;
        Ok(())
    }
}

fn stretch(r: &Raster) -> (f32, f32) {
    let lo = r.percentile(2.0).unwrap_or(0.0) as f32;
    let hi = r.percentile(98.0).unwrap_or(1.0) as f32;
    (lo, if hi > lo { hi } else { lo + 1e-6 })
}

/// Composition colorée vraies couleurs, étirement 2–98 %.
pub fn true_color(red: &Raster, green: &Raster, blue: &Raster) -> Rgb {
    let mut img = Rgb::new(red.width(), red.height());
    let s = [stretch(red), stretch(green), stretch(blue)];
    for i in 0..red.data.len() {
        for (c, (band, (lo, hi))) in [red, green, blue].iter().zip(s).enumerate() {
            let v = band.data[i];
            img.data[i * 3 + c] = if v.is_finite() {
                (((v - lo) / (hi - lo)).clamp(0.0, 1.0) * 255.0) as u8
            } else {
                0
            };
        }
    }
    img
}

/// Carte divergente (bleu ← 0 → rouge) bornée à ±`limit`.
pub fn diverging(r: &Raster, limit: f32) -> Rgb {
    let mut img = Rgb::new(r.width(), r.height());
    for (i, &v) in r.data.iter().enumerate() {
        let c = if !v.is_finite() {
            [40, 40, 40]
        } else {
            let t = (v / limit).clamp(-1.0, 1.0);
            if t >= 0.0 {
                [255, (255.0 * (1.0 - t)) as u8, (255.0 * (1.0 - t)) as u8]
            } else {
                [(255.0 * (1.0 + t)) as u8, (255.0 * (1.0 + t)) as u8, 255]
            }
        };
        img.data[i * 3..i * 3 + 3].copy_from_slice(&c);
    }
    img
}

/// Superpose les détections (contours) sur une image alignée sur la grille du raster de référence.
pub fn overlay(img: &mut Rgb, reference: &Raster, dets: &[Detection]) {
    let g = reference.grid;
    let to_px = |p: &LonLat| {
        let (x, y) = g.crs.from_lonlat(*p);
        g.world_to_pixel(x, y)
    };
    for d in dets {
        let c = match d.confidence {
            Confidence::Elevee => [255, 0, 0],
            Confidence::Moyenne => [255, 170, 0],
            Confidence::Faible => [255, 255, 0],
        };
        match &d.geometry {
            Geometry::Polygon(pts) | Geometry::LineString(pts) => {
                for w in pts.windows(2) {
                    img.line(to_px(&w[0]), to_px(&w[1]), c);
                }
            }
            Geometry::Point(p) => {
                let (x, y) = to_px(p);
                for k in -4..=4 {
                    img.put(x as i64 + k, y as i64, c);
                    img.put(x as i64, y as i64 + k, c);
                }
            }
        }
    }
}

pub struct ReportInput<'a> {
    pub aoi: &'a BBox,
    pub before: (chrono::NaiveDate, chrono::NaiveDate),
    pub after: (chrono::NaiveDate, chrono::NaiveDate),
    pub sensors_used: Vec<String>,
    pub scenes: Vec<(String, String, Vec<String>)>,
    pub summary: &'a crate::analysis::Summary,
    pub detections: &'a [Detection],
    pub warnings: &'a [String],
    pub bytes_downloaded: u64,
}

pub fn write_report(path: &Path, r: &ReportInput) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "# Amanar — rapport d'analyse\n")?;
    writeln!(
        f,
        "> **Avertissement.** Ce rapport liste des *anomalies de surface* détectées automatiquement. Aucune n'est attribuée à un acteur : un campement pastoral, un site d'orpaillage ou un camp de déplacés peut produire la même signature qu'une installation armée. Chaque élément exige une vérification humaine et des sources indépendantes avant toute conclusion. Ne publiez pas de coordonnées précises (utilisez `public.geojson`).\n"
    )?;
    writeln!(f, "## Paramètres\n")?;
    writeln!(f, "- Zone : `{}` (≈ {:.0} km²)", r.aoi, r.aoi.area_km2())?;
    writeln!(
        f,
        "- Période de référence : {} → {}",
        r.before.0, r.before.1
    )?;
    writeln!(f, "- Période analysée : {} → {}", r.after.0, r.after.1)?;
    writeln!(
        f,
        "- Capteurs : {}",
        if r.sensors_used.is_empty() {
            "aucun".into()
        } else {
            r.sensors_used.join(", ")
        }
    )?;
    writeln!(
        f,
        "- Données téléchargées : {:.1} Mo\n",
        r.bytes_downloaded as f64 / 1e6
    )?;
    if !r.scenes.is_empty() {
        writeln!(f, "### Scènes utilisées\n")?;
        writeln!(f, "| Capteur | Période | Dates |\n|---|---|---|")?;
        for (s, p, dates) in &r.scenes {
            writeln!(f, "| {s} | {p} | {} |", dates.join(", "))?;
        }
        writeln!(f)?;
    }
    if !r.warnings.is_empty() {
        writeln!(f, "### Avertissements de traitement\n")?;
        for w in r.warnings {
            writeln!(f, "- {w}")?;
        }
        writeln!(f)?;
    }
    let s = r.summary;
    writeln!(f, "## Synthèse\n")?;
    writeln!(
        f,
        "- Anomalies : **{}** (confiance élevée {}, moyenne {}, faible {})",
        s.detections, s.by_confidence[2], s.by_confidence[1], s.by_confidence[0]
    )?;
    writeln!(f, "- Surface changée : {:.3} km²", s.changed_area_km2)?;
    writeln!(f, "- Nouvelles pistes : {:.1} km", s.new_tracks_km)?;
    writeln!(
        f,
        "- Points chauds FIRMS : {} ({} groupes)\n",
        s.hotspots, s.thermal_clusters
    )?;
    writeln!(f, "## Anomalies prioritaires\n")?;
    if r.detections.is_empty() {
        writeln!(f, "_Aucune anomalie au-dessus des seuils._")?;
    } else {
        writeln!(
            f,
            "| ID | Type | Confiance | Score | Capteurs | Surface / longueur | Position |\n|---|---|---|---|---|---|---|"
        )?;
        for d in r.detections.iter().take(25) {
            let size = match (d.area_m2, d.length_m) {
                (Some(a), _) => format!("{:.0} m²", a),
                (_, Some(l)) => format!("{:.0} m", l),
                _ => "—".into(),
            };
            writeln!(
                f,
                "| {} | {} | {} | {:.2} | {} | {} | {:.4}, {:.4} |",
                d.id,
                d.kind.label_fr(),
                d.confidence.label(),
                d.score,
                if d.sensors.is_empty() {
                    "—".into()
                } else {
                    d.sensors.join(" + ")
                },
                size,
                d.centroid.lat,
                d.centroid.lon
            )?;
        }
        writeln!(f, "\n### Explications alternatives à vérifier\n")?;
        let mut kinds: Vec<_> = r.detections.iter().map(|d| d.kind).collect();
        kinds.sort();
        kinds.dedup();
        for k in kinds {
            writeln!(f, "- **{}** : {}", k.label_fr(), k.caveats().join(" ; "))?;
        }
    }
    writeln!(f, "\n## Méthode\n")?;
    writeln!(
        f,
        "- Optique : composites médians Sentinel-2 masqués (SCL), magnitude du vecteur de changement sur 6 bandes, score z robuste (médiane/MAD)."
    )?;
    writeln!(
        f,
        "- SAR : composites médians Sentinel-1 RTC sur une même orbite relative, rapport logarithmique VV en dB."
    )?;
    writeln!(
        f,
        "- Thermique : points chauds VIIRS/MODIS (FIRMS) regroupés par DBSCAN ; ΔLST Landsat."
    )?;
    writeln!(
        f,
        "- Pistes : filtre de lignes orienté bilatéral, suppression des non-maxima, hystérésis, squelette, plus long chemin."
    )?;
    writeln!(
        f,
        "- Fusion : « OU bruité » des preuves ; « élevée » exige au moins deux capteurs concordants. ACLED n'apporte que du contexte."
    )?;
    f.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fusion::{DetectionKind, Evidence};

    fn det(kind: DetectionKind, conf: Confidence, lon: f64, lat: f64) -> Detection {
        Detection {
            id: "AMN-0001".into(),
            kind,
            geometry: Geometry::Polygon(vec![
                LonLat::new(lon, lat),
                LonLat::new(lon + 0.001, lat),
                LonLat::new(lon, lat + 0.001),
                LonLat::new(lon, lat),
            ]),
            centroid: LonLat::new(lon, lat),
            area_m2: Some(1000.0),
            length_m: None,
            score: 0.71234,
            confidence: conf,
            sensors: vec!["optique".into(), "sar".into()],
            evidence: Evidence::default(),
            caveats: vec!["x".into()],
        }
    }

    #[test]
    fn geojson_complet() {
        let d = vec![det(
            DetectionKind::NewStructure,
            Confidence::Elevee,
            2.4,
            15.5,
        )];
        let v = detections_geojson(&d, json!({"v": 1}));
        assert_eq!(v["type"], "FeatureCollection");
        let f = &v["features"][0];
        assert_eq!(f["geometry"]["type"], "Polygon");
        assert_eq!(f["geometry"]["coordinates"][0][0], json!([2.4, 15.5]));
        assert_eq!(f["properties"]["kind"], "new_structure");
        assert_eq!(f["properties"]["score"], 0.712);
        assert_eq!(f["properties"]["confidence_label"], "élevée");
        assert!(f["properties"].get("geometry").is_none());
        let line = geometry_json(
            &Geometry::LineString(vec![LonLat::new(1.0, 2.0), LonLat::new(1.1234567, 2.0)]),
            3,
        );
        assert_eq!(line["coordinates"][1], json!([1.123, 2.0]));
        assert_eq!(
            geometry_json(&Geometry::Point(LonLat::new(1.0, 2.0)), 6)["type"],
            "Point"
        );
    }

    #[test]
    fn version_publique_agregee() {
        let aoi = BBox::new(2.0, 15.0, 3.0, 16.0).unwrap();
        let d = vec![
            det(
                DetectionKind::NewStructure,
                Confidence::Elevee,
                2.401,
                15.501,
            ),
            det(
                DetectionKind::BrightSurface,
                Confidence::Moyenne,
                2.402,
                15.502,
            ),
            det(DetectionKind::BrightSurface, Confidence::Faible, 2.9, 15.9),
        ];
        let v = public_geojson(&d, &aoi, 10.0, 1, "2026-T1");
        let feats = v["features"].as_array().unwrap();
        assert_eq!(
            feats.len(),
            1,
            "faible confiance exclue, deux proches agrégées"
        );
        assert_eq!(feats[0]["properties"]["anomalies"], 2);
        assert_eq!(feats[0]["properties"]["confiance_max"], "élevée");
        // la cellule a bien ~10 km de côté et contient les points
        let ring = feats[0]["geometry"]["coordinates"][0].as_array().unwrap();
        let (x0, x1) = (ring[0][0].as_f64().unwrap(), ring[1][0].as_f64().unwrap());
        assert!((x1 - x0 - 10.0 / (111.32 * 15.5f64.to_radians().cos())).abs() < 1e-3);
        assert!(x0 <= 2.401 && x1 >= 2.402);
        let s = v.to_string();
        assert!(!s.contains("2.401") && !s.contains("acled"));
        // seuil de comptage
        assert!(
            public_geojson(&d, &aoi, 10.0, 3, "x")["features"]
                .as_array()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn csv_et_png() {
        let dir = tempfile::tempdir().unwrap();
        let d = vec![det(DetectionKind::NewTrack, Confidence::Moyenne, 2.4, 15.5)];
        write_csv(&dir.path().join("d.csv"), &d).unwrap();
        let txt = std::fs::read_to_string(dir.path().join("d.csv")).unwrap();
        assert!(
            txt.lines()
                .nth(1)
                .unwrap()
                .starts_with("AMN-0001,new_track,Nouvelle piste,moyenne,0.712,2.400000,15.500000")
        );

        let g =
            crate::raster::Grid::new(crate::geo::Crs::Wgs84, 2.39, 15.51, 0.0005, 0.0005, 40, 40);
        let r = Raster::new(g, (0..1600).map(|i| i as f32).collect());
        let mut img = true_color(&r, &r, &r);
        overlay(&mut img, &r, &d);
        img.save_png(&dir.path().join("a.png")).unwrap();
        let z = diverging(&r.map(|v| v / 400.0 - 2.0), 2.0);
        assert_eq!(&z.data[0..3], &[0, 0, 255]);
        z.save_png(&dir.path().join("z.png")).unwrap();
        let bytes = std::fs::read(dir.path().join("a.png")).unwrap();
        assert_eq!(&bytes[1..4], b"PNG");
        // le contour est dessiné (pixel coloré présent)
        assert!(img.data.chunks(3).any(|c| c == [255, 170, 0]));
    }

    #[test]
    fn rapport() {
        let dir = tempfile::tempdir().unwrap();
        let aoi = BBox::new(2.0, 15.0, 2.2, 15.2).unwrap();
        let d = vec![det(
            DetectionKind::NewStructure,
            Confidence::Elevee,
            2.1,
            15.1,
        )];
        let s = crate::analysis::Summary {
            detections: 1,
            by_confidence: [0, 0, 1],
            ..Default::default()
        };
        let day = chrono::NaiveDate::from_ymd_opt(2026, 1, 1).unwrap();
        let input = ReportInput {
            aoi: &aoi,
            before: (day, day),
            after: (day, day),
            sensors_used: vec!["s2".into()],
            scenes: vec![("s2".into(), "avant".into(), vec!["2026-01-01".into()])],
            summary: &s,
            detections: &d,
            warnings: &["test".into()],
            bytes_downloaded: 2_000_000,
        };
        write_report(&dir.path().join("r.md"), &input).unwrap();
        let t = std::fs::read_to_string(dir.path().join("r.md")).unwrap();
        assert!(t.contains("Aucune n'est attribuée à un acteur"));
        assert!(t.contains("| AMN-0001 | Nouvelle structure (SAR) | élevée |"));
        assert!(t.contains("vérification humaine"));
        assert!(t.contains("2.0 Mo"));
    }
}
