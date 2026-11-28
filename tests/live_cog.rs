//! Tests réseau réels — activés avec AMANAR_LIVE=1.
use amanar::geotiff::GeoTiff;
use amanar::http::HttpClient;
use amanar::source::{ByteSource, HttpSource};
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn live() -> bool {
    std::env::var("AMANAR_LIVE").is_ok()
}

#[test]
fn lecture_partielle_cog_sentinel2_reel() {
    if !live() {
        eprintln!("ignoré (AMANAR_LIVE non défini)");
        return;
    }
    let url = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/31/P/DT/2026/3/S2B_31PDT_20260313_0_L2A/B04.tif";
    let client = Arc::new(HttpClient::default());
    let src = Arc::new(HttpSource::open(client, url, None).expect("ouverture COG"));
    let gt = GeoTiff::open(src.clone()).expect("en-tête GeoTIFF");
    let g = gt.info.grid();
    assert_eq!(gt.info.epsg, 32631);
    assert_eq!((g.width, g.height), (10980, 10980));
    assert_eq!((g.x0, g.y0, g.res_x), (399960.0, 1800000.0, 10.0));
    assert!(gt.info.levels.len() > 1, "les COG ont des aperçus");
    let r = gt
        .read_window(0, 0, 5000, 5000, 256, 256)
        .expect("lecture fenêtre");
    let s = r.stats().unwrap();
    eprintln!(
        "stats {s:?} ; octets {} en {} requêtes / taille {}",
        src.bytes_fetched.load(Ordering::Relaxed),
        src.requests.load(Ordering::Relaxed),
        src.len()
    );
    assert!(
        s.mean > 1000.0 && s.mean < 6000.0,
        "réflectance Sahel plausible"
    );
    assert!(
        src.bytes_fetched.load(Ordering::Relaxed) < src.len() / 10,
        "lecture partielle"
    );
}

#[test]
fn s1_rtc_et_landsat_signes_lisibles() {
    if !live() {
        return;
    }
    use amanar::stac::{SearchParams, StacClient};
    let http = Arc::new(HttpClient::default());
    let pc = StacClient::planetary_computer(http.clone());
    for (coll, key) in [("sentinel-1-rtc", "vv"), ("landsat-c2-l2", "lwir11")] {
        let p = SearchParams {
            collections: vec![coll.into()],
            bbox: "2.3,15.4,2.5,15.6".parse().unwrap(),
            start: chrono::NaiveDate::from_ymd_opt(2026, 3, 1).unwrap(),
            end: chrono::NaiveDate::from_ymd_opt(2026, 3, 30).unwrap(),
            page_size: 5,
            max_items: 5,
            query: None,
        };
        let items = pc.search(&p).unwrap();
        assert!(!items.is_empty());
        let it = &items[0];
        let href = pc.sign(it, &it.assets[key].href).unwrap();
        let src = Arc::new(HttpSource::open(http.clone(), &href, None).unwrap());
        let gt = GeoTiff::open(src.clone()).unwrap();
        let g = gt.info.grid();
        eprintln!(
            "{coll}: epsg {} nodata {:?} {}x{} res {} levels {} samples {}",
            gt.info.epsg,
            gt.info.nodata,
            g.width,
            g.height,
            g.res_x,
            gt.info.levels.len(),
            gt.info.samples
        );
        let r = gt
            .read_window(0, 0, g.width / 2, g.height / 2, 128, 128)
            .unwrap();
        eprintln!("  stats {:?}", r.stats());
    }
}

#[test]
fn landsat_qa_remplissage_masque() {
    if !live() {
        return;
    }
    use amanar::pipeline::{Endpoints, analysis_grid};
    use amanar::sensors::{Loader, Sensor};
    let http = Arc::new(HttpClient::default());
    let cat = Endpoints::default().catalog(http.clone(), Sensor::Landsat);
    let bbox = "2.10,13.45,2.16,13.51".parse().unwrap();
    let items = cat
        .search(
            &bbox,
            chrono::NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2026, 2, 28).unwrap(),
            10.0,
            20,
        )
        .unwrap();
    let grid = analysis_grid(&bbox, 10.0);
    let loader = Loader::new(http, None);
    for it in items.iter().take(3) {
        let qa = loader.load_band(&cat, it, "qa", &grid).unwrap();
        let mut hist = std::collections::BTreeMap::new();
        for v in &qa.data {
            *hist
                .entry(if v.is_nan() { -1 } else { *v as i64 })
                .or_insert(0usize) += 1;
        }
        eprintln!("{} {:?}", it.id, hist.iter().take(8).collect::<Vec<_>>());
        assert!(
            !hist.contains_key(&1),
            "le remplissage QA (1) doit être masqué en NaN"
        );
    }
}

/// Scan réel complet (Sentinel-2 + Sentinel-1 + Landsat) sur 6 km × 6 km en périphérie de Niamey.
#[test]
fn scan_reel_niamey() {
    if !live() {
        return;
    }
    use amanar::pipeline::{ScanConfig, run_scan};
    let dir = tempfile::tempdir().unwrap();
    let d = |s: &str| chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap();
    let mut cfg = ScanConfig::new(
        "2.10,13.45,2.16,13.51".parse().unwrap(),
        (d("2025-01-01"), d("2025-02-28")),
        (d("2026-01-01"), d("2026-02-28")),
        dir.path().to_path_buf(),
    );
    cfg.use_firms = false;
    cfg.max_cloud = 10.0;
    cfg.composite.max_scenes = 2;
    let out = run_scan(&cfg, Arc::new(HttpClient::default())).expect("scan réel");
    eprintln!("{:?}\n{:?}", out.summary, out.warnings);
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    assert!(out.summary.detections > 0);
    // En zone périurbaine, de vraies constructions doivent ressortir avec corroboration optique + SAR.
    assert!(out.summary.by_confidence[2] >= 1);
    // Sans exploser : le bruit reste minoritaire.
    assert!(out.summary.changed_area_km2 < 0.2 * 43.0);
    let run: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("run.json")).unwrap()).unwrap();
    assert_eq!(run["scenes"].as_array().unwrap().len(), 3);
}
