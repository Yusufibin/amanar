//! Tests de la CLI : validation des entrées et sous-commandes hors ligne (tracks, thermal).

mod common;

use amanar::geo::Crs;
use amanar::raster::{Grid, Raster};
use assert_cmd::Command;
use predicates::str::contains;
use serde_json::Value;

fn amanar() -> Command {
    let mut c = Command::cargo_bin("amanar").unwrap();
    c.env_remove("FIRMS_MAP_KEY");
    c
}

#[test]
fn aide_et_version() {
    amanar()
        .arg("--help")
        .assert()
        .success()
        .stdout(contains("scan"))
        .stdout(contains("thermal"))
        .stdout(contains("tracks"));
    amanar()
        .arg("--version")
        .assert()
        .success()
        .stdout(contains(env!("CARGO_PKG_VERSION")));
    // Les options de test (points d'accès) sont masquées de l'aide.
    amanar()
        .args(["scan", "--help"])
        .assert()
        .success()
        .stdout(contains("--before"))
        .stdout(contains("--public-cell-km"))
        .stdout(predicates::str::contains("--s2-stac").not());
}

use predicates::prelude::PredicateBooleanExt;

#[test]
fn entrees_invalides() {
    let base = [
        "scan",
        "--before",
        "2026-01-01:2026-01-31",
        "--after",
        "2026-03-01:2026-03-31",
        "--no-firms",
    ];
    amanar()
        .args(base)
        .args(["--bbox", "2.5,15.4,2.3,15.6"])
        .assert()
        .failure()
        .stderr(contains("bbox invalide"));
    amanar()
        .args(base)
        .args(["--bbox", "2.3,15.4,2.5"])
        .assert()
        .failure()
        .stderr(contains("4 valeurs"));
    amanar()
        .args(base)
        .args(["--bbox", "0,10,5,15"])
        .assert()
        .failure()
        .stderr(contains("trop vaste"));
    amanar()
        .args([
            "scan",
            "--bbox",
            "2.3,15.4,2.5,15.6",
            "--before",
            "2026-01-01:2026-04-01",
            "--after",
            "2026-03-01:2026-03-31",
            "--no-firms",
        ])
        .assert()
        .failure()
        .stderr(contains("doit précéder"));
    amanar()
        .args([
            "scan",
            "--bbox",
            "2.3,15.4,2.5,15.6",
            "--before",
            "2026-02-01:2026-01-01",
            "--after",
            "2026-03-01:2026-03-31",
        ])
        .assert()
        .failure()
        .stderr(contains("période inversée"));
    amanar()
        .args(base)
        .args(["--bbox", "2.3,15.4,2.5,15.6", "--sensors", "s2,modis"])
        .assert()
        .failure()
        .stderr(contains("capteur inconnu"));
    amanar()
        .args(base)
        .args(["--bbox", "2.3,15.4,2.5,15.6", "--public-cell-km", "0.2"])
        .assert()
        .failure()
        .stderr(contains("maille publique"));
    // Longitudes négatives (Ouest du Sahel) acceptées malgré le tiret.
    amanar()
        .env("AMANAR_HTTP_RETRIES", "0")
        .args([
            "search",
            "--bbox",
            "-1.6,14.0,-1.5,14.1",
            "--from",
            "2026-01-01",
            "--to",
            "2026-01-02",
            "--s2-stac",
            "http://127.0.0.1:9/x",
        ])
        .assert()
        .failure()
        .stderr(contains("erreur réseau").or(contains("HTTP")));
    amanar()
        .args([
            "thermal",
            "--bbox",
            "2.3,15.4,2.5,15.6",
            "--from",
            "2026-01-01",
            "--to",
            "2026-01-02",
        ])
        .assert()
        .failure()
        .stderr(contains("clé FIRMS requise"));
}

#[test]
fn sous_commande_tracks() {
    let dir = tempfile::tempdir().unwrap();
    let g = Grid::new(
        Crs::Utm {
            zone: 30,
            north: true,
        },
        300_000.0,
        1_600_000.0,
        10.0,
        10.0,
        150,
        150,
    );
    let mut rng = common::Rng(5);
    let mut before = Raster::filled(g, 0.0);
    for v in before.data.iter_mut() {
        *v = 0.3 + 0.03 * (rng.next() - 0.5);
    }
    let mut after = before.map(|v| v + 0.005);
    // Piste ancienne présente aux deux dates, piste nouvelle uniquement après.
    for x in 5..145 {
        before.set(x, 30, 0.45);
        after.set(x, 30, 0.45);
    }
    for y in 50..145 {
        after.set(100 - (y - 50) / 2, y, 0.45);
    }
    let (pa, pb) = (dir.path().join("a.tif"), dir.path().join("b.tif"));
    amanar::geotiff::write_geotiff_file(&pa, &after).unwrap();
    amanar::geotiff::write_geotiff_file(&pb, &before).unwrap();
    let out = dir.path().join("t.geojson");
    amanar()
        .args(["tracks", "--input"])
        .arg(&pa)
        .arg("--before")
        .arg(&pb)
        .arg("--out")
        .arg(&out)
        .assert()
        .success()
        .stdout(contains("piste(s)"));
    let v: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    let f = v["features"].as_array().unwrap();
    assert_eq!(f.len(), 1, "seule la nouvelle piste : {v}");
    let len = f[0]["properties"]["length_m"].as_f64().unwrap();
    assert!((800.0..1200.0).contains(&len), "{len}");
    // coordonnées en zone 30N (≈ 3°O-1°O)
    let lon = f[0]["geometry"]["coordinates"][0][0].as_f64().unwrap();
    assert!((-6.0..0.0).contains(&lon), "{lon}");
    // Sans image antérieure : les deux pistes.
    amanar()
        .args(["tracks", "--input"])
        .arg(&pa)
        .arg("--out")
        .arg(&out)
        .assert()
        .success();
    let v: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(v["features"].as_array().unwrap().len(), 2);
    // Fichier inexistant
    amanar()
        .args(["tracks", "--input", "/nonexistent.tif"])
        .assert()
        .failure()
        .stderr(contains("nonexistent"));
}

#[test]
fn sous_commande_thermal_csv() {
    let dir = tempfile::tempdir().unwrap();
    let csv = dir.path().join("f.csv");
    let mut s = String::from(
        "latitude,longitude,bright_ti4,acq_date,acq_time,satellite,confidence,frp,daynight\n",
    );
    for d in 1..=6 {
        s.push_str(&format!(
            "15.5{d},2.40{d},330,2026-03-0{d},0130,N,n,2.0,N\n"
        ));
    }
    s.push_str("15.5,2.4,330,2026-04-15,0130,N,n,2.0,N\n"); // hors période
    s.push_str("10.0,-5.0,330,2026-03-02,0130,N,n,2.0,N\n"); // hors zone
    std::fs::write(&csv, s).unwrap();
    let out = dir.path().join("t.geojson");
    amanar()
        .args([
            "thermal",
            "--bbox",
            "2.3,15.4,2.5,15.6",
            "--from",
            "2026-03-01",
            "--to",
            "2026-03-31",
            "--eps-m",
            "2000",
            "--firms-csv",
        ])
        .arg(&csv)
        .arg("--out")
        .arg(&out)
        .assert()
        .success()
        .stdout(contains("6 point(s) chaud(s), 1 groupe(s)"));
    let v: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(v["features"][0]["properties"]["distinct_days"], 6);
}
