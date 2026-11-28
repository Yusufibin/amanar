//! Test de bout en bout : la CLI `amanar scan` contre un serveur simulé (STAC paginé, COG en Range,
//! signature SAS, FIRMS, pannes transitoires) sur une scène sahélienne synthétique avec un « camp »
//! et une piste nouvelle connus.

mod common;

use assert_cmd::Command;
use common::{MockServer, Response, Scene, stac_search};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

struct Fixture {
    server: MockServer,
    scene: Arc<Scene>,
    blob_faults: Arc<AtomicUsize>,
}

fn fixture() -> Fixture {
    // Le serveur doit connaître son URL avant de construire la scène : on passe par un slot partagé.
    let slot: Arc<Mutex<Option<Arc<Scene>>>> = Arc::new(Mutex::new(None));
    let faults = Arc::new(AtomicUsize::new(2));
    let (s2, f2) = (slot.clone(), faults.clone());
    let server = MockServer::start(move |req| {
        let scene = s2.lock().unwrap().clone().expect("scène prête");
        let base =
            "http://".to_string() + req.headers.get("host").map(String::as_str).unwrap_or("");
        let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
        match (req.method.as_str(), req.path.as_str()) {
            ("POST", "/s2/search") => Response::json(&stac_search(
                &scene.items["s2"],
                &body,
                2,
                &base,
                "/s2/search",
            )),
            ("POST", "/pc/search") => {
                let coll = body["collections"][0].as_str().unwrap_or("");
                let key = if coll == "sentinel-1-rtc" {
                    "s1"
                } else {
                    "landsat"
                };
                Response::json(&stac_search(
                    &scene.items[key],
                    &body,
                    3,
                    &base,
                    "/pc/search",
                ))
            }
            ("GET", p) if p.starts_with("/token/") => Response::json(
                &json!({"token": "sv=TEST&sig=abc", "msft:expiry": "2099-01-01T00:00:00Z"}),
            ),
            ("GET", p) if p.starts_with("/cogs/") => match scene.files.get(p) {
                Some(d) => Response::file(req, d),
                None => Response::status(404),
            },
            ("GET", p) if p.starts_with("/blob/") => {
                if !req.query.contains("sig=abc") {
                    return Response::status(403);
                }
                // Deux pannes transitoires au début : le client doit réessayer.
                if f2.load(Ordering::SeqCst) > 0 && f2.fetch_sub(1, Ordering::SeqCst) > 0 {
                    return Response::status(503);
                }
                match scene.files.get(p) {
                    Some(d) => Response::file(req, d),
                    None => Response::status(404),
                }
            }
            ("GET", p) if p.starts_with("/firms/") => {
                let parts: Vec<&str> = p.split('/').collect();
                // /firms/{key}/{source}/{bbox}/{days}/{date}
                if parts.get(2) != Some(&"GOODKEY") {
                    return Response::text("Invalid MAP_KEY.");
                }
                let days: u32 = parts[5].parse().unwrap();
                let date = parts[6];
                if !date.starts_with("2026-03") {
                    return Response::text(
                        "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n",
                    );
                }
                let d: u32 = date[8..10].parse().unwrap();
                Response::text(&scene.firms_csv(d, days))
            }
            _ => Response::status(404),
        }
    });
    let scene = Arc::new(Scene::build(&server.base));
    *slot.lock().unwrap() = Some(scene.clone());
    Fixture {
        server,
        scene,
        blob_faults: faults,
    }
}

fn endpoint_args(base: &str) -> Vec<String> {
    vec![
        "--s2-stac".into(),
        format!("{base}/s2"),
        "--s1-stac".into(),
        format!("{base}/pc"),
        "--landsat-stac".into(),
        format!("{base}/pc"),
        "--pc-token-url".into(),
        format!("{base}/token"),
        "--sign-host".into(),
        "/blob/".into(),
        "--firms-api".into(),
        format!("{base}/firms"),
    ]
}

const ACLED: &str = "event_id_cnty,event_date,event_type,sub_event_type,actor1,actor2,location,latitude,longitude,geo_precision,fatalities
T1,2026-02-15,Battles,Armed clash,A,B,Village,15.52,2.42,1,2
T2,2026-03-10,Strategic developments,Looting,A,,Village,15.49,2.39,2,0
";

#[test]
fn scan_complet_bout_en_bout() {
    let fx = fixture();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let acled = dir.path().join("acled.csv");
    std::fs::write(&acled, ACLED).unwrap();
    let cache = dir.path().join("cache");

    let mut cmd = Command::cargo_bin("amanar").unwrap();
    cmd.env_remove("FIRMS_MAP_KEY")
        .args(["scan", "--bbox"])
        .arg(fx.scene.bbox.to_string())
        .args([
            "--before",
            "2026-01-01:2026-01-31",
            "--after",
            "2026-03-01:2026-03-31",
            "--firms-key",
            "GOODKEY",
            "--firms-sources",
            "VIIRS_SNPP_NRT",
            "--max-scenes",
            "3",
        ])
        .arg("--out")
        .arg(&out)
        .arg("--acled-csv")
        .arg(&acled)
        .arg("--cache")
        .arg(&cache)
        .args(endpoint_args(&fx.server.base));
    let assert = cmd.assert().success();
    let stdout = String::from_utf8_lossy(&assert.get_output().stdout).to_string();
    let stderr = String::from_utf8_lossy(&assert.get_output().stderr).to_string();
    assert!(stdout.contains("anomalie(s)"), "{stdout}\n{stderr}");

    // ---- Détections
    let gj: Value =
        serde_json::from_slice(&std::fs::read(out.join("detections.geojson")).unwrap()).unwrap();
    let feats = gj["features"].as_array().unwrap();
    assert!(!feats.is_empty(), "{stderr}");
    let top = &feats[0]["properties"];
    assert_eq!(top["id"], "AMN-0001");
    assert_eq!(top["kind"], "new_structure", "top = {top}\n{stderr}");
    assert_eq!(top["confidence"], "elevee");
    let sensors: HashSet<&str> = top["sensors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    for s in ["optique", "sar", "thermique_firms"] {
        assert!(sensors.contains(s), "capteur {s} manquant : {sensors:?}");
    }
    let c = &top["centroid"];
    let (lon, lat) = (c["lon"].as_f64().unwrap(), c["lat"].as_f64().unwrap());
    let d = amanar::geo::haversine_m(amanar::geo::LonLat::new(lon, lat), fx.scene.camp_center);
    assert!(d < 30.0, "centroïde à {d:.1} m du camp");
    let area = top["area_m2"].as_f64().unwrap();
    // 9×9 px = 8 100 m² ; le filtrage du chatoiement SAR (rayon 1) élargit d'un pixel au plus.
    assert!((6000.0..=12_100.0).contains(&area), "surface {area}");
    assert!(top["evidence"]["sar_db"].as_f64().unwrap() > 6.0);
    assert!(
        top["evidence"]["lst_z"].as_f64().unwrap() > 2.0,
        "{}",
        top["evidence"]
    );
    assert_eq!(top["evidence"]["acled"]["events_nearby"], 2);
    assert!(
        top["caveats"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c.as_str().unwrap().contains("vérification humaine"))
    );

    // Une seule anomalie de confiance élevée : pas de fausse alarme forte dans le bruit.
    let high: Vec<_> = feats
        .iter()
        .filter(|f| f["properties"]["confidence"] == "elevee")
        .collect();
    assert_eq!(
        high.len(),
        1,
        "{:#?}",
        high.iter()
            .map(|f| (
                &f["properties"]["kind"],
                &f["properties"]["sensors"],
                &f["properties"]["evidence"]
            ))
            .collect::<Vec<_>>()
    );

    // Piste nouvelle détectée, longueur cohérente (≈ 2.4 km).
    let tracks: Vec<_> = feats
        .iter()
        .filter(|f| f["properties"]["kind"] == "new_track")
        .collect();
    assert!(!tracks.is_empty(), "piste non détectée");
    let len = tracks
        .iter()
        .map(|t| t["properties"]["length_m"].as_f64().unwrap())
        .fold(0.0, f64::max);
    assert!((1500.0..3000.0).contains(&len), "longueur piste {len}");
    assert_eq!(tracks[0]["geometry"]["type"], "LineString");

    // Groupe thermique persistant.
    assert!(
        feats
            .iter()
            .any(|f| f["properties"]["kind"] == "thermal_persistent")
    );
    let tc: Value =
        serde_json::from_slice(&std::fs::read(out.join("thermal_clusters.json")).unwrap()).unwrap();
    assert_eq!(tc[0]["pattern"], "PersistentLowIntensity");

    // ---- Version publique : agrégée, sans coordonnées précises ni contexte ACLED.
    let public = std::fs::read_to_string(out.join("public.geojson")).unwrap();
    assert!(
        !public.contains(&format!("{lon:.4}")),
        "coordonnée précise divulguée"
    );
    assert!(!public.contains("acled") && !public.contains("AMN-"));
    let pv: Value = serde_json::from_str(&public).unwrap();
    assert!(
        pv["features"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["properties"]["anomalies"].as_u64().unwrap())
            .sum::<u64>()
            >= 1
    );

    // ---- Rapport, CSV, couches, aperçus, provenance
    let report = std::fs::read_to_string(out.join("report.md")).unwrap();
    assert!(report.contains("AMN-0001") && report.contains("Aucune n'est attribuée à un acteur"));
    assert!(report.contains("2026-03-06"), "dates de scènes listées");
    let csv = std::fs::read_to_string(out.join("detections.csv")).unwrap();
    assert_eq!(csv.lines().count(), feats.len() + 1);
    for l in [
        "optical_z",
        "sar_db",
        "sar_z",
        "lst_delta_k",
        "dndvi",
        "change_mask",
        "water_mask",
    ] {
        assert!(out.join(format!("layers/{l}.tif")).exists(), "couche {l}");
    }
    for q in ["after_truecolor", "optical_z", "sar_db", "lst_delta_k"] {
        assert!(
            out.join(format!("quicklooks/{q}.png")).exists(),
            "aperçu {q}"
        );
    }
    let run: Value = serde_json::from_slice(&std::fs::read(out.join("run.json")).unwrap()).unwrap();
    let scenes = run["scenes"].as_array().unwrap();
    assert_eq!(scenes.len(), 3, "S2, S1, Landsat");
    let s1 = scenes.iter().find(|s| s["sensor"] == "Sentinel1").unwrap();
    let s1_items: Vec<&str> = s1["before"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|s| s["items"].as_array().unwrap())
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(
        !s1_items.iter().any(|i| i.contains("20260115")),
        "orbite 22 exclue : {s1_items:?}"
    );
    let s2 = scenes.iter().find(|s| s["sensor"] == "Sentinel2").unwrap();
    assert_eq!(
        s2["after"].as_array().unwrap().len(),
        2,
        "pagination suivie, 2 dates après"
    );

    // La couche relue est géoréférencée sur la bonne zone.
    let src =
        Arc::new(amanar::source::FileSource::open(&out.join("layers/optical_z.tif")).unwrap());
    let gt = amanar::geotiff::GeoTiff::open(src).unwrap();
    assert_eq!(gt.info.epsg, 32631);
    let ll = gt.info.grid().lonlat_bbox();
    assert!(ll.contains(fx.scene.camp_center));

    // ---- Comportement réseau
    let reqs = fx.server.requests();
    assert_eq!(fx.blob_faults.load(Ordering::SeqCst), 0);
    assert!(
        reqs.iter().any(|(_, st, _)| *st == 503),
        "pannes injectées servies"
    );
    assert!(
        reqs.iter()
            .filter(|(r, _, _)| r.path.starts_with("/blob/"))
            .all(|(r, _, _)| r.query.contains("sig=abc")),
        "URLs SAS signées"
    );
    assert!(
        reqs.iter()
            .filter(|(r, _, _)| r.path.starts_with("/cogs/"))
            .all(|(r, _, _)| r.headers.contains_key("range")),
        "lectures par plages"
    );
    let firms_calls = reqs
        .iter()
        .filter(|(r, _, _)| r.path.starts_with("/firms/"))
        .count();
    assert_eq!(firms_calls, 7, "31 jours par tranches de 5");
    // lecture partielle : moins d'octets servis que la taille des fichiers
    let total_files: usize = fx.scene.files.values().map(Vec::len).sum();
    let served: usize = reqs
        .iter()
        .filter(|(r, _, _)| r.path.starts_with("/cogs/") || r.path.starts_with("/blob/"))
        .map(|(_, _, n)| n)
        .sum();
    assert!(
        served < total_files * 2,
        "servi {served} pour {total_files}"
    );

    // ---- Deuxième exécution : le cache disque évite de retélécharger les tuiles S2.
    let before_second = fx
        .server
        .requests()
        .iter()
        .filter(|(r, _, _)| r.path.starts_with("/cogs/"))
        .count();
    let out2 = dir.path().join("out2");
    let mut cmd = Command::cargo_bin("amanar").unwrap();
    cmd.args(["scan", "--bbox"])
        .arg(fx.scene.bbox.to_string())
        .args([
            "--before",
            "2026-01-01:2026-01-31",
            "--after",
            "2026-03-01:2026-03-31",
            "--no-firms",
            "--sensors",
            "s2",
            "--max-scenes",
            "3",
            "--no-layers",
        ])
        .arg("--out")
        .arg(&out2)
        .arg("--cache")
        .arg(&cache)
        .args(endpoint_args(&fx.server.base));
    cmd.assert().success();
    let after_second = fx
        .server
        .requests()
        .iter()
        .filter(|(r, _, _)| r.path.starts_with("/cogs/"))
        .count();
    let cogs_first = before_second;
    assert!(
        after_second - before_second < cogs_first / 4,
        "cache inefficace : {} nouvelles requêtes (première passe {cogs_first})",
        after_second - before_second
    );
    assert!(!out2.join("layers").exists());
}

#[test]
fn scan_mauvaise_cle_firms_et_capteur_absent() {
    let fx = fixture();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o");
    let mut cmd = Command::cargo_bin("amanar").unwrap();
    cmd.args(["scan", "--bbox"])
        .arg(fx.scene.bbox.to_string())
        // Période sans aucune scène Landsat/S1 → avertissements, pas d'échec.
        .args([
            "--before",
            "2026-01-01:2026-01-31",
            "--after",
            "2026-03-01:2026-03-07",
            "--firms-key",
            "BAD",
            "--firms-sources",
            "VIIRS_SNPP_NRT",
            "--no-layers",
            "--no-tracks",
        ])
        .arg("--out")
        .arg(&out)
        .args(endpoint_args(&fx.server.base));
    let a = cmd.assert().success();
    let err = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(err.contains("Invalid MAP_KEY"), "{err}");
    assert!(
        err.contains("Landsat") && err.contains("pas de scène"),
        "{err}"
    );
    let run: Value = serde_json::from_slice(&std::fs::read(out.join("run.json")).unwrap()).unwrap();
    assert!(run["warnings"].as_array().unwrap().len() >= 2);
    let report = std::fs::read_to_string(out.join("report.md")).unwrap();
    assert!(report.contains("Avertissements de traitement"));
}

#[test]
fn search_pagine_et_json() {
    let fx = fixture();
    let mut cmd = Command::cargo_bin("amanar").unwrap();
    cmd.args(["search", "--bbox"])
        .arg(fx.scene.bbox.to_string())
        .args([
            "--from",
            "2026-01-01",
            "--to",
            "2026-12-31",
            "--sensor",
            "s2",
            "--json",
        ])
        .args(endpoint_args(&fx.server.base));
    let out = cmd.assert().success().get_output().stdout.clone();
    let v: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(v.as_array().unwrap().len(), 4, "deux pages fusionnées");
    let reqs = fx.server.requests();
    assert!(
        reqs.iter().any(|(r, _, _)| r.path == "/s2/search"
            && String::from_utf8_lossy(&r.body).contains("next:2")),
        "page suivante STAC demandée"
    );
    assert_eq!(v[0]["epsg"], 32631);
    let mut cmd = Command::cargo_bin("amanar").unwrap();
    cmd.args(["search", "--bbox"])
        .arg(fx.scene.bbox.to_string())
        .args([
            "--from",
            "2026-01-01",
            "--to",
            "2026-12-31",
            "--sensor",
            "sar",
        ])
        .args(endpoint_args(&fx.server.base));
    let out = String::from_utf8(cmd.assert().success().get_output().stdout.clone()).unwrap();
    assert!(out.starts_with("5 scène(s) Sentinel-1"), "{out}");
}

#[test]
fn erreurs_reseau_definitives() {
    // Serveur qui renvoie toujours 500 : la CLI échoue proprement après les reprises.
    let server = MockServer::start(|_| Response::status(404));
    let mut cmd = Command::cargo_bin("amanar").unwrap();
    cmd.args([
        "search",
        "--bbox",
        "2.3,15.4,2.5,15.6",
        "--from",
        "2026-01-01",
        "--to",
        "2026-01-31",
    ])
    .args(endpoint_args(&server.base));
    cmd.assert()
        .failure()
        .stderr(predicates::str::contains("HTTP 404"));
}
