//! Outils de test : serveur HTTP simulé (Range, POST, pannes injectées) et scène sahélienne synthétique.
#![allow(dead_code)]

use amanar::geo::{Crs, LonLat};
use amanar::raster::{Grid, Raster};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tiff::encoder::{TiffEncoder, colortype};
use tiff::tags::Tag;

#[derive(Debug, Clone)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub query: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn json(v: &Value) -> Self {
        Self {
            status: 200,
            headers: vec![("Content-Type".into(), "application/json".into())],
            body: serde_json::to_vec(v).unwrap(),
        }
    }
    pub fn text(s: &str) -> Self {
        Self {
            status: 200,
            headers: vec![("Content-Type".into(), "text/plain".into())],
            body: s.as_bytes().to_vec(),
        }
    }
    pub fn status(code: u16) -> Self {
        Self {
            status: code,
            headers: vec![],
            body: format!("erreur {code}").into_bytes(),
        }
    }
    /// Sert un fichier en respectant l'en-tête Range (206 Partial Content).
    pub fn file(req: &Request, data: &[u8]) -> Self {
        if let Some(r) = req.headers.get("range") {
            let spec = r.trim_start_matches("bytes=");
            let (a, b) = spec.split_once('-').unwrap();
            let start: usize = a.parse().unwrap();
            let end: usize = if b.is_empty() {
                data.len() - 1
            } else {
                b.parse::<usize>().unwrap().min(data.len() - 1)
            };
            if start >= data.len() {
                return Response::status(416);
            }
            return Self {
                status: 206,
                headers: vec![(
                    "Content-Range".into(),
                    format!("bytes {start}-{end}/{}", data.len()),
                )],
                body: data[start..=end].to_vec(),
            };
        }
        Self {
            status: 200,
            headers: vec![],
            body: data.to_vec(),
        }
    }
}

type Handler = dyn Fn(&Request) -> Response + Send + Sync;

pub struct MockServer {
    pub base: String,
    pub log: Arc<Mutex<Vec<(Request, u16, usize)>>>,
    stop: Arc<AtomicBool>,
}

fn read_request(stream: &mut TcpStream) -> Option<Request> {
    let mut r = BufReader::new(stream.try_clone().ok()?);
    let mut line = String::new();
    if r.read_line(&mut line).ok()? == 0 {
        return None;
    }
    let mut parts = line.split_whitespace();
    let method = parts.next()?.to_string();
    let target = parts.next()?.to_string();
    let mut headers = HashMap::new();
    loop {
        let mut h = String::new();
        r.read_line(&mut h).ok()?;
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).ok()?;
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target, String::new()),
    };
    Some(Request {
        method,
        path,
        query,
        headers,
        body,
    })
}

impl MockServer {
    pub fn start(handler: impl Fn(&Request) -> Response + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let log = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let handler: Arc<Handler> = Arc::new(handler);
        let (l2, s2) = (log.clone(), stop.clone());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if s2.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut stream) = stream else { continue };
                let h = handler.clone();
                let lg = l2.clone();
                std::thread::spawn(move || {
                    // Une requête par connexion (Connection: close) — simple et robuste.
                    if let Some(req) = read_request(&mut stream) {
                        let resp = h(&req);
                        let mut head = format!(
                            "HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n",
                            resp.status,
                            resp.body.len()
                        );
                        for (k, v) in &resp.headers {
                            head.push_str(&format!("{k}: {v}\r\n"));
                        }
                        head.push_str("\r\n");
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&resp.body);
                        let _ = stream.flush();
                        lg.lock().unwrap().push((req, resp.status, resp.body.len()));
                    }
                });
            }
        });
        Self { base, log, stop }
    }

    pub fn requests(&self) -> Vec<(Request, u16, usize)> {
        self.log.lock().unwrap().clone()
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.base.trim_start_matches("http://"));
    }
}

/// GeoTIFF u16 (comme les COG Sentinel-2/Landsat), découpé en bandes de `rows` lignes.
pub fn geotiff_u16(grid: &Grid, data: &[u16], nodata: Option<u16>, rows: u32) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    {
        let mut enc = TiffEncoder::new(&mut buf).unwrap();
        let mut img = enc
            .new_image::<colortype::Gray16>(grid.width as u32, grid.height as u32)
            .unwrap();
        let keys: Vec<u16> = vec![
            1,
            1,
            0,
            3,
            1024,
            0,
            1,
            1,
            1025,
            0,
            1,
            1,
            3072,
            0,
            1,
            grid.crs.epsg() as u16,
        ];
        img.encoder()
            .write_tag(Tag::Unknown(34735), &keys[..])
            .unwrap();
        img.encoder()
            .write_tag(Tag::Unknown(33550), &[grid.res_x, grid.res_y, 0.0][..])
            .unwrap();
        img.encoder()
            .write_tag(
                Tag::Unknown(33922),
                &[0.0, 0.0, 0.0, grid.x0, grid.y0, 0.0][..],
            )
            .unwrap();
        if let Some(nd) = nodata {
            img.encoder()
                .write_tag(Tag::Unknown(42113), nd.to_string().as_str())
                .unwrap();
        }
        img.rows_per_strip(rows).unwrap();
        img.write_data(data).unwrap();
    }
    buf.into_inner()
}

pub fn geotiff_f32(r: &Raster) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    amanar::geotiff::write_geotiff(&mut buf, r).unwrap();
    buf.into_inner()
}

/// Générateur pseudo-aléatoire déterministe.
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % 100_000) as f32 / 100_000.0
    }
}

/// Scène sahélienne synthétique : zone de 3 × 3 km autour de (2.40 E, 15.50 N).
pub struct Scene {
    pub grid: Grid,
    pub bbox: amanar::geo::BBox,
    /// Fenêtre pixel du « camp » (x0, y0, taille) sur la grille 10 m.
    pub camp: (usize, usize, usize),
    pub camp_center: LonLat,
    /// Piste nouvelle : extrémités en pixels.
    pub track: ((f64, f64), (f64, f64)),
    pub files: HashMap<String, Vec<u8>>,
    pub items: HashMap<&'static str, Vec<Value>>,
}

pub const S2_BASE: [(&str, f32); 6] = [
    ("blue", 0.10),
    ("green", 0.16),
    ("red", 0.26),
    ("nir", 0.31),
    ("swir16", 0.42),
    ("swir22", 0.36),
];

fn s2_dn(refl: f32) -> u16 {
    // DN = (réflectance + 0.1) / 0.0001 (convention Earth Search, offset -0.1)
    (((refl + 0.1) / 0.0001).round()).clamp(1.0, 65535.0) as u16
}

impl Scene {
    pub fn build(base_url: &str) -> Scene {
        let crs = Crs::Utm {
            zone: 31,
            north: true,
        };
        let center = LonLat::new(2.40, 15.50);
        let (cx, cy) = crs.from_lonlat(center);
        // Grille source plus grande que la zone d'analyse (comme une tuile MGRS).
        let x0 = ((cx - 2500.0) / 10.0).floor() * 10.0;
        let y0 = ((cy + 2500.0) / 10.0).ceil() * 10.0;
        let grid = Grid::new(crs, x0, y0, 10.0, 10.0, 500, 500);
        let bbox = amanar::geo::BBox::new(2.386, 15.486, 2.414, 15.514).unwrap();
        // Camp au centre de la zone
        let (pc, pr) = grid.world_to_pixel(cx, cy);
        let camp = (pc as usize - 4, pr as usize - 4, 9);
        let camp_center = grid.center_lonlat(camp.0 + 4, camp.1 + 4);
        let track = ((pc - 120.0, pr + 100.0), (pc + 110.0, pr + 40.0));

        let mut files = HashMap::new();
        let mut items: HashMap<&'static str, Vec<Value>> = HashMap::new();
        let mut rng = Rng(0xA11A);
        let lonlat_bbox = grid.lonlat_bbox();
        let item_bbox = json!([
            lonlat_bbox.min_lon,
            lonlat_bbox.min_lat,
            lonlat_bbox.max_lon,
            lonlat_bbox.max_lat
        ]);

        // ---------------- Sentinel-2
        let s2_dates = [
            ("2026-01-05", false, 3.0),
            ("2026-01-20", false, 12.0),
            ("2026-03-06", true, 1.0),
            ("2026-03-21", true, 25.0),
        ];
        for (di, (date, after, cloud)) in s2_dates.iter().enumerate() {
            let id = format!("S2X_31PDT_{}_L2A", date.replace('-', ""));
            let mut assets = serde_json::Map::new();
            for (band, base) in S2_BASE {
                let mut data = vec![0u16; grid.len()];
                for row in 0..grid.height {
                    for col in 0..grid.width {
                        // Texture de fond stable + bruit d'acquisition
                        let texture =
                            0.02 * (((col as f32) * 0.07).sin() * ((row as f32) * 0.05).cos());
                        let mut v = base + texture + 0.006 * (rng.next() - 0.5);
                        if *after {
                            let (x, y, s) = camp;
                            if (x..x + s).contains(&col) && (y..y + s).contains(&row) {
                                v += 0.15; // bâches / tôles claires
                            }
                        }
                        data[row * grid.width + col] = s2_dn(v);
                    }
                }
                if *after {
                    draw_line_u16(&mut data, grid.width, track.0, track.1, s2_dn(base + 0.12));
                }
                // bord de tuile sans donnée (nodata = 0)
                for row in 0..grid.height {
                    data[row * grid.width] = 0;
                }
                let path = format!("/cogs/{id}/{band}.tif");
                files.insert(path.clone(), geotiff_u16(&grid, &data, Some(0), 37));
                assets.insert(band.into(), json!({"href": format!("{base_url}{path}"), "raster:bands": [{"scale": 0.0001, "offset": -0.1, "nodata": 0}]}));
            }
            // SCL : 4 = végétation/sol, 9 = nuage sur un quart de la 2e date d'après
            let mut scl = vec![5u16; grid.len()];
            if di == 3 {
                for row in 0..250 {
                    for col in 0..250 {
                        scl[row * grid.width + col] = 9;
                    }
                }
            }
            // SCL à 20 m comme dans la réalité
            let g20 = Grid::new(crs, grid.x0, grid.y0, 20.0, 20.0, 250, 250);
            let scl20: Vec<u16> = (0..250 * 250)
                .map(|i| scl[(i / 250) * 2 * grid.width + (i % 250) * 2])
                .collect();
            let path = format!("/cogs/{id}/SCL.tif");
            files.insert(path.clone(), geotiff_u16(&g20, &scl20, Some(0), 64));
            assets.insert("scl".into(), json!({"href": format!("{base_url}{path}")}));
            items.entry("s2").or_default().push(json!({
                "type": "Feature", "stac_version": "1.0.0", "id": id, "collection": "sentinel-2-l2a",
                "bbox": item_bbox, "geometry": null,
                "properties": {"datetime": format!("{date}T10:26:36Z"), "eo:cloud_cover": cloud, "proj:epsg": 32631},
                "assets": assets,
            }));
        }

        // ---------------- Sentinel-1 RTC (float32 linéaire), orbite 103 asc + une orbite parasite
        let s1_dates = [
            ("2026-01-08", false, 103),
            ("2026-01-20", false, 103),
            ("2026-01-15", false, 22),
            ("2026-03-09", true, 103),
            ("2026-03-21", true, 103),
        ];
        for (date, after, orbit) in s1_dates {
            let id = format!("S1X_IW_GRDH_{}_rtc", date.replace('-', ""));
            let mut assets = serde_json::Map::new();
            for (band, base) in [("vv", 0.03f32), ("vh", 0.008f32)] {
                let mut r = Raster::filled(grid, 0.0);
                for i in 0..grid.len() {
                    // chatoiement multiplicatif (≈ gamma, 4.4 vues)
                    let speckle = 0.6 + 0.8 * rng.next();
                    r.data[i] = base * speckle * if orbit == 22 { 3.0 } else { 1.0 };
                }
                if after {
                    let (x, y, s) = camp;
                    for row in y..y + s {
                        for col in x..x + s {
                            r.set(col, row, base * 12.0); // coins réflecteurs : +10.8 dB
                        }
                    }
                }
                let path = format!("/blob/{id}/{band}.tif");
                files.insert(path.clone(), geotiff_f32(&r));
                assets.insert(band.into(), json!({"href": format!("{base_url}{path}")}));
            }
            items.entry("s1").or_default().push(json!({
                "type": "Feature", "id": id, "collection": "sentinel-1-rtc", "bbox": item_bbox, "geometry": null,
                "properties": {"datetime": format!("{date}T17:56:23Z"), "sat:relative_orbit": orbit, "sat:orbit_state": if orbit == 103 { "ascending" } else { "descending" }, "proj:code": "EPSG:32631"},
                "assets": assets,
            }));
        }

        // ---------------- Landsat (30 m) : lwir11 en DN + QA_PIXEL
        let g30 = Grid::new(crs, grid.x0, grid.y0, 30.0, 30.0, 167, 167);
        for (date, after) in [("2026-01-10", false), ("2026-03-15", true)] {
            let id = format!("LC09_L2SP_193049_{}_02_T1", date.replace('-', ""));
            let k_to_dn = |k: f32| ((k - 149.0) / 0.003_418_02).round() as u16;
            let mut lst = vec![0u16; g30.len()];
            for row in 0..g30.height {
                for col in 0..g30.width {
                    let mut k = 305.0 + if after { 2.0 } else { 0.0 } + 0.4 * (rng.next() - 0.5);
                    if after
                        && (col as f64 - (camp.0 as f64 + 4.0) / 3.0).abs() < 2.0
                        && (row as f64 - (camp.1 as f64 + 4.0) / 3.0).abs() < 2.0
                    {
                        k += 1.5;
                    }
                    lst[row * g30.width + col] = k_to_dn(k);
                }
            }
            let qa = vec![21824u16; g30.len()];
            let mut assets = serde_json::Map::new();
            let p1 = format!("/blob/{id}/ST_B10.tif");
            let p2 = format!("/blob/{id}/QA_PIXEL.tif");
            files.insert(p1.clone(), geotiff_u16(&g30, &lst, Some(0), 50));
            files.insert(p2.clone(), geotiff_u16(&g30, &qa, Some(1), 50));
            assets.insert("lwir11".into(), json!({"href": format!("{base_url}{p1}"), "raster:bands": [{"unit": "kelvin", "scale": 0.00341802, "offset": 149.0, "nodata": 0}]}));
            assets.insert(
                "qa_pixel".into(),
                json!({"href": format!("{base_url}{p2}"), "raster:bands": [{"nodata": 1}]}),
            );
            items.entry("landsat").or_default().push(json!({
                "type": "Feature", "id": id, "collection": "landsat-c2-l2", "bbox": item_bbox, "geometry": null,
                "properties": {"datetime": format!("{date}T10:05:00Z"), "eo:cloud_cover": 2.0, "platform": "landsat-9", "proj:epsg": 32631},
                "assets": assets,
            }));
        }

        Scene {
            grid,
            bbox,
            camp,
            camp_center,
            track,
            files,
            items,
        }
    }

    /// CSV FIRMS : activité nocturne persistante sur le camp + un feu de brousse éloigné.
    pub fn firms_csv(&self, start_day: u32, days: u32) -> String {
        let mut s = String::from(
            "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n",
        );
        for d in start_day..start_day + days {
            if d > 31 {
                break;
            }
            let jitter = (d as f64 % 3.0 - 1.0) * 0.0008;
            s.push_str(&format!(
                "{:.5},{:.5},331.2,0.4,0.4,2026-03-{d:02},0130,N,VIIRS,n,2.0NRT,290.0,2.5,N\n",
                self.camp_center.lat + jitter,
                self.camp_center.lon - jitter
            ));
        }
        s
    }
}

pub fn draw_line_u16(
    data: &mut [u16],
    width: usize,
    (x0, y0): (f64, f64),
    (x1, y1): (f64, f64),
    v: u16,
) {
    let n = ((x1 - x0).abs().max((y1 - y0).abs()) * 2.0) as usize;
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let (x, y) = (
            (x0 + t * (x1 - x0)).round() as usize,
            (y0 + t * (y1 - y0)).round() as usize,
        );
        data[y * width + x] = v;
    }
}

/// Filtre STAC minimal côté serveur : collection + intervalle de dates + pagination.
pub fn stac_search(
    items: &[Value],
    body: &Value,
    page_size: usize,
    base: &str,
    path: &str,
) -> Value {
    let dt = body["datetime"].as_str().unwrap_or("..");
    let (a, b) = dt.split_once('/').unwrap();
    let (a, b) = (&a[..10], &b[..10]);
    let offset = body
        .get("token")
        .and_then(|t| t.as_str())
        .and_then(|t| t.strip_prefix("next:"))
        .and_then(|t| t.parse::<usize>().ok())
        .unwrap_or(0);
    let matching: Vec<&Value> = items
        .iter()
        .filter(|i| {
            let d = &i["properties"]["datetime"].as_str().unwrap()[..10];
            d >= a && d <= b
        })
        .collect();
    let page: Vec<Value> = matching
        .iter()
        .skip(offset)
        .take(page_size)
        .map(|v| (*v).clone())
        .collect();
    let mut links = vec![];
    if offset + page_size < matching.len() {
        let mut nb = body.clone();
        nb["token"] = json!(format!("next:{}", offset + page_size));
        links.push(
            json!({"rel": "next", "method": "POST", "href": format!("{base}{path}"), "body": nb}),
        );
    }
    json!({"type": "FeatureCollection", "features": page, "links": links, "context": {"matched": matching.len()}})
}
