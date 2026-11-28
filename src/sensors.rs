//! Capteurs : recherche des scènes, chargement des bandes sur la grille d'analyse,
//! masques nuages, mosaïque journalière et composites médians.

use crate::geo::BBox;
use crate::geotiff::{GeoTiff, GeoTiffError};
use crate::http::HttpClient;
use crate::indices::{landsat_qa_mask, scl_mask};
use crate::raster::{Grid, Raster, Resampling, median_composite};
use crate::source::{ByteSource, FileSource, HttpSource};
use crate::stac::{Item, SearchParams, StacClient, StacError};
use chrono::NaiveDate;
use serde::Serialize;
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Debug, thiserror::Error)]
pub enum SensorError {
    #[error(transparent)]
    Stac(#[from] StacError),
    #[error(transparent)]
    GeoTiff(#[from] GeoTiffError),
    #[error("asset {asset} absent de l'item {item}")]
    MissingAsset { item: String, asset: String },
    #[error("ouverture de {0} : {1}")]
    Open(String, std::io::Error),
}

pub type Result<T> = std::result::Result<T, SensorError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, PartialOrd, Ord)]
pub enum Sensor {
    Sentinel2,
    Sentinel1,
    Landsat,
}

impl Sensor {
    pub fn parse(s: &str) -> Option<Sensor> {
        match s.trim().to_ascii_lowercase().as_str() {
            "s2" | "sentinel2" | "sentinel-2" | "optique" | "optical" => Some(Sensor::Sentinel2),
            "s1" | "sentinel1" | "sentinel-1" | "sar" | "radar" => Some(Sensor::Sentinel1),
            "landsat" | "l8" | "l9" | "thermique" | "tir" | "lst" => Some(Sensor::Landsat),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Sensor::Sentinel2 => "Sentinel-2 L2A (optique 10 m)",
            Sensor::Sentinel1 => "Sentinel-1 RTC (SAR bande C, 10 m)",
            Sensor::Landsat => "Landsat 8/9 C2 L2 (thermique 100 m rééchantillonné 30 m)",
        }
    }

    pub fn collection(&self) -> &'static str {
        match self {
            Sensor::Sentinel2 => "sentinel-2-l2a",
            Sensor::Sentinel1 => "sentinel-1-rtc",
            Sensor::Landsat => "landsat-c2-l2",
        }
    }
}

/// Bande logique → noms d'assets possibles selon le catalogue.
pub fn asset_names(sensor: Sensor, band: &str) -> &'static [&'static str] {
    match (sensor, band) {
        (Sensor::Sentinel2, "blue") => &["blue", "B02"],
        (Sensor::Sentinel2, "green") => &["green", "B03"],
        (Sensor::Sentinel2, "red") => &["red", "B04"],
        (Sensor::Sentinel2, "nir") => &["nir", "B08"],
        (Sensor::Sentinel2, "swir16") => &["swir16", "B11"],
        (Sensor::Sentinel2, "swir22") => &["swir22", "B12"],
        (Sensor::Sentinel2, "scl") => &["scl", "SCL"],
        (Sensor::Sentinel1, "vv") => &["vv", "VV"],
        (Sensor::Sentinel1, "vh") => &["vh", "VH"],
        (Sensor::Landsat, "lwir11") => &["lwir11", "ST_B10"],
        (Sensor::Landsat, "qa") => &["qa_pixel", "QA_PIXEL"],
        _ => &[],
    }
}

pub const S2_BANDS: [&str; 6] = ["blue", "green", "red", "nir", "swir16", "swir22"];
pub const S1_BANDS: [&str; 2] = ["vv", "vh"];

/// Catalogue + capteur.
pub struct Catalog {
    pub sensor: Sensor,
    pub client: StacClient,
    pub collection: String,
}

impl Catalog {
    pub fn search(
        &self,
        bbox: &BBox,
        start: NaiveDate,
        end: NaiveDate,
        max_cloud: f64,
        max_items: usize,
    ) -> Result<Vec<Item>> {
        let query = match self.sensor {
            Sensor::Sentinel2 => Some(json!({"eo:cloud_cover": {"lt": max_cloud}})),
            Sensor::Landsat => Some(
                json!({"eo:cloud_cover": {"lt": max_cloud}, "platform": {"in": ["landsat-8", "landsat-9"]}}),
            ),
            Sensor::Sentinel1 => None,
        };
        let p = SearchParams {
            collections: vec![self.collection.clone()],
            bbox: *bbox,
            start,
            end,
            page_size: 100,
            max_items,
            query,
        };
        Ok(self.client.search(&p)?)
    }
}

/// Chargeur de bandes avec cache d'en-têtes COG.
pub struct Loader {
    pub http: Arc<HttpClient>,
    pub cache_dir: Option<PathBuf>,
    open: Mutex<HashMap<String, Arc<GeoTiff>>>,
    pub sources: Mutex<Vec<Arc<HttpSource>>>,
}

impl Loader {
    pub fn new(http: Arc<HttpClient>, cache_dir: Option<PathBuf>) -> Self {
        Self {
            http,
            cache_dir,
            open: Mutex::new(HashMap::new()),
            sources: Mutex::new(Vec::new()),
        }
    }

    pub fn open(&self, href: &str) -> Result<Arc<GeoTiff>> {
        let key = href.split('?').next().unwrap_or(href).to_string();
        if let Some(g) = self.open.lock().unwrap().get(&key) {
            return Ok(g.clone());
        }
        let src: Arc<dyn ByteSource> =
            if href.starts_with("http://") || href.starts_with("https://") {
                let s = Arc::new(
                    HttpSource::open(self.http.clone(), href, self.cache_dir.clone())
                        .map_err(|e| SensorError::Open(crate::http::redact(href), e))?,
                );
                self.sources.lock().unwrap().push(s.clone());
                s
            } else {
                let path = href.strip_prefix("file://").unwrap_or(href);
                Arc::new(
                    FileSource::open(std::path::Path::new(path))
                        .map_err(|e| SensorError::Open(path.to_string(), e))?,
                )
            };
        let gt = Arc::new(GeoTiff::open(src)?);
        self.open.lock().unwrap().insert(key, gt.clone());
        Ok(gt)
    }

    pub fn bytes_fetched(&self) -> u64 {
        self.sources
            .lock()
            .unwrap()
            .iter()
            .map(|s| s.bytes_fetched.load(std::sync::atomic::Ordering::Relaxed))
            .sum()
    }

    /// Charge une bande logique d'un item sur la grille, avec mise à l'échelle STAC (scale/offset).
    pub fn load_band(&self, cat: &Catalog, item: &Item, band: &str, grid: &Grid) -> Result<Raster> {
        let names = asset_names(cat.sensor, band);
        let (_, asset) = item
            .asset_any(names)
            .ok_or_else(|| SensorError::MissingAsset {
                item: item.id.clone(),
                asset: band.to_string(),
            })?;
        let href = cat.client.sign(item, &asset.href)?;
        let gt = self.open(&href)?;
        let categorical = matches!(band, "scl" | "qa");
        let method = if categorical {
            Resampling::Nearest
        } else if gt.info.grid().res_x < grid.res_x * 0.75 && gt.info.grid().crs == grid.crs {
            Resampling::Average
        } else {
            Resampling::Bilinear
        };
        let b = asset.band();
        let mut r = gt.read_to_grid_nodata(grid, 0, method, b.nodata)?;
        if !categorical {
            let (scale, offset) = (
                b.scale.unwrap_or(1.0) as f32,
                b.offset.unwrap_or(0.0) as f32,
            );
            if scale != 1.0 || offset != 0.0 {
                r = r.map(|v| v * scale + offset);
            }
        }
        Ok(r)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SceneInfo {
    pub date: NaiveDate,
    pub items: Vec<String>,
    pub valid_fraction: f64,
    pub cloud_cover: Option<f64>,
}

/// Composite multi-bandes d'une période.
#[derive(Debug, Clone)]
pub struct Composite {
    pub sensor: Sensor,
    pub bands: BTreeMap<String, Raster>,
    pub scenes: Vec<SceneInfo>,
}

impl Composite {
    pub fn band(&self, name: &str) -> Option<&Raster> {
        self.bands.get(name)
    }
}

/// Regroupe les items par date d'acquisition (mosaïque des tuiles MGRS / chemins Landsat adjacents).
pub fn group_by_date(items: &[Item]) -> BTreeMap<NaiveDate, Vec<Item>> {
    let mut m: BTreeMap<NaiveDate, Vec<Item>> = BTreeMap::new();
    for it in items {
        if let Some(d) = it.date() {
            m.entry(d).or_default().push(it.clone());
        }
    }
    m
}

/// Mosaïque « premier valide » de plusieurs rasters de même grille.
pub fn mosaic_first_valid(rs: Vec<Raster>) -> Option<Raster> {
    let mut it = rs.into_iter();
    let mut out = it.next()?;
    for r in it {
        for (o, v) in out.data.iter_mut().zip(r.data) {
            if !o.is_finite() && v.is_finite() {
                *o = v;
            }
        }
    }
    Some(out)
}

#[derive(Debug, Clone, Copy)]
pub struct CompositeParams {
    pub max_scenes: usize,
    /// Fraction minimale de pixels valides (hors nuages) dans l'emprise pour retenir une date.
    pub min_valid: f64,
}

impl Default for CompositeParams {
    fn default() -> Self {
        Self {
            max_scenes: 4,
            min_valid: 0.4,
        }
    }
}

/// Construit le composite médian d'une période pour un capteur.
pub fn build_composite(
    loader: &Loader,
    cat: &Catalog,
    items: &[Item],
    grid: &Grid,
    bands: &[&str],
    p: &CompositeParams,
) -> Result<Option<Composite>> {
    let groups = group_by_date(items);
    // Les dates les moins nuageuses d'abord.
    let mut dates: Vec<(NaiveDate, Vec<Item>)> = groups.into_iter().collect();
    dates.sort_by(|a, b| {
        let cc = |v: &Vec<Item>| v.iter().filter_map(Item::cloud_cover).fold(0.0, f64::max);
        cc(&a.1).partial_cmp(&cc(&b.1)).unwrap().then(a.0.cmp(&b.0))
    });
    let mut accepted: Vec<(SceneInfo, Vec<Item>, Option<Vec<bool>>)> = Vec::new();
    for (date, group) in dates {
        if accepted.len() >= p.max_scenes {
            break;
        }
        let mask_band = match cat.sensor {
            Sensor::Sentinel2 => Some("scl"),
            Sensor::Landsat => Some("qa"),
            Sensor::Sentinel1 => None,
        };
        let (mask, valid_fraction) = match mask_band {
            Some(mb) => {
                let mut layers = Vec::new();
                for it in &group {
                    match loader.load_band(cat, it, mb, grid) {
                        Ok(r) => layers.push(r),
                        Err(e) => log::warn!("{} {}: masque illisible ({e})", it.id, mb),
                    }
                }
                let Some(q) = mosaic_first_valid(layers) else {
                    continue;
                };
                let m = if mb == "scl" {
                    scl_mask(&q)
                } else {
                    landsat_qa_mask(&q)
                };
                let f = m.iter().filter(|&&b| b).count() as f64 / m.len().max(1) as f64;
                (Some(m), f)
            }
            None => {
                // SAR : pas de nuages ; on vérifie la couverture sur la première bande.
                let mut layers = Vec::new();
                for it in &group {
                    if let Ok(r) = loader.load_band(cat, it, bands[0], grid) {
                        layers.push(r);
                    }
                }
                let Some(r) = mosaic_first_valid(layers) else {
                    continue;
                };
                (None, r.valid_fraction())
            }
        };
        if valid_fraction < p.min_valid {
            log::info!(
                "{date} écartée : {:.0} % de pixels valides",
                valid_fraction * 100.0
            );
            continue;
        }
        let info = SceneInfo {
            date,
            items: group.iter().map(|i| i.id.clone()).collect(),
            valid_fraction,
            cloud_cover: group.iter().filter_map(Item::cloud_cover).reduce(f64::max),
        };
        accepted.push((info, group, mask));
    }
    if accepted.is_empty() {
        return Ok(None);
    }
    let mut out = BTreeMap::new();
    for &band in bands {
        let mut per_date = Vec::new();
        for (info, group, mask) in &accepted {
            let mut layers = Vec::new();
            for it in group {
                match loader.load_band(cat, it, band, grid) {
                    Ok(r) => layers.push(r),
                    Err(e) => log::warn!("{} {band}: {e}", it.id),
                }
            }
            let Some(mut r) = mosaic_first_valid(layers) else {
                log::warn!("{} : bande {band} indisponible", info.date);
                continue;
            };
            if let Some(m) = mask {
                r = r.masked(m);
            }
            per_date.push(r);
        }
        if let Some(c) = median_composite(&per_date) {
            out.insert(band.to_string(), c);
        }
    }
    let mut scenes: Vec<SceneInfo> = accepted.into_iter().map(|a| a.0).collect();
    scenes.sort_by_key(|s| s.date);
    Ok(Some(Composite {
        sensor: cat.sensor,
        bands: out,
        scenes,
    }))
}

/// Orbite relative Sentinel-1 la plus représentée dans les deux périodes (comparer des géométries
/// d'acquisition identiques est indispensable en SAR).
pub fn best_common_orbit(before: &[Item], after: &[Item]) -> Option<(i64, String)> {
    let key = |i: &Item| {
        let orbit = i
            .properties
            .get("sat:relative_orbit")
            .and_then(|v| v.as_i64())?;
        let dir = i
            .properties
            .get("sat:orbit_state")
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string();
        Some((orbit, dir))
    };
    let mut counts: HashMap<(i64, String), (usize, usize)> = HashMap::new();
    for i in before {
        if let Some(k) = key(i) {
            counts.entry(k).or_default().0 += 1;
        }
    }
    for i in after {
        if let Some(k) = key(i) {
            counts.entry(k).or_default().1 += 1;
        }
    }
    counts
        .into_iter()
        .filter(|(_, (b, a))| *b > 0 && *a > 0)
        .max_by(|x, y| {
            (x.1.0.min(x.1.1), x.1.0 + x.1.1, -(x.0.0)).cmp(&(
                y.1.0.min(y.1.1),
                y.1.0 + y.1.1,
                -(y.0.0),
            ))
        })
        .map(|(k, _)| k)
}

pub fn filter_orbit(items: &[Item], orbit: &(i64, String)) -> Vec<Item> {
    items
        .iter()
        .filter(|i| {
            i.properties
                .get("sat:relative_orbit")
                .and_then(|v| v.as_i64())
                == Some(orbit.0)
                && i.properties
                    .get("sat:orbit_state")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?")
                    == orbit.1
        })
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::Crs;

    fn item(id: &str, date: &str, orbit: i64, dir: &str) -> Item {
        serde_json::from_value(json!({
            "id": id, "properties": {"datetime": format!("{date}T10:00:00Z"), "sat:relative_orbit": orbit, "sat:orbit_state": dir}
        }))
        .unwrap()
    }

    #[test]
    fn parse_capteurs() {
        assert_eq!(Sensor::parse("S2"), Some(Sensor::Sentinel2));
        assert_eq!(Sensor::parse("sar"), Some(Sensor::Sentinel1));
        assert_eq!(Sensor::parse("thermique"), Some(Sensor::Landsat));
        assert_eq!(Sensor::parse("modis"), None);
        assert_eq!(asset_names(Sensor::Sentinel2, "red"), &["red", "B04"]);
        assert!(asset_names(Sensor::Sentinel1, "red").is_empty());
    }

    #[test]
    fn regroupement_par_date_et_mosaique() {
        let items = vec![
            item("a", "2026-01-01", 1, "ascending"),
            item("b", "2026-01-01", 1, "ascending"),
            item("c", "2026-01-13", 1, "ascending"),
        ];
        let g = group_by_date(&items);
        assert_eq!(g.len(), 2);
        assert_eq!(g.values().next().unwrap().len(), 2);

        let grid = Grid::new(Crs::Wgs84, 0.0, 1.0, 1.0, 1.0, 3, 1);
        let m = mosaic_first_valid(vec![
            Raster::new(grid, vec![1.0, f32::NAN, f32::NAN]),
            Raster::new(grid, vec![9.0, 2.0, f32::NAN]),
        ])
        .unwrap();
        assert_eq!(m.data[0], 1.0);
        assert_eq!(m.data[1], 2.0);
        assert!(m.data[2].is_nan());
        assert!(mosaic_first_valid(vec![]).is_none());
    }

    #[test]
    fn orbite_commune() {
        let before = vec![
            item("a", "2026-01-01", 103, "ascending"),
            item("b", "2026-01-02", 22, "descending"),
            item("c", "2026-01-13", 103, "ascending"),
        ];
        let after = vec![
            item("d", "2026-03-01", 103, "ascending"),
            item("e", "2026-03-02", 51, "descending"),
        ];
        let o = best_common_orbit(&before, &after).unwrap();
        assert_eq!(o, (103, "ascending".to_string()));
        assert_eq!(filter_orbit(&before, &o).len(), 2);
        assert!(best_common_orbit(&before, &[]).is_none());
    }
}
