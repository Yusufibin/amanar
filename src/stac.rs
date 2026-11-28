//! Client STAC (recherche paginée) + signature Planetary Computer (jetons SAS).

use crate::geo::BBox;
use crate::http::{HttpClient, HttpError};
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

#[derive(Debug, thiserror::Error)]
pub enum StacError {
    #[error(transparent)]
    Http(#[from] HttpError),
    #[error("réponse STAC invalide : {0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, StacError>;

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct RasterBand {
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub offset: Option<f64>,
    #[serde(default, deserialize_with = "de_nodata")]
    pub nodata: Option<f64>,
    #[serde(default)]
    pub unit: Option<String>,
}

fn de_nodata<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<f64>, D::Error> {
    let v = Option::<Value>::deserialize(d)?;
    Ok(match v {
        Some(Value::Number(n)) => n.as_f64(),
        Some(Value::String(s)) => match s.to_ascii_lowercase().as_str() {
            "nan" => Some(f64::NAN),
            "inf" => Some(f64::INFINITY),
            "-inf" => Some(f64::NEG_INFINITY),
            other => other.parse().ok(),
        },
        _ => None,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Asset {
    pub href: String,
    #[serde(default, rename = "type")]
    pub media_type: Option<String>,
    #[serde(default, rename = "raster:bands")]
    pub raster_bands: Option<Vec<RasterBand>>,
    #[serde(default, rename = "proj:transform")]
    pub proj_transform: Option<Vec<f64>>,
    #[serde(default, rename = "proj:shape")]
    pub proj_shape: Option<Vec<usize>>,
}

impl Asset {
    pub fn band(&self) -> RasterBand {
        self.raster_bands
            .as_ref()
            .and_then(|b| b.first().cloned())
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Item {
    pub id: String,
    #[serde(default)]
    pub collection: Option<String>,
    #[serde(default)]
    pub bbox: Option<Vec<f64>>,
    #[serde(default)]
    pub geometry: Option<Value>,
    #[serde(default)]
    pub properties: Map<String, Value>,
    #[serde(default)]
    pub assets: BTreeMap<String, Asset>,
}

impl Item {
    pub fn datetime(&self) -> Option<DateTime<Utc>> {
        let s = self
            .properties
            .get("datetime")
            .and_then(Value::as_str)
            .or_else(|| {
                self.properties
                    .get("start_datetime")
                    .and_then(Value::as_str)
            })?;
        DateTime::parse_from_rfc3339(s)
            .ok()
            .map(|d| d.with_timezone(&Utc))
    }

    pub fn date(&self) -> Option<NaiveDate> {
        self.datetime().map(|d| d.date_naive())
    }

    pub fn cloud_cover(&self) -> Option<f64> {
        self.properties
            .get("eo:cloud_cover")
            .and_then(Value::as_f64)
    }

    pub fn epsg(&self) -> Option<u32> {
        if let Some(e) = self.properties.get("proj:epsg").and_then(Value::as_u64) {
            return Some(e as u32);
        }
        self.properties
            .get("proj:code")
            .and_then(Value::as_str)
            .and_then(|s| s.trim_start_matches("EPSG:").parse().ok())
    }

    pub fn platform(&self) -> Option<&str> {
        self.properties.get("platform").and_then(Value::as_str)
    }

    pub fn bbox(&self) -> Option<BBox> {
        let b = self.bbox.as_ref()?;
        if b.len() >= 4 {
            let (a, c) = if b.len() == 6 {
                ((b[0], b[1]), (b[3], b[4]))
            } else {
                ((b[0], b[1]), (b[2], b[3]))
            };
            BBox::new(a.0, a.1, c.0, c.1).ok()
        } else {
            None
        }
    }

    /// Premier asset trouvé parmi plusieurs noms (les catalogues diffèrent : "red" vs "B04").
    pub fn asset_any(&self, names: &[&str]) -> Option<(&str, &Asset)> {
        names
            .iter()
            .find_map(|n| self.assets.get_key_value(*n).map(|(k, a)| (k.as_str(), a)))
    }
}

#[derive(Debug, Deserialize)]
struct Link {
    rel: String,
    href: String,
    #[serde(default)]
    method: Option<String>,
    #[serde(default)]
    body: Option<Value>,
    #[serde(default)]
    merge: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct FeatureCollection {
    #[serde(default)]
    features: Vec<Item>,
    #[serde(default)]
    links: Vec<Link>,
}

#[derive(Debug, Clone)]
pub struct SearchParams {
    pub collections: Vec<String>,
    pub bbox: BBox,
    pub start: NaiveDate,
    pub end: NaiveDate,
    pub page_size: usize,
    pub max_items: usize,
    /// Filtres « query » (extension STAC), ex. {"eo:cloud_cover": {"lt": 20}}.
    pub query: Option<Value>,
}

impl SearchParams {
    pub fn body(&self) -> Value {
        let mut b = json!({
            "collections": self.collections,
            "bbox": self.bbox.to_array(),
            "datetime": format!("{}T00:00:00Z/{}T23:59:59Z", self.start, self.end),
            "limit": self.page_size,
        });
        if let Some(q) = &self.query {
            b["query"] = q.clone();
        }
        b
    }
}

/// Signature des URL d'assets.
pub enum Signer {
    None,
    /// Microsoft Planetary Computer : jeton SAS par collection, mis en cache jusqu'à expiration.
    PlanetaryComputer {
        token_url: String,
        /// Fragments d'hôte nécessitant une signature.
        hosts: Vec<String>,
        cache: Mutex<HashMap<String, (String, DateTime<Utc>)>>,
    },
}

impl Signer {
    pub fn planetary_computer(token_url: impl Into<String>) -> Self {
        Self::planetary_computer_for(token_url, vec![".blob.core.windows.net".to_string()])
    }

    pub fn planetary_computer_for(token_url: impl Into<String>, hosts: Vec<String>) -> Self {
        Signer::PlanetaryComputer {
            token_url: token_url.into(),
            hosts,
            cache: Mutex::new(HashMap::new()),
        }
    }
}

pub struct StacClient {
    pub http: Arc<HttpClient>,
    pub root: String,
    pub signer: Signer,
}

pub const EARTH_SEARCH: &str = "https://earth-search.aws.element84.com/v1";
pub const PLANETARY_COMPUTER: &str = "https://planetarycomputer.microsoft.com/api/stac/v1";
pub const PC_TOKEN: &str = "https://planetarycomputer.microsoft.com/api/sas/v1/token";

impl StacClient {
    pub fn new(http: Arc<HttpClient>, root: impl Into<String>, signer: Signer) -> Self {
        Self {
            http,
            root: root.into().trim_end_matches('/').to_string(),
            signer,
        }
    }

    pub fn earth_search(http: Arc<HttpClient>) -> Self {
        Self::new(http, EARTH_SEARCH, Signer::None)
    }

    pub fn planetary_computer(http: Arc<HttpClient>) -> Self {
        Self::new(
            http,
            PLANETARY_COMPUTER,
            Signer::planetary_computer(PC_TOKEN),
        )
    }

    /// Recherche paginée (suit les liens « next » GET ou POST).
    pub fn search(&self, p: &SearchParams) -> Result<Vec<Item>> {
        let mut items = Vec::new();
        let mut body = p.body();
        let mut url = format!("{}/search", self.root);
        let mut method_post = true;
        let mut seen_pages = 0;
        loop {
            let page: FeatureCollection = if method_post {
                self.http.post_json(&url, &body)?
            } else {
                self.http.get_json(&url)?
            };
            seen_pages += 1;
            let n = page.features.len();
            items.extend(page.features);
            if items.len() >= p.max_items || n == 0 || seen_pages > 1000 {
                break;
            }
            let Some(next) = page.links.into_iter().find(|l| l.rel == "next") else {
                break;
            };
            url = next.href;
            method_post = next
                .method
                .as_deref()
                .map(|m| m.eq_ignore_ascii_case("POST"))
                .unwrap_or(false);
            if method_post {
                body = match (next.body, next.merge.unwrap_or(false)) {
                    (Some(Value::Object(nb)), true) => {
                        let mut merged = body.as_object().cloned().unwrap_or_default();
                        merged.extend(nb);
                        Value::Object(merged)
                    }
                    (Some(nb), _) => nb,
                    (None, _) => body,
                };
            }
        }
        items.truncate(p.max_items);
        // Dédoublonnage (certains serveurs répètent des items entre pages).
        let mut seen = std::collections::HashSet::new();
        items.retain(|i| seen.insert(i.id.clone()));
        items.sort_by_key(|i| i.datetime());
        Ok(items)
    }

    /// URL signée d'un asset (identité pour les catalogues publics).
    pub fn sign(&self, item: &Item, href: &str) -> Result<String> {
        match &self.signer {
            Signer::None => Ok(href.to_string()),
            Signer::PlanetaryComputer {
                token_url,
                hosts,
                cache,
            } => {
                if !hosts.iter().any(|h| href.contains(h.as_str())) || href.contains("sig=") {
                    return Ok(href.to_string());
                }
                let collection = item
                    .collection
                    .clone()
                    .ok_or_else(|| StacError::Invalid("item sans collection".into()))?;
                let now = Utc::now();
                let cached = cache.lock().unwrap().get(&collection).cloned();
                let token = match cached {
                    Some((t, exp)) if exp > now + chrono::Duration::minutes(5) => t,
                    _ => {
                        let v: Value = self.http.get_json(&format!("{token_url}/{collection}"))?;
                        let t = v
                            .get("token")
                            .and_then(Value::as_str)
                            .ok_or_else(|| StacError::Invalid("jeton SAS absent".into()))?
                            .to_string();
                        let exp = v
                            .get("msft:expiry")
                            .and_then(Value::as_str)
                            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                            .map(|d| d.with_timezone(&Utc))
                            .unwrap_or(now + chrono::Duration::minutes(30));
                        cache.lock().unwrap().insert(collection, (t.clone(), exp));
                        t
                    }
                };
                let sep = if href.contains('?') { '&' } else { '?' };
                Ok(format!("{href}{sep}{token}"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item_json() -> Value {
        json!({
            "id": "S2B_31PDT_20260313_0_L2A",
            "collection": "sentinel-2-l2a",
            "bbox": [1.9, 15.3, 2.9, 16.3],
            "properties": {"datetime": "2026-03-13T10:26:36.591Z", "eo:cloud_cover": 0.5, "proj:epsg": 32631, "platform": "sentinel-2b"},
            "assets": {
                "red": {"href": "https://x/B04.tif", "raster:bands": [{"scale": 0.0001, "offset": -0.1, "nodata": 0}]},
                "vv": {"href": "https://y/vv.tif", "raster:bands": [{"nodata": "nan"}]}
            }
        })
    }

    #[test]
    fn deserialisation_item() {
        let it: Item = serde_json::from_value(item_json()).unwrap();
        assert_eq!(it.epsg(), Some(32631));
        assert_eq!(it.cloud_cover(), Some(0.5));
        assert_eq!(it.date().unwrap().to_string(), "2026-03-13");
        assert_eq!(it.platform(), Some("sentinel-2b"));
        let b = it.assets["red"].band();
        assert_eq!(
            (b.scale, b.offset, b.nodata),
            (Some(0.0001), Some(-0.1), Some(0.0))
        );
        assert!(it.assets["vv"].band().nodata.unwrap().is_nan());
        assert_eq!(it.asset_any(&["B04", "red"]).unwrap().0, "red");
        assert!(it.asset_any(&["B99"]).is_none());
        assert!(
            it.bbox()
                .unwrap()
                .contains(crate::geo::LonLat::new(2.4, 15.5))
        );
    }

    #[test]
    fn epsg_via_proj_code() {
        let mut v = item_json();
        v["properties"].as_object_mut().unwrap().remove("proj:epsg");
        v["properties"]["proj:code"] = json!("EPSG:32630");
        let it: Item = serde_json::from_value(v).unwrap();
        assert_eq!(it.epsg(), Some(32630));
    }

    #[test]
    fn item_minimal_tolere() {
        let it: Item = serde_json::from_value(json!({"id": "x"})).unwrap();
        assert!(it.datetime().is_none() && it.epsg().is_none() && it.bbox().is_none());
    }

    #[test]
    fn corps_de_recherche() {
        let p = SearchParams {
            collections: vec!["sentinel-2-l2a".into()],
            bbox: BBox::new(2.3, 15.4, 2.5, 15.6).unwrap(),
            start: NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(),
            end: NaiveDate::from_ymd_opt(2026, 2, 1).unwrap(),
            page_size: 50,
            max_items: 200,
            query: Some(json!({"eo:cloud_cover": {"lt": 20}})),
        };
        let b = p.body();
        assert_eq!(b["datetime"], "2026-01-01T00:00:00Z/2026-02-01T23:59:59Z");
        assert_eq!(b["bbox"], json!([2.3, 15.4, 2.5, 15.6]));
        assert_eq!(b["query"]["eo:cloud_cover"]["lt"], 20);
    }

    #[test]
    fn signature_neutre_hors_azure() {
        let c = StacClient::new(
            Arc::new(HttpClient::default()),
            "http://127.0.0.1:1/",
            Signer::planetary_computer("http://127.0.0.1:1"),
        );
        let it: Item = serde_json::from_value(item_json()).unwrap();
        assert_eq!(
            c.sign(&it, "https://x/B04.tif").unwrap(),
            "https://x/B04.tif"
        );
        assert_eq!(c.root, "http://127.0.0.1:1");
    }
}
