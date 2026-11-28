use amanar::geo::BBox;
use amanar::geotiff::GeoTiff;
use amanar::http::HttpClient;
use amanar::pipeline::{Endpoints, ScanConfig, run_scan};
use amanar::raster::Resampling;
use amanar::sensors::Sensor;
use amanar::source::FileSource;
use amanar::thermal::{cluster_hotspots, fetch_firms, parse_firms_csv};
use amanar::tracks::{TrackParams, detect_tracks};
use anyhow::{Context, Result, anyhow, bail};
use chrono::NaiveDate;
use clap::{Args, Parser, Subcommand};
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "amanar", version, about = "GEOINT satellitaire sur le Sahel : détection d'anomalies optique / SAR / thermique", long_about = None)]
struct Cli {
    /// Journalisation détaillée (-v, -vv)
    #[arg(short, long, action = clap::ArgAction::Count, global = true)]
    verbose: u8,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Liste les scènes disponibles sur une zone et une période.
    Search(SearchArgs),
    /// Analyse complète avant/après : composites, changements, pistes, thermique, rapport.
    Scan(Box<ScanArgs>),
    /// Points chauds FIRMS regroupés (DBSCAN) en GeoJSON.
    Thermal(ThermalArgs),
    /// Détection de pistes sur un GeoTIFF local (optionnellement comparé à une image antérieure).
    Tracks(TracksArgs),
}

#[derive(Args, Clone)]
struct EndpointArgs {
    #[arg(long, hide = true)]
    s2_stac: Option<String>,
    #[arg(long, hide = true)]
    s1_stac: Option<String>,
    #[arg(long, hide = true)]
    landsat_stac: Option<String>,
    #[arg(long, hide = true)]
    pc_token_url: Option<String>,
    #[arg(long, hide = true)]
    sign_host: Vec<String>,
    #[arg(long, hide = true)]
    firms_api: Option<String>,
}

impl EndpointArgs {
    fn build(&self) -> Endpoints {
        let mut e = Endpoints::default();
        if let Some(v) = &self.s2_stac {
            e.s2_stac = v.clone();
        }
        if let Some(v) = &self.s1_stac {
            e.s1_stac = v.clone();
        }
        if let Some(v) = &self.landsat_stac {
            e.landsat_stac = v.clone();
        }
        if let Some(v) = &self.pc_token_url {
            e.pc_token = v.clone();
        }
        if !self.sign_host.is_empty() {
            e.sign_hosts = self.sign_host.clone();
        }
        if let Some(v) = &self.firms_api {
            e.firms_api = v.clone();
        }
        e
    }
}

#[derive(Args)]
struct SearchArgs {
    /// Emprise : min_lon,min_lat,max_lon,max_lat
    #[arg(long, allow_hyphen_values = true)]
    bbox: BBox,
    #[arg(long)]
    from: NaiveDate,
    #[arg(long)]
    to: NaiveDate,
    /// s2, s1 ou landsat
    #[arg(long, default_value = "s2")]
    sensor: String,
    #[arg(long, default_value_t = 30.0)]
    max_cloud: f64,
    #[arg(long, default_value_t = 100)]
    limit: usize,
    /// Sortie JSON
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    endpoints: EndpointArgs,
}

fn parse_period(s: &str) -> Result<(NaiveDate, NaiveDate)> {
    let (a, b) = s
        .split_once(':')
        .or_else(|| s.split_once(".."))
        .ok_or_else(|| anyhow!("période attendue sous la forme AAAA-MM-JJ:AAAA-MM-JJ"))?;
    let p = |x: &str| {
        NaiveDate::parse_from_str(x.trim(), "%Y-%m-%d").map_err(|e| anyhow!("date « {x} » : {e}"))
    };
    let (a, b) = (p(a)?, p(b)?);
    if a > b {
        bail!("période inversée : {a} > {b}");
    }
    Ok((a, b))
}

#[derive(Args)]
struct ScanArgs {
    #[arg(long, allow_hyphen_values = true)]
    bbox: BBox,
    /// Période de référence AAAA-MM-JJ:AAAA-MM-JJ
    #[arg(long, value_parser = parse_period)]
    before: (NaiveDate, NaiveDate),
    /// Période analysée AAAA-MM-JJ:AAAA-MM-JJ
    #[arg(long, value_parser = parse_period)]
    after: (NaiveDate, NaiveDate),
    /// Capteurs : s2,s1,landsat (FIRMS est contrôlé par --firms-*)
    #[arg(long, value_delimiter = ',', default_value = "s2,s1,landsat")]
    sensors: Vec<String>,
    #[arg(long, short, default_value = "amanar-out")]
    out: PathBuf,
    /// Résolution d'analyse (m)
    #[arg(long, default_value_t = 10.0)]
    res: f64,
    #[arg(long, default_value_t = 30.0)]
    max_cloud: f64,
    #[arg(long, default_value_t = 4)]
    max_scenes: usize,
    /// Fraction minimale de pixels sans nuage pour retenir une date
    #[arg(long, default_value_t = 0.4)]
    min_valid: f64,
    /// Seuil du score z robuste
    #[arg(long, default_value_t = 4.0)]
    z: f64,
    /// Hausse minimale de rétrodiffusion SAR (dB)
    #[arg(long, default_value_t = 3.0)]
    sar_min_db: f64,
    /// Surface minimale d'une anomalie (m²)
    #[arg(long, default_value_t = 400.0)]
    min_area: f64,
    /// Désactive la détection de pistes
    #[arg(long)]
    no_tracks: bool,
    /// Clé API FIRMS (sinon variable FIRMS_MAP_KEY)
    #[arg(long, env = "FIRMS_MAP_KEY", hide_env_values = true)]
    firms_key: Option<String>,
    /// CSV FIRMS local (remplace l'API)
    #[arg(long)]
    firms_csv: Option<PathBuf>,
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "VIIRS_SNPP_SP,VIIRS_SNPP_NRT,VIIRS_NOAA20_NRT"
    )]
    firms_sources: Vec<String>,
    #[arg(long)]
    no_firms: bool,
    /// Export CSV ACLED pour le contexte
    #[arg(long)]
    acled_csv: Option<PathBuf>,
    /// Cache disque des tuiles COG
    #[arg(long)]
    cache: Option<PathBuf>,
    /// Maille de la version publique (km, ≥ 1)
    #[arg(long, default_value_t = 10.0)]
    public_cell_km: f64,
    #[arg(long, default_value_t = 2500.0)]
    max_area_km2: f64,
    /// N'écrit pas les couches GeoTIFF ni les aperçus PNG
    #[arg(long)]
    no_layers: bool,
    #[command(flatten)]
    endpoints: EndpointArgs,
}

#[derive(Args)]
struct ThermalArgs {
    #[arg(long, allow_hyphen_values = true)]
    bbox: BBox,
    #[arg(long)]
    from: NaiveDate,
    #[arg(long)]
    to: NaiveDate,
    #[arg(long, env = "FIRMS_MAP_KEY", hide_env_values = true)]
    firms_key: Option<String>,
    #[arg(long)]
    firms_csv: Option<PathBuf>,
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "VIIRS_SNPP_SP,VIIRS_SNPP_NRT,VIIRS_NOAA20_NRT"
    )]
    firms_sources: Vec<String>,
    #[arg(long, default_value_t = 750.0)]
    eps_m: f64,
    #[arg(long, default_value_t = 2)]
    min_pts: usize,
    #[arg(long, short, default_value = "thermal.geojson")]
    out: PathBuf,
    #[command(flatten)]
    endpoints: EndpointArgs,
}

#[derive(Args)]
struct TracksArgs {
    /// GeoTIFF mono-bande (ex. brillance ou SWIR)
    #[arg(long)]
    input: PathBuf,
    /// GeoTIFF antérieur (même zone) pour ne garder que les nouvelles pistes
    #[arg(long)]
    before: Option<PathBuf>,
    #[arg(long, default_value_t = 4.0)]
    z: f32,
    #[arg(long, default_value_t = 300.0)]
    min_length: f64,
    /// Pistes plus sombres que le fond
    #[arg(long)]
    dark: bool,
    #[arg(long, short, default_value = "tracks.geojson")]
    out: PathBuf,
}

fn main() {
    let cli = Cli::parse();
    let level = match cli.verbose {
        0 => "info",
        1 => "debug",
        _ => "trace",
    };
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or(format!("amanar={level},warn")),
    )
    .format_target(false)
    .init();
    if let Err(e) = run(cli.cmd) {
        eprintln!("erreur : {e:#}");
        std::process::exit(1);
    }
}

fn run(cmd: Cmd) -> Result<()> {
    let http = Arc::new(HttpClient::default());
    match cmd {
        Cmd::Search(a) => {
            let sensor = Sensor::parse(&a.sensor)
                .ok_or_else(|| anyhow!("capteur inconnu « {} » (s2, s1, landsat)", a.sensor))?;
            let cat = a.endpoints.build().catalog(http, sensor);
            let items = cat.search(&a.bbox, a.from, a.to, a.max_cloud, a.limit)?;
            if a.json {
                let v: Vec<_> = items
                    .iter()
                    .map(|i| json!({"id": i.id, "datetime": i.datetime().map(|d| d.to_rfc3339()), "cloud_cover": i.cloud_cover(), "epsg": i.epsg(), "platform": i.platform()}))
                    .collect();
                println!("{}", serde_json::to_string_pretty(&v)?);
            } else {
                println!("{} scène(s) {} :", items.len(), sensor.label());
                for i in &items {
                    let cc = i
                        .cloud_cover()
                        .map(|c| format!("{c:5.1} %"))
                        .unwrap_or_else(|| "    —  ".into());
                    println!(
                        "  {}  nuages {cc}  {}",
                        i.date().map(|d| d.to_string()).unwrap_or_default(),
                        i.id
                    );
                }
            }
        }
        Cmd::Scan(a) => {
            let mut cfg = ScanConfig::new(a.bbox, a.before, a.after, a.out.clone());
            cfg.sensors = a
                .sensors
                .iter()
                .filter(|s| !s.trim().is_empty())
                .map(|s| Sensor::parse(s).ok_or_else(|| anyhow!("capteur inconnu « {s} »")))
                .collect::<Result<Vec<_>>>()?;
            cfg.sensors.sort();
            cfg.sensors.dedup();
            cfg.resolution = a.res;
            cfg.max_cloud = a.max_cloud;
            cfg.composite.max_scenes = a.max_scenes.max(1);
            cfg.composite.min_valid = a.min_valid.clamp(0.0, 1.0);
            cfg.analysis.score.z_threshold = a.z;
            cfg.analysis.score.sar_min_db = a.sar_min_db;
            cfg.analysis.min_area_m2 = a.min_area;
            cfg.analysis.tracks.z_threshold = a.z as f32;
            cfg.analysis.detect_tracks = !a.no_tracks;
            cfg.firms_key = a.firms_key.filter(|k| !k.trim().is_empty());
            cfg.firms_csv = a.firms_csv;
            cfg.firms_sources = a.firms_sources;
            cfg.use_firms = !a.no_firms;
            cfg.acled_csv = a.acled_csv;
            cfg.cache_dir = a.cache;
            cfg.public_cell_km = a.public_cell_km;
            cfg.max_area_km2 = a.max_area_km2;
            cfg.write_layers = !a.no_layers;
            cfg.endpoints = a.endpoints.build();
            let out = run_scan(&cfg, http)?;
            for w in &out.warnings {
                log::warn!("{w}");
            }
            let s = &out.summary;
            println!(
                "{} anomalie(s) — élevée {}, moyenne {}, faible {} ; {:.3} km² changés ; {:.1} km de nouvelles pistes ; {} groupe(s) thermique(s)",
                s.detections,
                s.by_confidence[2],
                s.by_confidence[1],
                s.by_confidence[0],
                s.changed_area_km2,
                s.new_tracks_km,
                s.thermal_clusters
            );
            println!(
                "Résultats dans {} (rapport : report.md, diffusion : public.geojson)",
                a.out.display()
            );
        }
        Cmd::Thermal(a) => {
            let hs = if let Some(p) = &a.firms_csv {
                parse_firms_csv(
                    &std::fs::read_to_string(p).with_context(|| p.display().to_string())?,
                    "csv",
                )?
                .into_iter()
                .filter(|h| a.bbox.contains(h.pos) && h.date >= a.from && h.date <= a.to)
                .collect()
            } else {
                let key = a.firms_key.as_deref().ok_or_else(|| {
                    anyhow!("clé FIRMS requise (--firms-key ou FIRMS_MAP_KEY) ou --firms-csv")
                })?;
                fetch_firms(
                    &http,
                    &a.endpoints.build().firms_api,
                    key,
                    &a.firms_sources,
                    &a.bbox,
                    a.from,
                    a.to,
                )?
            };
            let clusters = cluster_hotspots(&hs, a.eps_m, a.min_pts);
            let features: Vec<_> = clusters
                .iter()
                .map(|c| {
                    json!({"type": "Feature", "geometry": {"type": "Point", "coordinates": [c.centroid.lon, c.centroid.lat]}, "properties": serde_json::to_value(c).unwrap()})
                })
                .collect();
            std::fs::write(
                &a.out,
                serde_json::to_vec_pretty(
                    &json!({"type": "FeatureCollection", "features": features}),
                )?,
            )?;
            println!(
                "{} point(s) chaud(s), {} groupe(s) → {}",
                hs.len(),
                clusters.len(),
                a.out.display()
            );
        }
        Cmd::Tracks(a) => {
            let open = |p: &PathBuf| -> Result<amanar::raster::Raster> {
                let gt = GeoTiff::open(Arc::new(
                    FileSource::open(p).with_context(|| p.display().to_string())?,
                ))?;
                let g = gt.info.grid();
                Ok(gt.read_window(0, 0, 0, 0, g.width, g.height)?)
            };
            let after = open(&a.input)?;
            let before = match &a.before {
                Some(p) => Some(open(p)?.resample(&after.grid, Resampling::Bilinear)),
                None => None,
            };
            let params = TrackParams {
                z_threshold: a.z,
                min_length_m: a.min_length,
                bright: !a.dark,
                ..Default::default()
            };
            let tracks = detect_tracks(&after, before.as_ref(), &params);
            let kept: Vec<_> = tracks
                .iter()
                .filter(|t| before.is_none() || t.is_new)
                .collect();
            let features: Vec<_> = kept
                .iter()
                .map(|t| {
                    json!({"type": "Feature",
                        "geometry": {"type": "LineString", "coordinates": t.points.iter().map(|p| [p.lon, p.lat]).collect::<Vec<_>>()},
                        "properties": {"length_m": t.length_m, "response_z": t.response_z, "before_z": t.before_z, "is_new": t.is_new}})
                })
                .collect();
            std::fs::write(
                &a.out,
                serde_json::to_vec_pretty(
                    &json!({"type": "FeatureCollection", "features": features}),
                )?,
            )?;
            println!("{} piste(s) → {}", kept.len(), a.out.display());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodes() {
        let (a, b) = parse_period("2026-01-01:2026-02-15").unwrap();
        assert_eq!(
            (a.to_string(), b.to_string()),
            ("2026-01-01".into(), "2026-02-15".into())
        );
        assert!(parse_period("2026-01-01..2026-02-15").is_ok());
        assert!(parse_period("2026-02-15:2026-01-01").is_err());
        assert!(parse_period("2026-01-01").is_err());
        assert!(parse_period("hier:demain").is_err());
    }

    #[test]
    fn cli_valide() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }
}
