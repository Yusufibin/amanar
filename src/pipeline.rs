//! Orchestration d'une analyse complète (« scan ») : recherche, composites, analyse, exports.

use crate::acled::{AcledEvent, load_acled};
use crate::analysis::{AnalysisInputs, AnalysisParams, analyze};
use crate::export;
use crate::geo::{BBox, Crs};
use crate::geotiff::write_geotiff_file;
use crate::http::HttpClient;
use crate::raster::Grid;
use crate::sensors::{
    Catalog, Composite, CompositeParams, Loader, S1_BANDS, S2_BANDS, Sensor, best_common_orbit,
    build_composite, filter_orbit,
};
use crate::stac::{EARTH_SEARCH, PC_TOKEN, PLANETARY_COMPUTER, Signer, StacClient};
use crate::thermal::{FIRMS_API, Hotspot, fetch_firms, parse_firms_csv};
use anyhow::{Context, Result, bail};
use chrono::NaiveDate;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Endpoints {
    pub s2_stac: String,
    pub s1_stac: String,
    pub landsat_stac: String,
    pub pc_token: String,
    /// Fragments d'hôtes dont les URL doivent être signées par le jeton Planetary Computer.
    pub sign_hosts: Vec<String>,
    pub firms_api: String,
}

impl Default for Endpoints {
    fn default() -> Self {
        Self {
            s2_stac: EARTH_SEARCH.into(),
            s1_stac: PLANETARY_COMPUTER.into(),
            landsat_stac: PLANETARY_COMPUTER.into(),
            pc_token: PC_TOKEN.into(),
            sign_hosts: vec![".blob.core.windows.net".into()],
            firms_api: FIRMS_API.into(),
        }
    }
}

impl Endpoints {
    pub fn catalog(&self, http: Arc<HttpClient>, sensor: Sensor) -> Catalog {
        let (root, sign) = match sensor {
            Sensor::Sentinel2 => (&self.s2_stac, false),
            Sensor::Sentinel1 => (&self.s1_stac, true),
            Sensor::Landsat => (&self.landsat_stac, true),
        };
        let signer = if sign {
            Signer::planetary_computer_for(self.pc_token.clone(), self.sign_hosts.clone())
        } else {
            Signer::None
        };
        Catalog {
            sensor,
            client: StacClient::new(http, root.clone(), signer),
            collection: sensor.collection().to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScanConfig {
    pub bbox: BBox,
    pub before: (NaiveDate, NaiveDate),
    pub after: (NaiveDate, NaiveDate),
    pub sensors: Vec<Sensor>,
    pub firms_key: Option<String>,
    pub firms_csv: Option<PathBuf>,
    pub firms_sources: Vec<String>,
    pub use_firms: bool,
    pub acled_csv: Option<PathBuf>,
    pub resolution: f64,
    pub max_cloud: f64,
    pub composite: CompositeParams,
    pub analysis: AnalysisParams,
    pub out_dir: PathBuf,
    pub cache_dir: Option<PathBuf>,
    pub public_cell_km: f64,
    pub public_min_count: usize,
    pub max_area_km2: f64,
    pub write_layers: bool,
    pub endpoints: Endpoints,
}

impl ScanConfig {
    pub fn new(
        bbox: BBox,
        before: (NaiveDate, NaiveDate),
        after: (NaiveDate, NaiveDate),
        out_dir: PathBuf,
    ) -> Self {
        Self {
            bbox,
            before,
            after,
            sensors: vec![Sensor::Sentinel2, Sensor::Sentinel1, Sensor::Landsat],
            firms_key: None,
            firms_csv: None,
            firms_sources: vec![
                "VIIRS_SNPP_SP".into(),
                "VIIRS_SNPP_NRT".into(),
                "VIIRS_NOAA20_NRT".into(),
            ],
            use_firms: true,
            acled_csv: None,
            resolution: 10.0,
            max_cloud: 30.0,
            composite: CompositeParams::default(),
            analysis: AnalysisParams::default(),
            out_dir,
            cache_dir: None,
            public_cell_km: 10.0,
            public_min_count: 1,
            max_area_km2: 2500.0,
            write_layers: true,
            endpoints: Endpoints::default(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.bbox.validate()?;
        if self.before.0 > self.before.1 || self.after.0 > self.after.1 {
            bail!("période invalide : début postérieur à la fin");
        }
        if self.before.1 >= self.after.0 {
            bail!(
                "la période de référence doit précéder la période analysée ({} ≥ {})",
                self.before.1,
                self.after.0
            );
        }
        let a = self.bbox.area_km2();
        if a > self.max_area_km2 {
            bail!(
                "zone trop vaste ({a:.0} km² > {:.0} km²) : découpez-la ou augmentez --max-area-km2",
                self.max_area_km2
            );
        }
        if !(1.0..=1000.0).contains(&self.resolution) {
            bail!("résolution hors bornes (1–1000 m)");
        }
        if self.public_cell_km < 1.0 {
            bail!(
                "la maille publique doit être ≥ 1 km pour éviter de diffuser des positions précises"
            );
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct ScanOutput {
    pub summary: crate::analysis::Summary,
    pub files: Vec<PathBuf>,
    pub warnings: Vec<String>,
}

fn sensor_bands(s: Sensor) -> &'static [&'static str] {
    match s {
        Sensor::Sentinel2 => &S2_BANDS,
        Sensor::Sentinel1 => &S1_BANDS,
        Sensor::Landsat => &["lwir11"],
    }
}

pub fn analysis_grid(bbox: &BBox, res: f64) -> Grid {
    let crs = Crs::utm_for(bbox.center());
    Grid::for_bbox(bbox, crs, res)
}

pub fn run_scan(cfg: &ScanConfig, http: Arc<HttpClient>) -> Result<ScanOutput> {
    cfg.validate()?;
    std::fs::create_dir_all(&cfg.out_dir)
        .with_context(|| format!("création de {}", cfg.out_dir.display()))?;
    let grid = analysis_grid(&cfg.bbox, cfg.resolution);
    log::info!(
        "grille d'analyse {} {}×{} px à {} m",
        grid.crs,
        grid.width,
        grid.height,
        cfg.resolution
    );
    let loader = Loader::new(http.clone(), cfg.cache_dir.clone());
    let mut warnings = Vec::new();
    let mut composites: Vec<(Sensor, Composite, Composite)> = Vec::new();

    for &sensor in &cfg.sensors {
        let cat = cfg.endpoints.catalog(http.clone(), sensor);
        let res: Result<Option<(Composite, Composite)>> = (|| {
            let mut before =
                cat.search(&cfg.bbox, cfg.before.0, cfg.before.1, cfg.max_cloud, 500)?;
            let mut after = cat.search(&cfg.bbox, cfg.after.0, cfg.after.1, cfg.max_cloud, 500)?;
            log::info!(
                "{} : {} scènes avant, {} après",
                sensor.label(),
                before.len(),
                after.len()
            );
            if sensor == Sensor::Sentinel1 {
                let Some(orbit) = best_common_orbit(&before, &after) else {
                    warnings.push(
                        "Sentinel-1 : aucune orbite relative commune aux deux périodes".into(),
                    );
                    return Ok(None);
                };
                log::info!("Sentinel-1 : orbite relative {} ({})", orbit.0, orbit.1);
                before = filter_orbit(&before, &orbit);
                after = filter_orbit(&after, &orbit);
            }
            if before.is_empty() || after.is_empty() {
                warnings.push(format!(
                    "{} : pas de scène exploitable dans l'une des périodes",
                    sensor.label()
                ));
                return Ok(None);
            }
            let bands = sensor_bands(sensor);
            let b = build_composite(&loader, &cat, &before, &grid, bands, &cfg.composite)?;
            let a = build_composite(&loader, &cat, &after, &grid, bands, &cfg.composite)?;
            match (b, a) {
                (Some(b), Some(a)) => Ok(Some((b, a))),
                _ => {
                    warnings.push(format!(
                        "{} : couverture nuageuse ou emprise insuffisante",
                        sensor.label()
                    ));
                    Ok(None)
                }
            }
        })();
        match res {
            Ok(Some((b, a))) => composites.push((sensor, b, a)),
            Ok(None) => {}
            Err(e) => warnings.push(format!("{} : {e:#}", sensor.label())),
        }
    }

    // Points chauds (période analysée).
    let mut hotspots: Vec<Hotspot> = Vec::new();
    if let Some(p) = &cfg.firms_csv {
        let text =
            std::fs::read_to_string(p).with_context(|| format!("lecture {}", p.display()))?;
        hotspots = parse_firms_csv(&text, "csv")?
            .into_iter()
            .filter(|h| cfg.bbox.contains(h.pos) && h.date >= cfg.after.0 && h.date <= cfg.after.1)
            .collect();
    } else if cfg.use_firms {
        match &cfg.firms_key {
            Some(key) => match fetch_firms(
                &http,
                &cfg.endpoints.firms_api,
                key,
                &cfg.firms_sources,
                &cfg.bbox,
                cfg.after.0,
                cfg.after.1,
            ) {
                Ok(h) => hotspots = h,
                Err(e) => warnings.push(format!("FIRMS : {e}")),
            },
            None => warnings.push(
                "FIRMS ignoré : pas de clé (--firms-key ou FIRMS_MAP_KEY) ni de --firms-csv".into(),
            ),
        }
    }

    let acled: Vec<AcledEvent> = match &cfg.acled_csv {
        Some(p) => load_acled(p).with_context(|| format!("lecture ACLED {}", p.display()))?,
        None => Vec::new(),
    };

    let get = |s: Sensor| composites.iter().find(|c| c.0 == s).map(|c| (&c.1, &c.2));
    let inputs = AnalysisInputs {
        grid,
        optical: get(Sensor::Sentinel2),
        sar: get(Sensor::Sentinel1),
        lst: get(Sensor::Landsat),
        hotspots: &hotspots,
        acled: &acled,
        context_window: (cfg.before.0, cfg.after.1),
    };
    let result = analyze(&inputs, &cfg.analysis);

    // --- Exports
    let out = &cfg.out_dir;
    let mut files = Vec::new();
    let meta = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "bbox": cfg.bbox.to_array(),
        "before": [cfg.before.0.to_string(), cfg.before.1.to_string()],
        "after": [cfg.after.0.to_string(), cfg.after.1.to_string()],
        "grid": {"epsg": grid.crs.epsg(), "res_m": cfg.resolution, "width": grid.width, "height": grid.height},
        "sensors": composites.iter().map(|c| format!("{:?}", c.0)).collect::<Vec<_>>(),
        "avertissement": "Usage interne. Coordonnées précises : ne pas diffuser. Aucune attribution à un acteur.",
    });
    let p = out.join("detections.geojson");
    std::fs::write(
        &p,
        serde_json::to_vec_pretty(&export::detections_geojson(
            &result.detections,
            meta.clone(),
        ))?,
    )?;
    files.push(p);
    let p = out.join("detections.csv");
    export::write_csv(&p, &result.detections)?;
    files.push(p);
    let p = out.join("public.geojson");
    let label = format!(
        "{}/{}",
        cfg.after.0.format("%Y-%m"),
        cfg.after.1.format("%Y-%m")
    );
    std::fs::write(
        &p,
        serde_json::to_vec_pretty(&export::public_geojson(
            &result.detections,
            &cfg.bbox,
            cfg.public_cell_km,
            cfg.public_min_count,
            &label,
        ))?,
    )?;
    files.push(p);
    let p = out.join("thermal_clusters.json");
    std::fs::write(&p, serde_json::to_vec_pretty(&result.thermal)?)?;
    files.push(p);

    if cfg.write_layers {
        let ldir = out.join("layers");
        std::fs::create_dir_all(&ldir)?;
        for (name, r) in result.layers.named() {
            let p = ldir.join(format!("{name}.tif"));
            write_geotiff_file(&p, r)?;
            files.push(p);
        }
        for (s, b, a) in &composites {
            for (band, r) in &a.bands {
                let p = ldir.join(format!("{:?}_after_{band}.tif", s).to_lowercase());
                write_geotiff_file(&p, r)?;
                files.push(p);
            }
            let _ = b;
        }
        let qdir = out.join("quicklooks");
        std::fs::create_dir_all(&qdir)?;
        if let Some((_, _, a)) = composites.iter().find(|c| c.0 == Sensor::Sentinel2)
            && let (Some(r), Some(g), Some(b)) = (a.band("red"), a.band("green"), a.band("blue"))
        {
            let mut img = export::true_color(r, g, b);
            export::overlay(&mut img, r, &result.detections);
            let p = qdir.join("after_truecolor.png");
            img.save_png(&p)?;
            files.push(p);
        }
        for (name, r, lim) in [
            ("optical_z", &result.layers.optical_z, 8.0),
            ("sar_db", &result.layers.sar_db, 6.0),
            ("lst_delta_k", &result.layers.lst_delta, 5.0),
        ] {
            if let Some(r) = r {
                let mut img = export::diverging(r, lim);
                export::overlay(&mut img, r, &result.detections);
                let p = qdir.join(format!("{name}.png"));
                img.save_png(&p)?;
                files.push(p);
            }
        }
    }

    let mut scenes = Vec::new();
    for (s, b, a) in &composites {
        for (lbl, c) in [("référence", b), ("analysée", a)] {
            scenes.push((
                format!("{s:?}"),
                lbl.to_string(),
                c.scenes.iter().map(|x| x.date.to_string()).collect(),
            ));
        }
    }
    let p = out.join("report.md");
    export::write_report(
        &p,
        &export::ReportInput {
            aoi: &cfg.bbox,
            before: cfg.before,
            after: cfg.after,
            sensors_used: composites
                .iter()
                .map(|c| c.0.label().to_string())
                .chain((!hotspots.is_empty()).then(|| "NASA FIRMS".to_string()))
                .collect(),
            scenes,
            summary: &result.summary,
            detections: &result.detections,
            warnings: &warnings,
            bytes_downloaded: loader.bytes_fetched(),
        },
    )?;
    files.push(p);

    let p = out.join("run.json");
    let run = json!({
        "meta": meta,
        "summary": result.summary,
        "warnings": warnings,
        "scenes": composites.iter().map(|(s, b, a)| json!({"sensor": format!("{s:?}"), "before": b.scenes, "after": a.scenes})).collect::<Vec<_>>(),
        "bytes_downloaded": loader.bytes_fetched(),
        "params": {
            "z_threshold": cfg.analysis.score.z_threshold,
            "sar_min_db": cfg.analysis.score.sar_min_db,
            "min_area_m2": cfg.analysis.min_area_m2,
            "max_scenes": cfg.composite.max_scenes,
            "min_valid": cfg.composite.min_valid,
            "max_cloud": cfg.max_cloud,
        },
    });
    std::fs::write(&p, serde_json::to_vec_pretty(&run)?)?;
    files.push(p);

    Ok(ScanOutput {
        summary: result.summary,
        files,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap()
    }

    #[test]
    fn validation() {
        let b = BBox::new(2.3, 15.4, 2.5, 15.6).unwrap();
        let ok = ScanConfig::new(
            b,
            (d("2026-01-01"), d("2026-02-01")),
            (d("2026-03-01"), d("2026-04-01")),
            "/tmp/x".into(),
        );
        assert!(ok.validate().is_ok());
        let mut c = ok.clone();
        c.before = (d("2026-01-01"), d("2026-03-15"));
        assert!(c.validate().unwrap_err().to_string().contains("précéder"));
        let mut c = ok.clone();
        c.after = (d("2026-04-01"), d("2026-03-01"));
        assert!(c.validate().is_err());
        let mut c = ok.clone();
        c.bbox = BBox::new(0.0, 10.0, 5.0, 15.0).unwrap();
        assert!(c.validate().unwrap_err().to_string().contains("trop vaste"));
        let mut c = ok.clone();
        c.public_cell_km = 0.1;
        assert!(c.validate().is_err());
        let mut c = ok;
        c.resolution = 0.1;
        assert!(c.validate().is_err());
    }

    #[test]
    fn grille_utm_automatique() {
        let g = analysis_grid(&BBox::new(-1.6, 14.0, -1.5, 14.1).unwrap(), 20.0);
        assert_eq!(
            g.crs,
            Crs::Utm {
                zone: 30,
                north: true
            }
        );
        assert!(g.width > 500 && g.width < 600);
    }
}
