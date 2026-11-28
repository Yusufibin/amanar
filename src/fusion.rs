//! Fusion multi-capteurs : classement des anomalies, score de confiance, mises en garde.
//!
//! Principe : un pixel qui change n'est pas un « camp armé ». Le logiciel produit des **anomalies à
//! vérifier**, avec les preuves de chaque capteur et les explications alternatives plausibles.

use crate::acled::AcledContext;
use crate::geo::LonLat;
use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "type", content = "coordinates")]
pub enum Geometry {
    Polygon(Vec<LonLat>),
    LineString(Vec<LonLat>),
    Point(LonLat),
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum DetectionKind {
    /// Forte hausse de rétrodiffusion SAR sur une zone compacte (toits métalliques, véhicules, abris).
    NewStructure,
    /// Surface nouvellement brillante en optique (bâches, tentes, sol damé).
    BrightSurface,
    /// Perte de végétation + éclaircissement (défrichement, aménagement).
    Clearing,
    /// Changement allongé (segment de route/piste, tranchée, enclos).
    LinearFeature,
    /// Piste absente de l'image antérieure.
    NewTrack,
    /// Points chauds répétés, nocturnes, peu intenses.
    ThermalPersistent,
    /// Autre groupe de points chauds (feux de brousse probables).
    ThermalOther,
    /// Changement de surface non qualifié.
    SurfaceChange,
    /// Reverdissement (saisonnier probable) — faible priorité.
    SeasonalChange,
}

impl DetectionKind {
    pub fn label_fr(&self) -> &'static str {
        match self {
            DetectionKind::NewStructure => "Nouvelle structure (SAR)",
            DetectionKind::BrightSurface => "Nouvelle surface claire",
            DetectionKind::Clearing => "Défrichement / aménagement",
            DetectionKind::LinearFeature => "Changement linéaire",
            DetectionKind::NewTrack => "Nouvelle piste",
            DetectionKind::ThermalPersistent => "Activité thermique persistante",
            DetectionKind::ThermalOther => "Points chauds (feux probables)",
            DetectionKind::SurfaceChange => "Changement de surface",
            DetectionKind::SeasonalChange => "Dynamique végétale / agricole probable",
        }
    }

    /// Explications alternatives à examiner systématiquement.
    pub fn caveats(&self) -> Vec<&'static str> {
        let mut v = match self {
            DetectionKind::NewStructure => vec![
                "habitat ou campement civil, marché, forage, enclos métallique",
                "véhicules ou engins de chantier stationnés temporairement",
                "artefact SAR (sol humide après pluie, géométrie d'orbite)",
            ],
            DetectionKind::BrightSurface => vec![
                "campement pastoral (transhumance), camp de déplacés ou de réfugiés",
                "site d'orpaillage artisanal",
                "sol remanié par le vent, dépôt sableux, sel",
            ],
            DetectionKind::Clearing => vec![
                "défriche agricole, coupe de bois, brûlis",
                "chantier civil (route, école, forage)",
            ],
            DetectionKind::LinearFeature | DetectionKind::NewTrack => vec![
                "piste pastorale, route commerciale ou piste de chantier",
                "lit d'oued, dune ou trace d'écoulement",
            ],
            DetectionKind::ThermalPersistent => vec![
                "foyers domestiques d'un village ou campement civil",
                "orpaillage (fours), charbonnières, torchère",
            ],
            DetectionKind::ThermalOther => {
                vec!["feux de brousse ou brûlis agricoles (fréquents en saison sèche)"]
            }
            DetectionKind::SurfaceChange => vec![
                "variation d'humidité, d'éclairement ou de phénologie",
                "artefact de recalage ou de nuage résiduel",
            ],
            DetectionKind::SeasonalChange => {
                vec!["reverdissement de saison des pluies, cultures irriguées, récoltes"]
            }
        };
        v.push("aucune attribution à un acteur n'est possible depuis l'imagerie seule : vérification humaine indispensable");
        v
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Faible,
    Moyenne,
    Elevee,
}

impl Confidence {
    pub fn label(&self) -> &'static str {
        match self {
            Confidence::Faible => "faible",
            Confidence::Moyenne => "moyenne",
            Confidence::Elevee => "élevée",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Evidence {
    pub optical_z: Option<f64>,
    pub dndvi: Option<f64>,
    pub dbrightness: Option<f64>,
    pub sar_db: Option<f64>,
    pub sar_z: Option<f64>,
    pub lst_delta_k: Option<f64>,
    pub lst_z: Option<f64>,
    pub thermal_cluster: Option<usize>,
    pub thermal_persistence: Option<f64>,
    pub thermal_distance_m: Option<f64>,
    pub new_track_distance_m: Option<f64>,
    pub elongation: Option<f64>,
    /// NDVI maximal (avant/après) sur la zone : > 0.35 = cultures / végétation dense.
    pub ndvi_max: Option<f64>,
    pub acled: Option<AcledContext>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Detection {
    pub id: String,
    pub kind: DetectionKind,
    pub geometry: Geometry,
    pub centroid: LonLat,
    pub area_m2: Option<f64>,
    pub length_m: Option<f64>,
    pub score: f64,
    pub confidence: Confidence,
    /// Capteurs apportant une preuve indépendante.
    pub sensors: Vec<String>,
    pub evidence: Evidence,
    pub caveats: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct ScoreParams {
    pub z_threshold: f64,
    pub sar_min_db: f64,
    pub camp_min_m2: f64,
    pub camp_max_m2: f64,
}

impl Default for ScoreParams {
    fn default() -> Self {
        Self {
            z_threshold: 4.0,
            sar_min_db: 3.0,
            camp_min_m2: 400.0,
            camp_max_m2: 250_000.0,
        }
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn fin(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite())
}

/// Qualifie une région de changement à partir de ses preuves.
pub fn classify_region(ev: &Evidence, p: &ScoreParams) -> DetectionKind {
    let opt = fin(ev.optical_z).unwrap_or(0.0) >= p.z_threshold;
    let sar = fin(ev.sar_z).unwrap_or(0.0) >= p.z_threshold
        && fin(ev.sar_db).unwrap_or(0.0) >= p.sar_min_db;
    let dndvi = fin(ev.dndvi).unwrap_or(0.0);
    let dbright = fin(ev.dbrightness).unwrap_or(0.0);
    let elong = fin(ev.elongation).unwrap_or(1.0);
    let vegetated = fin(ev.ndvi_max).unwrap_or(0.0) > 0.35;
    if (dndvi > 0.08 || vegetated) && !sar {
        return DetectionKind::SeasonalChange;
    }
    if elong > 6.0 {
        return DetectionKind::LinearFeature;
    }
    if sar {
        return DetectionKind::NewStructure;
    }
    if opt && dndvi < -0.05 && dbright > 0.0 {
        return DetectionKind::Clearing;
    }
    if opt && dbright > 0.02 {
        return DetectionKind::BrightSurface;
    }
    DetectionKind::SurfaceChange
}

/// Score (0..1) par « OU bruité » des preuves, pondéré par la plausibilité de la taille.
/// Renvoie (score, capteurs ayant contribué).
pub fn score(
    kind: DetectionKind,
    ev: &Evidence,
    area_m2: Option<f64>,
    p: &ScoreParams,
) -> (f64, Vec<String>) {
    let k = p.z_threshold;
    let mut parts: Vec<(f64, f64, &str)> = Vec::new();
    if let Some(z) = fin(ev.optical_z) {
        parts.push((0.55, sigmoid((z - k) / 1.5), "optique"));
    }
    if let (Some(z), Some(db)) = (fin(ev.sar_z), fin(ev.sar_db)) {
        let e = sigmoid((z - k) / 1.5) * sigmoid((db - p.sar_min_db) / 1.0);
        parts.push((0.6, e, "sar"));
    }
    if let Some(pers) = fin(ev.thermal_persistence) {
        let d = fin(ev.thermal_distance_m).unwrap_or(0.0);
        // Pixel VIIRS ≈ 375 m : au-delà d'environ 2 pixels la co-localisation n'est plus crédible.
        let prox = (1.0 - d / 1000.0).clamp(0.0, 1.0);
        parts.push((0.4, pers * prox, "thermique_firms"));
    }
    if let Some(z) = fin(ev.lst_z) {
        parts.push((0.25, sigmoid((z - 3.0) / 1.0), "thermique_landsat"));
    }
    if let Some(d) = fin(ev.new_track_distance_m) {
        parts.push((0.25, (1.0 - d / 1000.0).clamp(0.0, 1.0), "pistes"));
    }
    if let Some(a) = &ev.acled
        && a.events_nearby > 0
    {
        // Contexte seulement : poids faible, jamais suffisant seul.
        parts.push((
            0.1,
            (a.events_nearby as f64 / 5.0).min(1.0),
            "contexte_acled",
        ));
    }
    let mut not = 1.0;
    let mut sensors = Vec::new();
    for (w, e, name) in &parts {
        not *= 1.0 - w * e;
        // ACLED (contexte) et pistes (dérivées de la même image optique) ne sont pas des capteurs indépendants.
        if *e >= 0.5 && *name != "contexte_acled" && *name != "pistes" {
            sensors.push(name.to_string());
        }
    }
    let mut s = 1.0 - not;
    if let Some(a) = area_m2 {
        let size = if a < p.camp_min_m2 {
            (a / p.camp_min_m2).max(0.1)
        } else if a > p.camp_max_m2 {
            (p.camp_max_m2 / a).sqrt().max(0.2)
        } else {
            1.0
        };
        s *= size;
    }
    s *= match kind {
        DetectionKind::SeasonalChange => 0.3,
        DetectionKind::ThermalOther => 0.4,
        DetectionKind::SurfaceChange => 0.7,
        _ => 1.0,
    };
    (s.clamp(0.0, 1.0), sensors)
}

/// « Élevée » exige au moins deux capteurs indépendants concordants.
pub fn confidence(score: f64, n_sensors: usize) -> Confidence {
    if score >= 0.6 && n_sensors >= 2 {
        Confidence::Elevee
    } else if score >= 0.45 {
        Confidence::Moyenne
    } else {
        Confidence::Faible
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p() -> ScoreParams {
        ScoreParams::default()
    }

    #[test]
    fn classification() {
        let mut e = Evidence {
            sar_z: Some(8.0),
            sar_db: Some(6.0),
            elongation: Some(1.5),
            ..Default::default()
        };
        assert_eq!(classify_region(&e, &p()), DetectionKind::NewStructure);
        e = Evidence {
            optical_z: Some(6.0),
            dndvi: Some(-0.15),
            dbrightness: Some(0.05),
            ..Default::default()
        };
        assert_eq!(classify_region(&e, &p()), DetectionKind::Clearing);
        e = Evidence {
            optical_z: Some(6.0),
            dndvi: Some(0.0),
            dbrightness: Some(0.05),
            ..Default::default()
        };
        assert_eq!(classify_region(&e, &p()), DetectionKind::BrightSurface);
        e = Evidence {
            optical_z: Some(6.0),
            dndvi: Some(0.2),
            ..Default::default()
        };
        assert_eq!(classify_region(&e, &p()), DetectionKind::SeasonalChange);
        e = Evidence {
            optical_z: Some(6.0),
            elongation: Some(12.0),
            ..Default::default()
        };
        assert_eq!(classify_region(&e, &p()), DetectionKind::LinearFeature);
        e = Evidence {
            optical_z: Some(6.0),
            dndvi: Some(-0.2),
            dbrightness: Some(0.05),
            ndvi_max: Some(0.6),
            ..Default::default()
        };
        assert_eq!(
            classify_region(&e, &p()),
            DetectionKind::SeasonalChange,
            "rizière récoltée"
        );
        e = Evidence {
            optical_z: Some(4.5),
            dbrightness: Some(-0.05),
            ..Default::default()
        };
        assert_eq!(classify_region(&e, &p()), DetectionKind::SurfaceChange);
        // NaN ne fait pas paniquer
        e = Evidence {
            optical_z: Some(f64::NAN),
            sar_z: Some(f64::NAN),
            ..Default::default()
        };
        assert_eq!(classify_region(&e, &p()), DetectionKind::SurfaceChange);
    }

    #[test]
    fn score_monotone_et_corroboration() {
        let opt_only = Evidence {
            optical_z: Some(8.0),
            ..Default::default()
        };
        let both = Evidence {
            optical_z: Some(8.0),
            sar_z: Some(8.0),
            sar_db: Some(6.0),
            ..Default::default()
        };
        let (s1, c1) = score(DetectionKind::BrightSurface, &opt_only, Some(5000.0), &p());
        let (s2, c2) = score(DetectionKind::BrightSurface, &both, Some(5000.0), &p());
        assert!(s2 > s1);
        assert_eq!(c1, vec!["optique"]);
        assert_eq!(c2, vec!["optique", "sar"]);
        assert_eq!(confidence(s1, c1.len()), Confidence::Moyenne);
        assert_eq!(confidence(s2, c2.len()), Confidence::Elevee);
        // taille aberrante pénalisée
        let (s_big, _) = score(
            DetectionKind::BrightSurface,
            &both,
            Some(50_000_000.0),
            &p(),
        );
        let (s_tiny, _) = score(DetectionKind::BrightSurface, &both, Some(50.0), &p());
        assert!(s_big < s2 && s_tiny < s2);
        // aucune preuve → 0
        assert_eq!(
            score(
                DetectionKind::SurfaceChange,
                &Evidence::default(),
                None,
                &p()
            )
            .0,
            0.0
        );
    }

    #[test]
    fn acled_seul_ne_suffit_jamais() {
        let ev = Evidence {
            acled: Some(AcledContext {
                events_nearby: 50,
                nearest_km: Some(0.1),
                fatalities: 100,
                event_types: vec![],
            }),
            ..Default::default()
        };
        let (s, sensors) = score(DetectionKind::SurfaceChange, &ev, Some(5000.0), &p());
        assert!(s < 0.1, "{s}");
        assert!(sensors.is_empty());
        assert_eq!(confidence(s, 0), Confidence::Faible);
    }

    #[test]
    fn score_borne_proptest_like() {
        for oz in [-50.0, 0.0, 4.0, 100.0, f64::INFINITY] {
            for sz in [-50.0, 0.0, 4.0, 100.0] {
                let ev = Evidence {
                    optical_z: Some(oz),
                    sar_z: Some(sz),
                    sar_db: Some(sz),
                    thermal_persistence: Some(1.0),
                    lst_z: Some(sz),
                    new_track_distance_m: Some(0.0),
                    ..Default::default()
                };
                let (s, _) = score(DetectionKind::NewStructure, &ev, Some(1000.0), &p());
                assert!((0.0..=1.0).contains(&s), "{s}");
            }
        }
    }

    #[test]
    fn mises_en_garde_toujours_presentes() {
        for k in [
            DetectionKind::NewStructure,
            DetectionKind::ThermalPersistent,
            DetectionKind::NewTrack,
            DetectionKind::SeasonalChange,
        ] {
            let c = k.caveats();
            assert!(c.last().unwrap().contains("vérification humaine"));
            assert!(!k.label_fr().is_empty());
        }
        assert_eq!(Confidence::Elevee.label(), "élevée");
    }
}
