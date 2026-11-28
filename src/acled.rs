//! Contexte ACLED : import d'un export CSV et recherche d'événements à proximité.
//!
//! L'API ACLED requiert un compte (OAuth) ; on travaille sur un export CSV fourni par l'utilisateur.
//! Ces événements servent de **contexte** : ils n'attribuent jamais une détection à un acteur.

use crate::geo::{LonLat, haversine_m};
use chrono::NaiveDate;
use serde::Serialize;

#[derive(Debug, thiserror::Error)]
pub enum AcledError {
    #[error("CSV ACLED invalide : {0}")]
    Csv(String),
    #[error("E/S : {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct AcledEvent {
    pub id: String,
    pub date: NaiveDate,
    pub pos: LonLat,
    pub event_type: String,
    pub sub_event_type: String,
    pub actor1: String,
    pub actor2: String,
    pub fatalities: u32,
    pub location: String,
    /// 1 = coordonnées précises, 2 = proche, 3 = chef-lieu administratif.
    pub geo_precision: u8,
}

fn parse_date(s: &str) -> Option<NaiveDate> {
    let s = s.trim();
    for fmt in ["%Y-%m-%d", "%d %B %Y", "%d-%B-%Y", "%d/%m/%Y", "%m/%d/%Y"] {
        if let Ok(d) = NaiveDate::parse_from_str(s, fmt) {
            return Some(d);
        }
    }
    None
}

pub fn parse_acled_csv(text: &str) -> Result<Vec<AcledEvent>, AcledError> {
    let mut rdr = csv::ReaderBuilder::new()
        .flexible(true)
        .trim(csv::Trim::All)
        .from_reader(text.as_bytes());
    let headers = rdr
        .headers()
        .map_err(|e| AcledError::Csv(e.to_string()))?
        .clone();
    let col = |n: &str| headers.iter().position(|h| h.eq_ignore_ascii_case(n));
    let (Some(ilat), Some(ilon), Some(idate)) =
        (col("latitude"), col("longitude"), col("event_date"))
    else {
        return Err(AcledError::Csv(
            "colonnes latitude/longitude/event_date requises".into(),
        ));
    };
    let (iid, ity, isub, ia1, ia2, ifat, iloc, iprec) = (
        col("event_id_cnty"),
        col("event_type"),
        col("sub_event_type"),
        col("actor1"),
        col("actor2"),
        col("fatalities"),
        col("location"),
        col("geo_precision"),
    );
    let mut out = Vec::new();
    for rec in rdr.records() {
        let rec = rec.map_err(|e| AcledError::Csv(e.to_string()))?;
        let get = |i: Option<usize>| i.and_then(|i| rec.get(i)).unwrap_or("").to_string();
        let (Ok(lat), Ok(lon)) = (
            get(Some(ilat)).parse::<f64>(),
            get(Some(ilon)).parse::<f64>(),
        ) else {
            continue;
        };
        let Some(date) = parse_date(&get(Some(idate))) else {
            continue;
        };
        out.push(AcledEvent {
            id: get(iid),
            date,
            pos: LonLat::new(lon, lat),
            event_type: get(ity),
            sub_event_type: get(isub),
            actor1: get(ia1),
            actor2: get(ia2),
            fatalities: get(ifat).parse().unwrap_or(0),
            location: get(iloc),
            geo_precision: get(iprec).parse().unwrap_or(0),
        });
    }
    Ok(out)
}

pub fn load_acled(path: &std::path::Path) -> Result<Vec<AcledEvent>, AcledError> {
    parse_acled_csv(&std::fs::read_to_string(path)?)
}

#[derive(Debug, Clone, Serialize)]
pub struct AcledContext {
    pub events_nearby: usize,
    pub nearest_km: Option<f64>,
    pub fatalities: u32,
    pub event_types: Vec<String>,
}

/// Événements à moins de `radius_km` et dans la fenêtre [start, end].
pub fn context_near(
    events: &[AcledEvent],
    p: LonLat,
    radius_km: f64,
    start: NaiveDate,
    end: NaiveDate,
) -> AcledContext {
    let mut nearest: Option<f64> = None;
    let mut n = 0;
    let mut fat = 0;
    let mut types: Vec<String> = Vec::new();
    for e in events {
        if e.date < start || e.date > end {
            continue;
        }
        let d = haversine_m(p, e.pos) / 1000.0;
        if d <= radius_km {
            n += 1;
            fat += e.fatalities;
            nearest = Some(nearest.map_or(d, |x: f64| x.min(d)));
            if !types.contains(&e.event_type) {
                types.push(e.event_type.clone());
            }
        }
    }
    types.sort();
    AcledContext {
        events_nearby: n,
        nearest_km: nearest,
        fatalities: fat,
        event_types: types,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CSV: &str = "event_id_cnty,event_date,year,event_type,sub_event_type,actor1,actor2,location,latitude,longitude,geo_precision,fatalities
MLI1,2026-02-10,2026,Battles,Armed clash,Groupe A,Groupe B,Menaka,15.918,2.402,1,3
MLI2,12 February 2026,2026,Violence against civilians,Attack,Groupe A,Civilians,Anderamboukane,15.42,3.03,2,1
MLI3,2026-05-01,2026,Battles,Armed clash,X,Y,Loin,10.0,-5.0,1,0
BAD,pas une date,2026,Battles,x,x,x,x,15,2,1,0
";

    #[test]
    fn analyse() {
        let ev = parse_acled_csv(CSV).unwrap();
        assert_eq!(ev.len(), 3);
        assert_eq!(ev[1].date.to_string(), "2026-02-12");
        assert_eq!(ev[0].fatalities, 3);
        assert_eq!(ev[0].geo_precision, 1);
        assert!(parse_acled_csv("a,b\n1,2").is_err());
    }

    #[test]
    fn contexte_spatio_temporel() {
        let ev = parse_acled_csv(CSV).unwrap();
        let d = |s: &str| NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap();
        let c = context_near(
            &ev,
            LonLat::new(2.40, 15.90),
            100.0,
            d("2026-01-01"),
            d("2026-03-31"),
        );
        assert_eq!(c.events_nearby, 2);
        assert!((c.nearest_km.unwrap() - 2.0).abs() < 0.2);
        assert_eq!(c.fatalities, 4);
        assert_eq!(
            c.event_types,
            vec![
                "Battles".to_string(),
                "Violence against civilians".to_string()
            ]
        );
        let c = context_near(
            &ev,
            LonLat::new(2.40, 15.90),
            100.0,
            d("2026-03-01"),
            d("2026-03-31"),
        );
        assert_eq!(c.events_nearby, 0);
        assert!(c.nearest_km.is_none());
    }
}
