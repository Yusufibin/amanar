//! Indices spectraux et masques qualité (Sentinel-2 SCL, Landsat QA_PIXEL).

use crate::raster::Raster;

/// Différence normalisée (a - b) / (a + b), NaN si dénominateur nul.
pub fn normalized_difference(a: &Raster, b: &Raster) -> Raster {
    a.zip_map(b, |x, y| {
        let s = x + y;
        if s.abs() < 1e-6 || !s.is_finite() {
            f32::NAN
        } else {
            ((x - y) / s).clamp(-1.0, 1.0)
        }
    })
}

/// NDVI = (NIR - Rouge) / (NIR + Rouge) : la végétation baisse quand on défriche un site.
pub fn ndvi(red: &Raster, nir: &Raster) -> Raster {
    normalized_difference(nir, red)
}

/// NBR = (NIR - SWIR2) / (NIR + SWIR2) : cicatrices de feu.
pub fn nbr(nir: &Raster, swir2: &Raster) -> Raster {
    normalized_difference(nir, swir2)
}

/// Bare Soil Index = ((SWIR1 + Rouge) - (NIR + Bleu)) / ((SWIR1 + Rouge) + (NIR + Bleu)).
pub fn bsi(blue: &Raster, red: &Raster, nir: &Raster, swir1: &Raster) -> Raster {
    let a = swir1.zip_map(red, |s, r| s + r);
    let b = nir.zip_map(blue, |n, bl| n + bl);
    normalized_difference(&a, &b)
}

/// Brillance moyenne (albédo approximatif) de plusieurs bandes.
pub fn brightness(bands: &[&Raster]) -> Raster {
    assert!(!bands.is_empty());
    let mut out = bands[0].clone();
    for (i, v) in out.data.iter_mut().enumerate() {
        let mut s = 0.0f32;
        for b in bands {
            s += b.data[i];
        }
        *v = s / bands.len() as f32;
    }
    out
}

/// Classes SCL Sentinel-2 L2A conservées : 4 végétation, 5 sol nu, 6 eau, 7 non classé.
/// Exclues : 0 nodata, 1 saturé, 2 ombre topographique/sombre, 3 ombre de nuage,
/// 8/9 nuages, 10 cirrus, 11 neige.
pub fn scl_valid(scl: f32) -> bool {
    scl.is_finite() && matches!(scl.round() as i32, 4..=7)
}

pub fn scl_mask(scl: &Raster) -> Vec<bool> {
    scl.data.iter().map(|&v| scl_valid(v)).collect()
}

/// QA_PIXEL Landsat C2 : bits 1 dilaté, 2 cirrus, 3 nuage, 4 ombre ; bit 0 = remplissage.
pub fn landsat_qa_valid(qa: f32) -> bool {
    if !qa.is_finite() {
        return false;
    }
    let q = qa as u32;
    q & 0b1_1111 == 0
}

pub fn landsat_qa_mask(qa: &Raster) -> Vec<bool> {
    qa.data.iter().map(|&v| landsat_qa_valid(v)).collect()
}

/// Conversion puissance linéaire → décibels.
pub fn to_db(r: &Raster) -> Raster {
    r.map(|v| {
        if v > 0.0 && v.is_finite() {
            10.0 * v.log10()
        } else {
            f32::NAN
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::Crs;
    use crate::raster::Grid;

    fn r(vals: &[f32]) -> Raster {
        Raster::new(
            Grid::new(Crs::Wgs84, 0.0, 0.0, 1.0, 1.0, vals.len(), 1),
            vals.to_vec(),
        )
    }

    #[test]
    fn ndvi_valeurs() {
        let red = r(&[0.1, 0.3, 0.0, f32::NAN]);
        let nir = r(&[0.5, 0.3, 0.0, 0.2]);
        let n = ndvi(&red, &nir);
        assert!((n.data[0] - 0.666_666_7).abs() < 1e-6);
        assert_eq!(n.data[1], 0.0);
        assert!(n.data[2].is_nan());
        assert!(n.data[3].is_nan());
    }

    #[test]
    fn bsi_sol_nu_positif() {
        // Sable du Sahel : SWIR et rouge élevés, NIR modéré, bleu faible.
        let b = bsi(&r(&[0.08]), &r(&[0.30]), &r(&[0.35]), &r(&[0.45]));
        assert!(b.data[0] > 0.1, "{}", b.data[0]);
        // Végétation : NIR fort.
        let v = bsi(&r(&[0.03]), &r(&[0.04]), &r(&[0.45]), &r(&[0.15]));
        assert!(v.data[0] < 0.0);
    }

    #[test]
    fn masques_qualite() {
        let valid: Vec<bool> = (0..12).map(|c| scl_valid(c as f32)).collect();
        assert_eq!(
            valid,
            vec![
                false, false, false, false, true, true, true, true, false, false, false, false
            ]
        );
        assert!(!scl_valid(f32::NAN));
        assert!(landsat_qa_valid(21824.0)); // clair, terre (valeur QA typique)
        assert!(!landsat_qa_valid(22280.0)); // nuage (bit 3)
        assert!(!landsat_qa_valid(1.0)); // remplissage
        assert_eq!(scl_mask(&r(&[4.0, 9.0])), vec![true, false]);
        assert_eq!(landsat_qa_mask(&r(&[21824.0, 1.0])), vec![true, false]);
    }

    #[test]
    fn decibels() {
        let d = to_db(&r(&[1.0, 0.1, 0.0, -1.0]));
        assert_eq!(d.data[0], 0.0);
        assert!((d.data[1] + 10.0).abs() < 1e-5);
        assert!(d.data[2].is_nan() && d.data[3].is_nan());
    }

    #[test]
    fn brillance_et_nbr() {
        let b = brightness(&[&r(&[1.0]), &r(&[3.0])]);
        assert_eq!(b.data[0], 2.0);
        let n = nbr(&r(&[0.4]), &r(&[0.2]));
        assert!((n.data[0] - 1.0 / 3.0).abs() < 1e-6);
    }
}
