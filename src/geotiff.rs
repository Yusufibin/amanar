//! Lecture GeoTIFF / COG par fenêtre (ne télécharge que les tuiles utiles) et écriture GeoTIFF f32.

use crate::geo::Crs;
use crate::raster::{Grid, Raster, Resampling};
use crate::source::{ByteSource, SourceReader};
use std::io::{Seek, Write};
use std::sync::Arc;
use tiff::decoder::{Decoder, DecodingResult, Limits};
use tiff::encoder::{Compression, DeflateLevel, TiffEncoder, colortype};
use tiff::tags::Tag;

#[derive(Debug, thiserror::Error)]
pub enum GeoTiffError {
    #[error("TIFF : {0}")]
    Tiff(#[from] tiff::TiffError),
    #[error("E/S : {0}")]
    Io(#[from] std::io::Error),
    #[error("géoréférencement manquant ou non supporté : {0}")]
    Georef(String),
    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, GeoTiffError>;

const TAG_PIXEL_SCALE: u16 = 33550;
const TAG_TIEPOINT: u16 = 33922;
const TAG_TRANSFORMATION: u16 = 34264;
const TAG_GEOKEYS: u16 = 34735;
const TAG_GDAL_NODATA: u16 = 42113;

#[derive(Debug, Clone)]
pub struct Level {
    pub ifd: usize,
    pub width: usize,
    pub height: usize,
    pub grid: Grid,
}

#[derive(Debug, Clone)]
pub struct GeoTiffInfo {
    pub levels: Vec<Level>,
    pub samples: usize,
    pub nodata: Option<f64>,
    pub epsg: u32,
}

impl GeoTiffInfo {
    pub fn grid(&self) -> Grid {
        self.levels[0].grid
    }
}

pub struct GeoTiff {
    src: Arc<dyn ByteSource>,
    pub info: GeoTiffInfo,
}

fn limits() -> Limits {
    let mut l = Limits::default();
    l.ifd_value_size = 64 * 1024 * 1024;
    l.decoding_buffer_size = 1024 * 1024 * 1024;
    l.intermediate_buffer_size = 512 * 1024 * 1024;
    l
}

fn decoder(src: &Arc<dyn ByteSource>) -> Result<Decoder<SourceReader>> {
    Ok(Decoder::new(SourceReader::new(src.clone()))?.with_limits(limits()))
}

fn f64_vec(d: &mut Decoder<SourceReader>, tag: u16) -> Result<Option<Vec<f64>>> {
    match d.find_tag(Tag::Unknown(tag))? {
        Some(v) => Ok(Some(v.into_f64_vec()?)),
        None => Ok(None),
    }
}

/// Analyse la GeoKeyDirectory : renvoie (EPSG, PixelIsPoint).
fn parse_geokeys(keys: &[u16]) -> Result<(u32, bool)> {
    if keys.len() < 4 {
        return Err(GeoTiffError::Georef("GeoKeyDirectory tronquée".into()));
    }
    let n = keys[3] as usize;
    let mut model = 0u16;
    let mut projected = 0u16;
    let mut geographic = 0u16;
    let mut pixel_is_point = false;
    for i in 0..n {
        let base = 4 + i * 4;
        if base + 3 >= keys.len() {
            break;
        }
        let (id, loc, val) = (keys[base], keys[base + 1], keys[base + 3]);
        if loc != 0 {
            continue; // valeur stockée ailleurs (doubles / ASCII) — non nécessaire ici
        }
        match id {
            1024 => model = val,
            1025 => pixel_is_point = val == 2,
            2048 => geographic = val,
            3072 => projected = val,
            _ => {}
        }
    }
    let epsg = match (model, projected, geographic) {
        (_, p, _) if p != 0 && p != 32767 => p as u32,
        (2, _, g) if g != 0 && g != 32767 => g as u32,
        (2, _, _) => 4326,
        _ => {
            return Err(GeoTiffError::Georef(format!(
                "CRS introuvable (model={model}, proj={projected}, geo={geographic})"
            )));
        }
    };
    Ok((epsg, pixel_is_point))
}

fn to_f32(res: DecodingResult) -> Vec<f32> {
    match res {
        DecodingResult::U8(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::U16(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::U32(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::U64(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I8(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I16(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I32(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I64(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::F16(v) => v.into_iter().map(f32::from).collect(),
        DecodingResult::F32(v) => v,
        DecodingResult::F64(v) => v.into_iter().map(|x| x as f32).collect(),
    }
}

impl GeoTiff {
    pub fn open(src: Arc<dyn ByteSource>) -> Result<Self> {
        let mut d = decoder(&src)?;
        let (w, h) = d.dimensions()?;
        let samples = d
            .find_tag_unsigned::<u16>(Tag::SamplesPerPixel)?
            .unwrap_or(1) as usize;
        let keys: Vec<u16> = match d.find_tag(Tag::Unknown(TAG_GEOKEYS))? {
            Some(v) => v.into_u16_vec()?,
            None => return Err(GeoTiffError::Georef("pas de GeoKeyDirectory".into())),
        };
        let (epsg, pixel_is_point) = parse_geokeys(&keys)?;
        let crs = Crs::from_epsg(epsg).map_err(|e| GeoTiffError::Georef(e.to_string()))?;
        let (x0, y0, rx, ry) = if let Some(t) = f64_vec(&mut d, TAG_TRANSFORMATION)? {
            if t.len() < 8 || t[1].abs() > 1e-12 || t[4].abs() > 1e-12 {
                return Err(GeoTiffError::Georef(
                    "transformation avec rotation non supportée".into(),
                ));
            }
            (t[3], t[7], t[0], -t[5])
        } else {
            let scale = f64_vec(&mut d, TAG_PIXEL_SCALE)?
                .ok_or_else(|| GeoTiffError::Georef("pas de ModelPixelScale".into()))?;
            let tie = f64_vec(&mut d, TAG_TIEPOINT)?
                .ok_or_else(|| GeoTiffError::Georef("pas de ModelTiepoint".into()))?;
            if scale.len() < 2 || tie.len() < 6 {
                return Err(GeoTiffError::Georef(
                    "tags de géoréférencement tronqués".into(),
                ));
            }
            let x0 = tie[3] - tie[0] * scale[0];
            let y0 = tie[4] + tie[1] * scale[1];
            (x0, y0, scale[0], scale[1])
        };
        if !(rx > 0.0 && ry > 0.0) {
            return Err(GeoTiffError::Georef(format!(
                "résolution invalide ({rx}, {ry})"
            )));
        }
        let (x0, y0) = if pixel_is_point {
            (x0 - rx / 2.0, y0 + ry / 2.0)
        } else {
            (x0, y0)
        };
        let nodata = match d.find_tag(Tag::Unknown(TAG_GDAL_NODATA))? {
            Some(v) => v
                .into_string()
                .ok()
                .and_then(|s| s.trim_matches(char::from(0)).trim().parse::<f64>().ok()),
            None => None,
        };
        let base = Grid::new(crs, x0, y0, rx, ry, w as usize, h as usize);
        let mut levels = vec![Level {
            ifd: 0,
            width: w as usize,
            height: h as usize,
            grid: base,
        }];
        let mut ifd = 0usize;
        while d.more_images() {
            if d.next_image().is_err() {
                break;
            }
            ifd += 1;
            let subfile = d
                .find_tag_unsigned::<u32>(Tag::NewSubfileType)?
                .unwrap_or(0);
            if subfile & 0x4 != 0 {
                continue; // masque de transparence
            }
            let (ow, oh) = d.dimensions()?;
            if ow as usize >= levels.last().unwrap().width {
                continue;
            }
            let fx = w as f64 / ow as f64;
            let fy = h as f64 / oh as f64;
            let grid = Grid::new(crs, x0, y0, rx * fx, ry * fy, ow as usize, oh as usize);
            levels.push(Level {
                ifd,
                width: ow as usize,
                height: oh as usize,
                grid,
            });
        }
        Ok(Self {
            src,
            info: GeoTiffInfo {
                levels,
                samples,
                nodata,
                epsg,
            },
        })
    }

    /// Choisit le niveau (pleine résolution ou aperçu) le plus grossier encore plus fin que `res`.
    pub fn level_for_res(&self, res: f64) -> usize {
        let mut best = 0;
        for (i, l) in self.info.levels.iter().enumerate() {
            if l.grid.res_x <= res * 1.0001 {
                best = i;
            }
        }
        best
    }

    /// Lit une fenêtre pixel d'un niveau ; les pixels nodata deviennent NaN.
    pub fn read_window(
        &self,
        level: usize,
        band: usize,
        col0: usize,
        row0: usize,
        w: usize,
        h: usize,
    ) -> Result<Raster> {
        let lv = self
            .info
            .levels
            .get(level)
            .ok_or_else(|| GeoTiffError::Other(format!("niveau {level} absent")))?
            .clone();
        if band >= self.info.samples {
            return Err(GeoTiffError::Other(format!(
                "bande {band} absente ({} bandes)",
                self.info.samples
            )));
        }
        if col0 + w > lv.width || row0 + h > lv.height || w == 0 || h == 0 {
            return Err(GeoTiffError::Other(format!(
                "fenêtre {col0},{row0} {w}x{h} hors image {}x{}",
                lv.width, lv.height
            )));
        }
        let mut d = decoder(&self.src)?;
        if lv.ifd > 0 {
            d.seek_to_image(lv.ifd)?;
        }
        let planar = d
            .find_tag_unsigned::<u16>(Tag::PlanarConfiguration)?
            .unwrap_or(1)
            == 2;
        let (cw, ch) = d.chunk_dimensions();
        let (cw, ch) = (cw as usize, ch as usize);
        let across = lv.width.div_ceil(cw);
        let down = lv.height.div_ceil(ch);
        let c_first = col0 / cw;
        let c_last = (col0 + w - 1) / cw;
        let r_first = row0 / ch;
        let r_last = (row0 + h - 1) / ch;
        let plane_offset = if planar { band * across * down } else { 0 };
        let spp = if planar { 1 } else { self.info.samples };
        let sample_idx = if planar { 0 } else { band };

        // Préchargement parallèle des tuiles nécessaires.
        let offsets_tag = match d.get_chunk_type() {
            tiff::decoder::ChunkType::Tile => (Tag::TileOffsets, Tag::TileByteCounts),
            tiff::decoder::ChunkType::Strip => (Tag::StripOffsets, Tag::StripByteCounts),
        };
        if let (Some(off), Some(cnt)) = (d.find_tag(offsets_tag.0)?, d.find_tag(offsets_tag.1)?) {
            let off = off.into_u64_vec()?;
            let cnt = cnt.into_u64_vec()?;
            let mut ranges = Vec::new();
            for r in r_first..=r_last {
                for c in c_first..=c_last {
                    let idx = plane_offset + r * across + c;
                    if let (Some(&o), Some(&n)) = (off.get(idx), cnt.get(idx)) {
                        ranges.push((o, n));
                    }
                }
            }
            self.src.prefetch(&ranges);
        }

        let nodata = self.info.nodata.map(|v| v as f32);
        let mut out = vec![f32::NAN; w * h];
        for r in r_first..=r_last {
            for c in c_first..=c_last {
                let idx = (plane_offset + r * across + c) as u32;
                let (dw, dh) = d.chunk_data_dimensions(idx);
                let (dw, dh) = (dw as usize, dh as usize);
                let data = to_f32(d.read_chunk(idx)?);
                let stride = data.len() / dh.max(1);
                let (tx0, ty0) = (c * cw, r * ch);
                let ys = row0.max(ty0)..(row0 + h).min(ty0 + dh);
                let xs = col0.max(tx0)..(col0 + w).min(tx0 + dw);
                for y in ys {
                    let src_row = (y - ty0) * stride;
                    let dst_row = (y - row0) * w;
                    for x in xs.clone() {
                        let v = data[src_row + (x - tx0) * spp + sample_idx];
                        out[dst_row + (x - col0)] = match nodata {
                            Some(nd) if v == nd || (nd.is_nan() && v.is_nan()) => f32::NAN,
                            _ => v,
                        };
                    }
                }
            }
        }
        Ok(Raster::new(lv.grid.window(col0, row0, w, h), out))
    }

    /// Lit la zone couvrant `target` et la ré-échantillonne exactement sur cette grille.
    pub fn read_to_grid(&self, target: &Grid, band: usize, method: Resampling) -> Result<Raster> {
        self.read_to_grid_nodata(target, band, method, None)
    }

    /// Comme `read_to_grid`, avec une valeur nodata supplémentaire (ex. déclarée dans le STAC)
    /// masquée **avant** ré-échantillonnage.
    pub fn read_to_grid_nodata(
        &self,
        target: &Grid,
        band: usize,
        method: Resampling,
        nodata: Option<f64>,
    ) -> Result<Raster> {
        let level = self.level_for_res(target.res_x.min(target.res_y));
        let lv = &self.info.levels[level];
        let Some((c0, r0, w, h)) = lv.grid.covering_window(target, 2) else {
            return Ok(Raster::filled(*target, f32::NAN));
        };
        let mut win = self.read_window(level, band, c0, r0, w, h)?;
        if let Some(nd) = nodata.filter(|v| v.is_finite()) {
            let nd = nd as f32;
            for v in win.data.iter_mut() {
                if *v == nd {
                    *v = f32::NAN;
                }
            }
        }
        Ok(win.resample(target, method))
    }
}

/// Écrit un raster f32 en GeoTIFF compressé (deflate), lisible par QGIS/GDAL.
pub fn write_geotiff<W: Write + Seek>(w: W, r: &Raster) -> Result<()> {
    let mut enc =
        TiffEncoder::new(w)?.with_compression(Compression::Deflate(DeflateLevel::Balanced));
    let g = &r.grid;
    let mut img = enc.new_image::<colortype::Gray32Float>(g.width as u32, g.height as u32)?;
    let model_type: u16 = if g.crs.is_geographic() { 2 } else { 1 };
    let mut keys: Vec<u16> = vec![1, 1, 0, 0];
    keys.extend_from_slice(&[1024, 0, 1, model_type]);
    keys.extend_from_slice(&[1025, 0, 1, 1]);
    if g.crs.is_geographic() {
        keys.extend_from_slice(&[2048, 0, 1, 4326]);
    } else {
        keys.extend_from_slice(&[3072, 0, 1, g.crs.epsg() as u16]);
    }
    keys[3] = ((keys.len() - 4) / 4) as u16;
    img.encoder()
        .write_tag(Tag::Unknown(TAG_GEOKEYS), &keys[..])?;
    img.encoder()
        .write_tag(Tag::Unknown(TAG_PIXEL_SCALE), &[g.res_x, g.res_y, 0.0][..])?;
    img.encoder().write_tag(
        Tag::Unknown(TAG_TIEPOINT),
        &[0.0, 0.0, 0.0, g.x0, g.y0, 0.0][..],
    )?;
    img.encoder()
        .write_tag(Tag::Unknown(TAG_GDAL_NODATA), "nan")?;
    let rows = (65536 / g.width.max(1)).clamp(1, g.height.max(1)) as u32;
    img.rows_per_strip(rows)?;
    img.write_data(&r.data)?;
    Ok(())
}

pub fn write_geotiff_file(path: &std::path::Path, r: &Raster) -> Result<()> {
    let f = std::fs::File::create(path)?;
    write_geotiff(std::io::BufWriter::new(f), r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::MemSource;
    use std::io::Cursor;

    fn utm() -> Crs {
        Crs::Utm {
            zone: 31,
            north: true,
        }
    }

    fn sample_raster(w: usize, h: usize) -> Raster {
        let g = Grid::new(utm(), 399_960.0, 1_800_000.0, 10.0, 10.0, w, h);
        let data = (0..w * h)
            .map(|i| {
                if i % 97 == 13 {
                    f32::NAN
                } else {
                    (i as f32) * 0.5 - 7.0
                }
            })
            .collect();
        Raster::new(g, data)
    }

    fn roundtrip_bytes(r: &Raster) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        write_geotiff(&mut buf, r).unwrap();
        buf.into_inner()
    }

    #[test]
    fn ecriture_lecture_aller_retour() {
        let r = sample_raster(137, 59);
        let bytes = roundtrip_bytes(&r);
        let gt = GeoTiff::open(Arc::new(MemSource::new(bytes, "mem"))).unwrap();
        assert_eq!(gt.info.epsg, 32631);
        assert!(gt.info.grid().approx_eq(&r.grid));
        assert!(gt.info.nodata.unwrap().is_nan());
        let back = gt.read_window(0, 0, 0, 0, 137, 59).unwrap();
        for (a, b) in r.data.iter().zip(&back.data) {
            assert!((a.is_nan() && b.is_nan()) || a == b);
        }
    }

    #[test]
    fn lecture_fenetre_a_cheval_sur_plusieurs_bandes_de_donnees() {
        let r = sample_raster(300, 400); // rows_per_strip = 218 → 2 strips
        let gt = GeoTiff::open(Arc::new(MemSource::new(roundtrip_bytes(&r), "mem"))).unwrap();
        let win = gt.read_window(0, 0, 50, 200, 30, 40).unwrap();
        assert_eq!(win.grid.center(0, 0), r.grid.center(50, 200));
        for y in 0..40 {
            for x in 0..30 {
                let (a, b) = (r.get(50 + x, 200 + y), win.get(x, y));
                assert!((a.is_nan() && b.is_nan()) || a == b);
            }
        }
        assert!(gt.read_window(0, 0, 290, 0, 20, 5).is_err());
        assert!(gt.read_window(0, 1, 0, 0, 2, 2).is_err());
        assert!(gt.read_window(3, 0, 0, 0, 2, 2).is_err());
    }

    #[test]
    fn lecture_vers_grille_cible() {
        let r = sample_raster(200, 200);
        let gt = GeoTiff::open(Arc::new(MemSource::new(roundtrip_bytes(&r), "mem"))).unwrap();
        let target = r.grid.window(20, 30, 10, 10);
        let out = gt.read_to_grid(&target, 0, Resampling::Nearest).unwrap();
        let expected = r.crop(20, 30, 10, 10);
        assert!(out.grid.approx_eq(&expected.grid));
        for (a, b) in expected.data.iter().zip(&out.data) {
            assert!((a.is_nan() && b.is_nan()) || a == b, "{a} vs {b}");
        }
        let nd = gt
            .read_to_grid_nodata(
                &target,
                0,
                Resampling::Nearest,
                Some(expected.data[0] as f64),
            )
            .unwrap();
        assert!(nd.data[0].is_nan() && nd.data[1] == expected.data[1]);
        let far = Grid::new(utm(), 0.0, 0.0, 10.0, 10.0, 5, 5);
        assert_eq!(
            gt.read_to_grid(&far, 0, Resampling::Nearest)
                .unwrap()
                .valid_count(),
            0
        );
    }

    #[test]
    fn geokeys() {
        assert_eq!(
            parse_geokeys(&[1, 1, 0, 2, 1024, 0, 1, 1, 3072, 0, 1, 32631]).unwrap(),
            (32631, false)
        );
        assert_eq!(
            parse_geokeys(&[1, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326]).unwrap(),
            (4326, false)
        );
        assert_eq!(
            parse_geokeys(&[1, 1, 0, 2, 1024, 0, 1, 2, 1025, 0, 1, 2]).unwrap(),
            (4326, true)
        );
        assert!(parse_geokeys(&[1, 1, 0]).is_err());
        assert!(parse_geokeys(&[1, 1, 0, 1, 1024, 0, 1, 1]).is_err());
        // nombre de clés annoncé > réel : pas de panique
        assert!(parse_geokeys(&[1, 1, 0, 9, 1024, 0, 1, 1, 3072, 0, 1, 32631]).is_ok());
    }

    #[test]
    fn fichier_non_tiff() {
        assert!(GeoTiff::open(Arc::new(MemSource::new(b"pas un tiff".to_vec(), "x"))).is_err());
        assert!(GeoTiff::open(Arc::new(MemSource::new(vec![], "x"))).is_err());
    }

    #[test]
    fn tiff_sans_georef() {
        let mut buf = Cursor::new(Vec::new());
        let mut enc = TiffEncoder::new(&mut buf).unwrap();
        enc.write_image::<colortype::Gray8>(4, 4, &[0u8; 16])
            .unwrap();
        let err = GeoTiff::open(Arc::new(MemSource::new(buf.into_inner(), "x")))
            .err()
            .unwrap();
        assert!(matches!(err, GeoTiffError::Georef(_)), "{err}");
    }
}
