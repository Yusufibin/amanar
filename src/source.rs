//! Sources d'octets à accès aléatoire : fichier local, mémoire, HTTP Range (lecture COG partielle).

use crate::http::HttpClient;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub trait ByteSource: Send + Sync {
    fn len(&self) -> u64;
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()>;
    /// Indique des plages (offset, longueur) qui seront lues ; permet le téléchargement parallèle.
    fn prefetch(&self, _ranges: &[(u64, u64)]) {}
    fn describe(&self) -> String;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct MemSource {
    data: Vec<u8>,
    name: String,
}

impl MemSource {
    pub fn new(data: Vec<u8>, name: impl Into<String>) -> Self {
        Self {
            data,
            name: name.into(),
        }
    }
}

impl ByteSource for MemSource {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "débordement"))?;
        if end > self.data.len() as u64 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "lecture au-delà de la fin",
            ));
        }
        buf.copy_from_slice(&self.data[offset as usize..end as usize]);
        Ok(())
    }
    fn describe(&self) -> String {
        self.name.clone()
    }
}

pub struct FileSource {
    file: std::fs::File,
    len: u64,
    path: PathBuf,
}

impl FileSource {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self {
            file,
            len,
            path: path.to_path_buf(),
        })
    }
}

impl ByteSource for FileSource {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(buf, offset)
        }
        #[cfg(not(unix))]
        {
            let mut f = self.file.try_clone()?;
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(buf)
        }
    }
    fn describe(&self) -> String {
        self.path.display().to_string()
    }
}

/// Source HTTP par blocs avec cache mémoire et cache disque optionnel.
pub struct HttpSource {
    client: Arc<HttpClient>,
    url: String,
    cache_key: String,
    len: u64,
    block: u64,
    blocks: Mutex<HashMap<u64, Arc<Vec<u8>>>>,
    disk_cache: Option<PathBuf>,
    pub bytes_fetched: AtomicU64,
    pub requests: AtomicU64,
}

const MAX_CACHED_BLOCKS: usize = 4096;

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl HttpSource {
    pub fn open(
        client: Arc<HttpClient>,
        url: &str,
        disk_cache: Option<PathBuf>,
    ) -> io::Result<Self> {
        Self::open_with_block(client, url, disk_cache, 256 * 1024)
    }

    pub fn open_with_block(
        client: Arc<HttpClient>,
        url: &str,
        disk_cache: Option<PathBuf>,
        block: u64,
    ) -> io::Result<Self> {
        // La clé de cache ignore la chaîne de requête (jetons SAS renouvelés).
        let cache_key = format!("{:016x}", fnv1a(url.split('?').next().unwrap_or(url)));
        let src = Self {
            client,
            url: url.to_string(),
            cache_key,
            len: 0,
            block,
            blocks: Mutex::new(HashMap::new()),
            disk_cache,
            bytes_fetched: AtomicU64::new(0),
            requests: AtomicU64::new(0),
        };
        let mut src = src;
        // Taille connue grâce au cache disque ? Sinon le premier bloc la donne (Content-Range).
        let len_file = src
            .disk_cache
            .as_ref()
            .map(|d| d.join(&src.cache_key).join("len"));
        if let Some(len) = len_file
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
        {
            src.len = len;
            if src.cached(0).is_some() {
                return Ok(src);
            }
        }
        let (first, total) = src.fetch_blocks(0, 1)?;
        src.len = total.unwrap_or(first.len() as u64);
        if let Some(p) = len_file {
            if let Some(parent) = p.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(p, src.len.to_string());
        }
        Ok(src)
    }

    fn disk_path(&self, idx: u64) -> Option<PathBuf> {
        self.disk_cache.as_ref().map(|d| {
            d.join(&self.cache_key)
                .join(format!("{}_{idx}", self.block))
        })
    }

    /// Télécharge `count` blocs consécutifs à partir de `first` et les met en cache.
    fn fetch_blocks(&self, first: u64, count: u64) -> io::Result<(Vec<u8>, Option<u64>)> {
        let start = first * self.block;
        let mut end = (first + count) * self.block - 1;
        if self.len > 0 {
            end = end.min(self.len - 1);
        }
        self.requests.fetch_add(1, Ordering::Relaxed);
        let (data, total) = self
            .client
            .get_range(&self.url, start, end)
            .map_err(|e| io::Error::other(e.to_string()))?;
        self.bytes_fetched
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        let mut map = self.blocks.lock().unwrap();
        if map.len() > MAX_CACHED_BLOCKS {
            map.clear();
        }
        for (i, chunk) in data.chunks(self.block as usize).enumerate() {
            let idx = first + i as u64;
            let v = Arc::new(chunk.to_vec());
            if let Some(p) = self.disk_path(idx) {
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let tmp = p.with_extension("tmp");
                if std::fs::write(&tmp, chunk).is_ok() {
                    let _ = std::fs::rename(&tmp, &p);
                }
            }
            map.insert(idx, v);
        }
        Ok((data, total))
    }

    fn cached(&self, idx: u64) -> Option<Arc<Vec<u8>>> {
        if let Some(b) = self.blocks.lock().unwrap().get(&idx) {
            return Some(b.clone());
        }
        let p = self.disk_path(idx)?;
        let data = std::fs::read(p).ok()?;
        let expected = self.block.min(self.len.saturating_sub(idx * self.block)) as usize;
        if data.len() != expected {
            return None;
        }
        let v = Arc::new(data);
        self.blocks.lock().unwrap().insert(idx, v.clone());
        Some(v)
    }

    fn missing_runs(&self, first: u64, last: u64) -> Vec<(u64, u64)> {
        let mut runs = Vec::new();
        let mut run_start: Option<u64> = None;
        for idx in first..=last {
            let have = self.cached(idx).is_some();
            match (have, run_start) {
                (false, None) => run_start = Some(idx),
                (true, Some(s)) => {
                    runs.push((s, idx - s));
                    run_start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = run_start {
            runs.push((s, last + 1 - s));
        }
        runs
    }
}

impl ByteSource for HttpSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let end = offset + buf.len() as u64;
        if end > self.len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "lecture au-delà de la fin",
            ));
        }
        let first = offset / self.block;
        let last = (end - 1) / self.block;
        for (s, n) in self.missing_runs(first, last) {
            self.fetch_blocks(s, n)?;
        }
        let mut written = 0usize;
        for idx in first..=last {
            let b = self
                .cached(idx)
                .ok_or_else(|| io::Error::other("bloc absent du cache"))?;
            let bstart = idx * self.block;
            let from = (offset.max(bstart) - bstart) as usize;
            let to = ((end.min(bstart + self.block)) - bstart) as usize;
            let n = to - from;
            buf[written..written + n].copy_from_slice(&b[from..to]);
            written += n;
        }
        Ok(())
    }

    fn prefetch(&self, ranges: &[(u64, u64)]) {
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for &(off, len) in ranges {
            if len == 0 || off >= self.len {
                continue;
            }
            let first = off / self.block;
            let last = (off + len - 1).min(self.len - 1) / self.block;
            runs.extend(self.missing_runs(first, last));
        }
        runs.sort();
        runs.dedup();
        // Fusionne les blocs contigus, puis plafonne à 8 Mo par requête.
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (s, n) in runs {
            if let Some(last) = merged.last_mut()
                && s <= last.0 + last.1
            {
                let new_end = (s + n).max(last.0 + last.1);
                last.1 = new_end - last.0;
                continue;
            }
            merged.push((s, n));
        }
        let max_blocks = (8 * 1024 * 1024 / self.block).max(1);
        let jobs: Vec<(u64, u64)> = merged
            .into_iter()
            .flat_map(|(s, n)| {
                (0..n.div_ceil(max_blocks))
                    .map(move |k| (s + k * max_blocks, max_blocks.min(n - k * max_blocks)))
            })
            .collect();
        jobs.par_iter().with_max_len(1).for_each(|&(s, n)| {
            if let Err(e) = self.fetch_blocks(s, n) {
                log::warn!(
                    "préchargement échoué ({}) : {e}",
                    crate::http::redact(&self.url)
                );
            }
        });
    }

    fn describe(&self) -> String {
        crate::http::redact(&self.url)
    }
}

/// Adaptateur Read + Seek au-dessus d'une ByteSource (pour le décodeur TIFF).
pub struct SourceReader {
    src: Arc<dyn ByteSource>,
    pos: u64,
}

impl SourceReader {
    pub fn new(src: Arc<dyn ByteSource>) -> Self {
        Self { src, pos: 0 }
    }
}

impl Read for SourceReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let len = self.src.len();
        if self.pos >= len || buf.is_empty() {
            return Ok(0);
        }
        let n = (buf.len() as u64).min(len - self.pos) as usize;
        self.src.read_at(self.pos, &mut buf[..n])?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for SourceReader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let new = match pos {
            SeekFrom::Start(p) => p as i128,
            SeekFrom::End(o) => self.src.len() as i128 + o as i128,
            SeekFrom::Current(o) => self.pos as i128 + o as i128,
        };
        if new < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "seek négatif"));
        }
        self.pos = new as u64;
        Ok(self.pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mem_source_et_lecteur() {
        let src: Arc<dyn ByteSource> = Arc::new(MemSource::new((0u8..=255).collect(), "mem"));
        let mut r = SourceReader::new(src.clone());
        let mut b = [0u8; 4];
        r.seek(SeekFrom::Start(10)).unwrap();
        r.read_exact(&mut b).unwrap();
        assert_eq!(b, [10, 11, 12, 13]);
        r.seek(SeekFrom::End(-2)).unwrap();
        let mut rest = Vec::new();
        r.read_to_end(&mut rest).unwrap();
        assert_eq!(rest, vec![254, 255]);
        assert!(r.seek(SeekFrom::Current(-1000)).is_err());
        let mut big = [0u8; 10];
        assert!(src.read_at(250, &mut big).is_err());
    }

    #[test]
    fn file_source() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.bin");
        std::fs::write(&p, b"abcdefgh").unwrap();
        let s = FileSource::open(&p).unwrap();
        assert_eq!(s.len(), 8);
        let mut b = [0u8; 3];
        s.read_at(2, &mut b).unwrap();
        assert_eq!(&b, b"cde");
    }

    #[test]
    fn hash_stable() {
        assert_eq!(fnv1a(""), 0xcbf29ce484222325);
        assert_ne!(fnv1a("a"), fnv1a("b"));
    }
}
