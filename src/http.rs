//! Client HTTP bloquant avec reprises exponentielles, gestion du proxy et des CA d'entreprise.

use serde::de::DeserializeOwned;
use std::time::Duration;
use ureq::Agent;
use ureq::tls::{Certificate, PemItem, RootCerts, TlsConfig};

#[derive(Debug, thiserror::Error)]
pub enum HttpError {
    #[error("HTTP {status} sur {url}")]
    Status { url: String, status: u16 },
    #[error("erreur réseau sur {url} : {msg}")]
    Transport { url: String, msg: String },
    #[error("réponse invalide de {url} : {msg}")]
    Decode { url: String, msg: String },
}

impl HttpError {
    pub fn status(&self) -> Option<u16> {
        match self {
            HttpError::Status { status, .. } => Some(*status),
            _ => None,
        }
    }

    fn retryable(&self) -> bool {
        match self {
            HttpError::Status { status, .. } => {
                matches!(status, 408 | 425 | 429 | 500 | 502 | 503 | 504)
            }
            HttpError::Transport { .. } => true,
            HttpError::Decode { .. } => false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HttpOptions {
    pub retries: u32,
    pub backoff: Duration,
    pub timeout: Duration,
    pub max_body: u64,
}

impl Default for HttpOptions {
    fn default() -> Self {
        let retries = std::env::var("AMANAR_HTTP_RETRIES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        Self {
            retries,
            backoff: Duration::from_millis(500),
            timeout: Duration::from_secs(120),
            max_body: 512 * 1024 * 1024,
        }
    }
}

/// Client partagé (thread-safe) ; les URL locales (127.0.0.1/localhost) contournent le proxy.
pub struct HttpClient {
    agent: Agent,
    direct: Agent,
    opts: HttpOptions,
}

fn root_certs() -> RootCerts {
    for var in ["AMANAR_CA_BUNDLE", "SSL_CERT_FILE"] {
        if let Ok(path) = std::env::var(var)
            && let Ok(pem) = std::fs::read(&path)
        {
            let certs: Vec<Certificate<'static>> = ureq::tls::parse_pem(&pem)
                .filter_map(|i| match i {
                    Ok(PemItem::Certificate(c)) => Some(c),
                    _ => None,
                })
                .collect();
            if !certs.is_empty() {
                log::debug!("{} certificats racine chargés depuis {path}", certs.len());
                return RootCerts::new_with_certs(&certs);
            }
        }
    }
    RootCerts::WebPki
}

fn is_loopback(url: &str) -> bool {
    let rest = url.split("://").nth(1).unwrap_or(url);
    let host = rest.split(['/', '?']).next().unwrap_or("");
    let host = host.rsplit_once(':').map(|(h, _)| h).unwrap_or(host);
    matches!(host, "127.0.0.1" | "localhost" | "[::1]")
}

impl HttpClient {
    pub fn new(opts: HttpOptions) -> Self {
        let tls = TlsConfig::builder().root_certs(root_certs()).build();
        let agent: Agent = Agent::config_builder()
            .timeout_global(Some(opts.timeout))
            .tls_config(tls.clone())
            .user_agent(concat!("amanar/", env!("CARGO_PKG_VERSION")))
            .build()
            .into();
        let direct: Agent = Agent::config_builder()
            .timeout_global(Some(opts.timeout))
            .tls_config(tls)
            .proxy(None)
            .user_agent(concat!("amanar/", env!("CARGO_PKG_VERSION")))
            .build()
            .into();
        Self {
            agent,
            direct,
            opts,
        }
    }

    fn agent_for(&self, url: &str) -> &Agent {
        if is_loopback(url) {
            &self.direct
        } else {
            &self.agent
        }
    }

    fn with_retries<T>(
        &self,
        url: &str,
        mut f: impl FnMut() -> Result<T, HttpError>,
    ) -> Result<T, HttpError> {
        let mut attempt = 0;
        loop {
            match f() {
                Ok(v) => return Ok(v),
                Err(e) if e.retryable() && attempt < self.opts.retries => {
                    let wait = self.opts.backoff * 2u32.pow(attempt);
                    log::warn!(
                        "{e} — nouvelle tentative dans {wait:?} ({}/{})",
                        attempt + 1,
                        self.opts.retries
                    );
                    std::thread::sleep(wait);
                    attempt += 1;
                }
                Err(e) => {
                    log::debug!("échec définitif sur {url}: {e}");
                    return Err(e);
                }
            }
        }
    }

    fn map_err(url: &str, e: ureq::Error) -> HttpError {
        match e {
            ureq::Error::StatusCode(status) => HttpError::Status {
                url: redact(url),
                status,
            },
            other => HttpError::Transport {
                url: redact(url),
                msg: other.to_string(),
            },
        }
    }

    /// GET d'une plage d'octets [start, end] inclusive. Renvoie (données, taille totale si connue).
    pub fn get_range(
        &self,
        url: &str,
        start: u64,
        end: u64,
    ) -> Result<(Vec<u8>, Option<u64>), HttpError> {
        self.with_retries(url, || {
            let resp = self
                .agent_for(url)
                .get(url)
                .header("Range", &format!("bytes={start}-{end}"))
                .call()
                .map_err(|e| Self::map_err(url, e))?;
            let status = resp.status().as_u16();
            let total = resp
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.rsplit('/').next())
                .and_then(|s| s.trim().parse::<u64>().ok());
            let mut body = resp.into_body();
            let data = body
                .with_config()
                .limit(self.opts.max_body)
                .read_to_vec()
                .map_err(|e| HttpError::Transport {
                    url: redact(url),
                    msg: e.to_string(),
                })?;
            if status == 200 {
                // Serveur sans support Range : on découpe nous-mêmes.
                let total = data.len() as u64;
                let s = start.min(total) as usize;
                let e = (end + 1).min(total) as usize;
                return Ok((data[s..e].to_vec(), Some(total)));
            }
            Ok((data, total))
        })
    }

    pub fn get_bytes(&self, url: &str) -> Result<Vec<u8>, HttpError> {
        self.with_retries(url, || {
            let resp = self
                .agent_for(url)
                .get(url)
                .call()
                .map_err(|e| Self::map_err(url, e))?;
            resp.into_body()
                .with_config()
                .limit(self.opts.max_body)
                .read_to_vec()
                .map_err(|e| HttpError::Transport {
                    url: redact(url),
                    msg: e.to_string(),
                })
        })
    }

    pub fn get_text(&self, url: &str) -> Result<String, HttpError> {
        let b = self.get_bytes(url)?;
        String::from_utf8(b).map_err(|e| HttpError::Decode {
            url: redact(url),
            msg: e.to_string(),
        })
    }

    pub fn get_json<T: DeserializeOwned>(&self, url: &str) -> Result<T, HttpError> {
        let b = self.get_bytes(url)?;
        serde_json::from_slice(&b).map_err(|e| HttpError::Decode {
            url: redact(url),
            msg: e.to_string(),
        })
    }

    pub fn post_json<T: DeserializeOwned>(
        &self,
        url: &str,
        body: &serde_json::Value,
    ) -> Result<T, HttpError> {
        let payload = serde_json::to_vec(body).expect("JSON sérialisable");
        let bytes = self.with_retries(url, || {
            let resp = self
                .agent_for(url)
                .post(url)
                .header("content-type", "application/json")
                .header("accept", "application/geo+json, application/json")
                .send(&payload[..])
                .map_err(|e| Self::map_err(url, e))?;
            resp.into_body()
                .with_config()
                .limit(self.opts.max_body)
                .read_to_vec()
                .map_err(|e| HttpError::Transport {
                    url: redact(url),
                    msg: e.to_string(),
                })
        })?;
        serde_json::from_slice(&bytes).map_err(|e| HttpError::Decode {
            url: redact(url),
            msg: e.to_string(),
        })
    }
}

impl Default for HttpClient {
    fn default() -> Self {
        Self::new(HttpOptions::default())
    }
}

/// Retire la chaîne de requête (jetons SAS, clés API) des URL affichées dans les journaux.
pub fn redact(url: &str) -> String {
    match url.split_once('?') {
        Some((base, _)) => format!("{base}?…"),
        None => url.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_boucle_locale() {
        assert!(is_loopback("http://127.0.0.1:8080/a"));
        assert!(is_loopback("http://localhost/x?y"));
        assert!(!is_loopback("https://earth-search.aws.element84.com/v1"));
        assert!(!is_loopback("https://127.0.0.1.evil.com/"));
    }

    #[test]
    fn masquage_des_jetons() {
        assert_eq!(
            redact("https://a/b.tif?sv=1&sig=SECRET"),
            "https://a/b.tif?…"
        );
        assert_eq!(redact("https://a/b.tif"), "https://a/b.tif");
    }

    #[test]
    fn erreurs_reessayables() {
        let s = |status| HttpError::Status {
            url: "u".into(),
            status,
        };
        assert!(s(503).retryable());
        assert!(s(429).retryable());
        assert!(!s(404).retryable());
        assert!(!s(403).retryable());
        assert!(
            HttpError::Transport {
                url: "u".into(),
                msg: "x".into()
            }
            .retryable()
        );
        assert_eq!(s(404).status(), Some(404));
    }
}
