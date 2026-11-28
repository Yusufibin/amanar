//! Détection de pistes : filtre de lignes orienté, squelettisation (Zhang-Suen), vectorisation.

use crate::change::{Mask, robust_z};
use crate::geo::{LonLat, Pt, douglas_peucker, polyline_length_m};
use crate::raster::Raster;
use rayon::prelude::*;
use serde::Serialize;

#[derive(Debug, Clone, Copy)]
pub struct TrackParams {
    /// Demi-longueur du segment de test (pixels).
    pub half_len: i32,
    /// Distance des lignes latérales de référence (pixels).
    pub offset: i32,
    pub orientations: usize,
    /// Seuil du score z de réponse.
    pub z_threshold: f32,
    pub min_length_m: f64,
    /// true : pistes plus claires que le fond (cas général sur sable/latérite).
    pub bright: bool,
}

impl Default for TrackParams {
    fn default() -> Self {
        Self {
            half_len: 6,
            offset: 2,
            orientations: 12,
            z_threshold: 4.0,
            min_length_m: 300.0,
            bright: true,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Track {
    pub points: Vec<LonLat>,
    pub length_m: f64,
    pub response_z: f64,
    /// Réponse moyenne avant (si une image antérieure est fournie).
    pub before_z: Option<f64>,
    pub is_new: bool,
    #[serde(skip)]
    pub pixels: Vec<(u32, u32)>,
}

/// Réponse de ligne : max sur les orientations de min(ligne − côté gauche, ligne − côté droit).
pub fn line_response(r: &Raster, p: &TrackParams) -> Raster {
    line_response_oriented(r, p).0
}

/// Comme `line_response`, renvoie aussi l'angle (radians) de la meilleure orientation par pixel.
pub fn line_response_oriented(r: &Raster, p: &TrackParams) -> (Raster, Vec<f32>) {
    let (w, h) = (r.width() as i32, r.height() as i32);
    type Kernel = (Vec<(i32, i32)>, Vec<(i32, i32)>, Vec<(i32, i32)>);
    let kernels: Vec<Kernel> = (0..p.orientations)
        .map(|k| {
            let th = std::f64::consts::PI * k as f64 / p.orientations as f64;
            let (dx, dy) = (th.cos(), th.sin());
            let (nx, ny) = (-dy, dx);
            let mut center = Vec::new();
            let mut left = Vec::new();
            let mut right = Vec::new();
            for t in -p.half_len..=p.half_len {
                let (cx, cy) = (t as f64 * dx, t as f64 * dy);
                center.push((cx.round() as i32, cy.round() as i32));
                let o = p.offset as f64;
                left.push(((cx - o * nx).round() as i32, (cy - o * ny).round() as i32));
                right.push(((cx + o * nx).round() as i32, (cy + o * ny).round() as i32));
            }
            (center, left, right)
        })
        .collect();
    let sign = if p.bright { 1.0 } else { -1.0 };
    let mut out = vec![(f32::NAN, 0.0f32); (w * h) as usize];
    out.par_chunks_mut(w as usize)
        .enumerate()
        .for_each(|(y, line)| {
            let y = y as i32;
            for (x, slot) in line.iter_mut().enumerate() {
                let x = x as i32;
                if !r.get(x as usize, y as usize).is_finite() {
                    continue;
                }
                let mut best = f32::NEG_INFINITY;
                let mut best_k = 0usize;
                for (k, (center, left, right)) in kernels.iter().enumerate() {
                    let mean = |pts: &[(i32, i32)]| {
                        let (mut s, mut n) = (0.0f32, 0u32);
                        for &(ox, oy) in pts {
                            let (px, py) = (x + ox, y + oy);
                            if px >= 0 && py >= 0 && px < w && py < h {
                                let v = r.get(px as usize, py as usize);
                                if v.is_finite() {
                                    s += v;
                                    n += 1;
                                }
                            }
                        }
                        if n * 2 >= pts.len() as u32 {
                            Some(s / n as f32)
                        } else {
                            None
                        }
                    };
                    // Une ligne doit contraster avec SES DEUX côtés (sinon c'est un bord).
                    if let (Some(c), Some(l), Some(r)) = (mean(center), mean(left), mean(right)) {
                        let v = (sign * (c - l)).min(sign * (c - r));
                        if v > best {
                            best = v;
                            best_k = k;
                        }
                    }
                }
                if best.is_finite() {
                    *slot = (
                        best,
                        (std::f64::consts::PI * best_k as f64 / p.orientations as f64) as f32,
                    );
                }
            }
        });
    let (resp, angle): (Vec<f32>, Vec<f32>) = out.into_iter().unzip();
    (Raster::new(r.grid, resp), angle)
}

/// Suppression des non-maxima perpendiculairement à la ligne : ne garde que la crête.
pub fn non_max_suppression(resp: &Raster, angle: &[f32], threshold: f32) -> Mask {
    let (w, h) = (resp.width() as i64, resp.height() as i64);
    let mut m = Mask::new(resp.width(), resp.height());
    for y in 0..h {
        for x in 0..w {
            let v = resp.get(x as usize, y as usize);
            if !(v.is_finite() && v >= threshold) {
                continue;
            }
            let th = angle[(y * w + x) as usize] as f64;
            let (nx, ny) = (-th.sin(), th.cos());
            let mut is_max = true;
            for s in [-1.0, 1.0] {
                let (px, py) = (
                    (x as f64 + s * nx).round() as i64,
                    (y as f64 + s * ny).round() as i64,
                );
                if px >= 0 && py >= 0 && px < w && py < h {
                    let o = resp.get(px as usize, py as usize);
                    if o.is_finite() && o > v {
                        is_max = false;
                    }
                }
            }
            if is_max {
                m.set(x as usize, y as usize, true);
            }
        }
    }
    m
}

/// Amincissement de Zhang-Suen (squelette 8-connexe d'un pixel d'épaisseur).
pub fn skeletonize(m: &Mask) -> Mask {
    let mut s = m.clone();
    let (w, h) = (m.width as i64, m.height as i64);
    let at = |s: &Mask, x: i64, y: i64| -> u8 {
        if x < 0 || y < 0 || x >= w || y >= h {
            0
        } else {
            s.get(x as usize, y as usize) as u8
        }
    };
    loop {
        let mut changed = false;
        for step in 0..2 {
            let mut del = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    if at(&s, x, y) == 0 {
                        continue;
                    }
                    // P2..P9 dans le sens horaire depuis le nord
                    let p = [
                        at(&s, x, y - 1),
                        at(&s, x + 1, y - 1),
                        at(&s, x + 1, y),
                        at(&s, x + 1, y + 1),
                        at(&s, x, y + 1),
                        at(&s, x - 1, y + 1),
                        at(&s, x - 1, y),
                        at(&s, x - 1, y - 1),
                    ];
                    let b: u8 = p.iter().sum();
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let a = (0..8).filter(|&i| p[i] == 0 && p[(i + 1) % 8] == 1).count();
                    if a != 1 {
                        continue;
                    }
                    let (p2, p4, p6, p8) = (p[0], p[2], p[4], p[6]);
                    let ok = if step == 0 {
                        p2 * p4 * p6 == 0 && p4 * p6 * p8 == 0
                    } else {
                        p2 * p4 * p8 == 0 && p2 * p6 * p8 == 0
                    };
                    if ok {
                        del.push((x as usize, y as usize));
                    }
                }
            }
            if !del.is_empty() {
                changed = true;
            }
            for (x, y) in del {
                s.set(x, y, false);
            }
        }
        if !changed {
            break;
        }
    }
    s
}

/// Seuillage par hystérésis : garde les composantes du masque faible contenant un pixel fort.
pub fn hysteresis(weak: &Mask, strong: &Mask) -> Mask {
    let mut out = Mask::new(weak.width, weak.height);
    for comp in weak.components() {
        if comp
            .iter()
            .any(|&(x, y)| strong.get(x as usize, y as usize))
        {
            for (x, y) in comp {
                out.set(x as usize, y as usize, true);
            }
        }
    }
    out
}

/// Élague les branches parasites (extrémité → jonction) plus courtes que `max_len` pixels.
pub fn prune_spurs(skel: &Mask, max_len: usize, iterations: usize) -> Mask {
    let mut s = skel.clone();
    for _ in 0..iterations {
        let mut removed = false;
        let ends: Vec<(usize, usize)> = (0..s.height)
            .flat_map(|y| (0..s.width).map(move |x| (x, y)))
            .filter(|&(x, y)| s.get(x, y) && neighbors(&s, x, y).len() == 1)
            .collect();
        for e in ends {
            if !s.get(e.0, e.1) {
                continue;
            }
            let mut path = vec![e];
            let mut prev = e;
            let mut cur = e;
            let mut reached_junction = false;
            while path.len() <= max_len {
                let nb: Vec<_> = neighbors(&s, cur.0, cur.1)
                    .into_iter()
                    .filter(|n| *n != prev && !path.contains(n))
                    .collect();
                if nb.is_empty() {
                    break;
                }
                let next = nb[0];
                if neighbors(&s, next.0, next.1).len() >= 3 {
                    reached_junction = true;
                    // Pixel « faux carrefour » collé à la ligne principale : on l'inclut dans l'ergot
                    // si ses autres voisins restent connectés entre eux sans lui.
                    let others: Vec<_> = neighbors(&s, next.0, next.1)
                        .into_iter()
                        .filter(|n| *n != cur)
                        .collect();
                    if group_connected(&others) {
                        path.push(next);
                    }
                    break;
                }
                prev = cur;
                cur = next;
                path.push(cur);
            }
            if reached_junction && path.len() <= max_len {
                for (x, y) in path {
                    s.set(x, y, false);
                }
                removed = true;
            }
        }
        if !removed {
            break;
        }
    }
    s
}

fn group_connected(pts: &[(usize, usize)]) -> bool {
    if pts.is_empty() {
        return true;
    }
    let mut seen = vec![false; pts.len()];
    let mut stack = vec![0];
    seen[0] = true;
    while let Some(i) = stack.pop() {
        for j in 0..pts.len() {
            if !seen[j] && pts[i].0.abs_diff(pts[j].0) <= 1 && pts[i].1.abs_diff(pts[j].1) <= 1 {
                seen[j] = true;
                stack.push(j);
            }
        }
    }
    seen.into_iter().all(|b| b)
}

const N8: [(i64, i64); 8] = [
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
];

fn neighbors(m: &Mask, x: usize, y: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(8);
    for (dx, dy) in N8 {
        let (nx, ny) = (x as i64 + dx, y as i64 + dy);
        if nx >= 0
            && ny >= 0
            && (nx as usize) < m.width
            && (ny as usize) < m.height
            && m.get(nx as usize, ny as usize)
        {
            v.push((nx as usize, ny as usize));
        }
    }
    v
}

/// Vectorise un squelette en polylignes (coordonnées pixel des centres).
///
/// Pour chaque composante, on extrait le plus long chemin géodésique (double parcours en largeur),
/// puis on recommence sur les branches restantes. Robuste aux ergots et aux « escaliers » du squelette.
pub fn trace_skeleton(skel: &Mask) -> Vec<Vec<(u32, u32)>> {
    let (w, h) = (skel.width, skel.height);
    let mut alive = skel.data.clone();
    let mut lines = Vec::new();
    let mut dist = vec![u32::MAX; w * h];
    let mut parent = vec![usize::MAX; w * h];
    let nbrs = |i: usize, alive: &[bool]| -> Vec<usize> {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        N8.iter()
            .filter_map(|&(dx, dy)| {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                    return None;
                }
                let j = ny as usize * w + nx as usize;
                alive[j].then_some(j)
            })
            .collect()
    };
    // BFS : renvoie (pixel le plus éloigné, pixels visités)
    let bfs = |start: usize,
               alive: &[bool],
               dist: &mut [u32],
               parent: &mut [usize]|
     -> (usize, Vec<usize>) {
        let mut q = std::collections::VecDeque::from([start]);
        dist[start] = 0;
        parent[start] = usize::MAX;
        let mut visited = vec![start];
        let mut far = start;
        while let Some(i) = q.pop_front() {
            if dist[i] > dist[far] {
                far = i;
            }
            for j in nbrs(i, alive) {
                if dist[j] == u32::MAX {
                    dist[j] = dist[i] + 1;
                    parent[j] = i;
                    visited.push(j);
                    q.push_back(j);
                }
            }
        }
        (far, visited)
    };
    let mut seeds: Vec<usize> = (0..w * h).filter(|&i| alive[i]).collect();
    while let Some(seed) = seeds.pop() {
        if !alive[seed] {
            continue;
        }
        let (a, visited) = bfs(seed, &alive, &mut dist, &mut parent);
        for &v in &visited {
            dist[v] = u32::MAX;
        }
        if visited.len() < 2 {
            alive[seed] = false;
            continue;
        }
        let (b, visited) = bfs(a, &alive, &mut dist, &mut parent);
        let mut path = Vec::new();
        let mut cur = b;
        while cur != usize::MAX {
            path.push(((cur % w) as u32, (cur / w) as u32));
            alive[cur] = false;
            cur = parent[cur];
        }
        for &v in &visited {
            dist[v] = u32::MAX;
            if alive[v] {
                seeds.push(v);
            }
        }
        lines.push(path);
    }
    lines
}

/// Chaîne complète : réponse de ligne → seuil → squelette → polylignes filtrées.
pub fn detect_tracks(after: &Raster, before: Option<&Raster>, p: &TrackParams) -> Vec<Track> {
    let (raw, angle) = line_response_oriented(after, p);
    let resp = robust_z(&raw);
    let before_resp = before.map(|b| robust_z(&line_response(b, p)));
    let weak = non_max_suppression(&resp, &angle, p.z_threshold);
    let strong = Mask::threshold(&resp, p.z_threshold * 2.5);
    let mask = hysteresis(&weak.close(), &strong);
    let skel = prune_spurs(&skeletonize(&mask), 10, 4);
    let g = after.grid;
    let mut tracks = Vec::new();
    for line in trace_skeleton(&skel) {
        let pts: Vec<Pt> = line
            .iter()
            .map(|&(x, y)| (x as f64 + 0.5, y as f64 + 0.5))
            .collect();
        let simplified = douglas_peucker(&pts, 1.0);
        let lonlat: Vec<LonLat> = simplified
            .iter()
            .map(|&(c, r)| {
                let (x, y) = g.pixel_to_world(c, r);
                g.crs.to_lonlat(x, y)
            })
            .collect();
        let length_m = polyline_length_m(&lonlat);
        if length_m < p.min_length_m {
            continue;
        }
        let mean_on = |r: &Raster| {
            let vals: Vec<f64> = line
                .iter()
                .map(|&(x, y)| r.get(x as usize, y as usize) as f64)
                .filter(|v| v.is_finite())
                .collect();
            if vals.is_empty() {
                f64::NAN
            } else {
                vals.iter().sum::<f64>() / vals.len() as f64
            }
        };
        let response_z = mean_on(&resp);
        let before_z = before_resp.as_ref().map(mean_on);
        let is_new = match before_z {
            Some(b) => !b.is_finite() || b < p.z_threshold as f64,
            None => false,
        };
        tracks.push(Track {
            points: lonlat,
            length_m,
            response_z,
            before_z,
            is_new,
            pixels: line,
        });
    }
    tracks.sort_by(|a, b| b.length_m.partial_cmp(&a.length_m).unwrap());
    tracks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::Crs;
    use crate::raster::Grid;

    fn grid(w: usize, h: usize) -> Grid {
        Grid::new(
            Crs::Utm {
                zone: 31,
                north: true,
            },
            400_000.0,
            1_700_000.0,
            10.0,
            10.0,
            w,
            h,
        )
    }

    fn noisy(w: usize, h: usize, seed: u64, amp: f32) -> Raster {
        let mut s = seed;
        let data = (0..w * h)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                0.25 + amp * (((s % 1000) as f32 / 1000.0) - 0.5)
            })
            .collect();
        Raster::new(grid(w, h), data)
    }

    fn draw_line(r: &mut Raster, (x0, y0): (f64, f64), (x1, y1): (f64, f64), v: f32) {
        let n = ((x1 - x0).abs().max((y1 - y0).abs()) * 2.0) as usize;
        for i in 0..=n {
            let t = i as f64 / n as f64;
            let (x, y) = (x0 + t * (x1 - x0), y0 + t * (y1 - y0));
            r.set(x.round() as usize, y.round() as usize, v);
        }
    }

    #[test]
    fn squelette_d_une_bande_epaisse() {
        let mut m = Mask::new(40, 11);
        for y in 3..8 {
            for x in 2..38 {
                m.set(x, y, true);
            }
        }
        let s = skeletonize(&m);
        assert!(s.count() >= 28 && s.count() <= 40, "{}", s.count());
        for x in 0..40 {
            let col: usize = (0..11).filter(|&y| s.get(x, y)).count();
            assert!(col <= 1, "épaisseur 1 attendue en x={x}");
        }
    }

    #[test]
    fn trace_ligne_simple_et_boucle() {
        let mut m = Mask::new(20, 20);
        for x in 2..15 {
            m.set(x, 5, true);
        }
        let lines = trace_skeleton(&m);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].len(), 13);

        // carré creux = boucle sans extrémité
        let mut b = Mask::new(20, 20);
        for i in 5..12 {
            b.set(i, 5, true);
            b.set(i, 11, true);
            b.set(5, i, true);
            b.set(11, i, true);
        }
        let lines = trace_skeleton(&skeletonize(&b));
        assert!(!lines.is_empty());
        assert!(
            lines[0].len() >= 10,
            "{:?}",
            lines.iter().map(|l| l.len()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn trace_jonction_en_t() {
        let mut m = Mask::new(30, 30);
        for x in 2..28 {
            m.set(x, 10, true);
        }
        for y in 11..25 {
            m.set(15, y, true);
        }
        let lines = trace_skeleton(&m);
        // tronc le plus long d'abord, puis la branche restante
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].len() >= 26);
        let covered: std::collections::HashSet<_> = lines.iter().flatten().collect();
        assert_eq!(covered.len(), m.count());
    }

    #[test]
    fn hysteresis_et_elagage() {
        let mut weak = Mask::new(20, 20);
        let mut strong = Mask::new(20, 20);
        for x in 0..10 {
            weak.set(x, 2, true);
            weak.set(x, 15, true);
        }
        strong.set(5, 2, true);
        let h = hysteresis(&weak, &strong);
        assert_eq!(h.count(), 10);
        assert!(!h.get(5, 15));

        let mut sk = Mask::new(30, 30);
        for x in 0..30 {
            sk.set(x, 10, true);
        }
        for y in 11..14 {
            sk.set(12, y, true); // ergot de 3 px
        }
        let p = prune_spurs(&sk, 5, 3);
        assert_eq!(p.count(), 30);
        let lines = trace_skeleton(&p);
        assert_eq!(lines.len(), 1);
        // une longue branche est conservée
        for y in 11..25 {
            sk.set(12, y, true);
        }
        assert_eq!(prune_spurs(&sk, 5, 3).count(), sk.count());
    }

    #[test]
    fn detecte_une_piste_diagonale_dans_le_bruit() {
        let mut after = noisy(160, 160, 42, 0.04);
        draw_line(&mut after, (10.0, 20.0), (150.0, 130.0), 0.40);
        let before = noisy(160, 160, 7, 0.04);
        let tracks = detect_tracks(&after, Some(&before), &TrackParams::default());
        assert!(!tracks.is_empty(), "piste non détectée");
        let t = &tracks[0];
        // longueur réelle ≈ sqrt(140² + 110²) px · 10 m ≈ 1780 m
        assert!(t.length_m > 1200.0 && t.length_m < 2200.0, "{}", t.length_m);
        assert!(t.is_new);
        assert!(t.response_z > 3.0);
        // aucune fausse piste longue dans le bruit pur
        let none = detect_tracks(&before, None, &TrackParams::default());
        assert!(
            none.iter().all(|t| t.length_m < 600.0),
            "{:?}",
            none.iter().map(|t| t.length_m).collect::<Vec<_>>()
        );
    }

    #[test]
    fn piste_existante_non_nouvelle() {
        let mut a = noisy(120, 120, 1, 0.03);
        let mut b = noisy(120, 120, 2, 0.03);
        draw_line(&mut a, (5.0, 60.0), (115.0, 60.0), 0.4);
        draw_line(&mut b, (5.0, 60.0), (115.0, 60.0), 0.4);
        let tracks = detect_tracks(&a, Some(&b), &TrackParams::default());
        assert!(!tracks.is_empty());
        assert!(!tracks[0].is_new);
    }

    #[test]
    fn piste_sombre() {
        let mut a = noisy(100, 100, 9, 0.03);
        draw_line(&mut a, (50.0, 2.0), (50.0, 97.0), 0.05);
        let p = TrackParams {
            bright: false,
            ..Default::default()
        };
        let t = detect_tracks(&a, None, &p);
        assert!(!t.is_empty() && t[0].length_m > 700.0);
        let p = TrackParams {
            bright: true,
            ..Default::default()
        };
        assert!(
            detect_tracks(&a, None, &p)
                .iter()
                .all(|t| t.length_m < 500.0)
        );
    }
}
