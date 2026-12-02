// SPDX-FileCopyrightText: 2026 Golden_Water
//
// SPDX-License-Identifier: MPL-2.0

use glam::{DVec4, UVec2, Vec2, Vec4};
use image::{ImageBuffer, Rgba};
use petgraph::unionfind::UnionFind;
use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::{
    constants::{REF_HEIGHT, RFE_RAMP_CAP},
    ir::{Ir, Splat},
};

const MS_BANDWIDTH: f32 = 0.1;
const MS_EPS: f32 = 0.01;
const MS_MAX_ITERS: usize = 64;
const MS_MAX_SAMPLES: usize = 4096;

const CANDIDATES: usize = 24;
const NO_GEN_ALPHA: f32 = 0.01;

pub fn init(
    input: &ImageBuffer<Rgba<f32>, Vec<f32>>,
    n: usize,
    seed: u64,
) -> Ir {
    let dims = UVec2::from(input.dimensions());
    let canvasf = dims.as_vec2();

    tracing::debug!("background");
    let background = background_color(input);

    tracing::debug!("blue noise");
    let splats = splats(input, n, seed);

    Ir {
        aspect_ratio: canvasf.x / canvasf.y,
        background,
        splats,
    }
}

pub fn splats(
    input: &ImageBuffer<Rgba<f32>, Vec<f32>>,
    n: usize,
    seed: u64,
) -> Box<[Splat]> {
    let dims = UVec2::from(input.dimensions());

    let canvasf = dims.as_vec2();
    let size = 2.0 * RFE_RAMP_CAP * canvasf.y / REF_HEIGHT / canvasf;

    let extent =
        (canvasf.x * canvasf.y / n.max(1) as f32).sqrt().max(1.0)
            / canvasf;
    let scale = extent / size;
    let half_extent = size * canvasf * scale * 0.5;

    let no_gen = no_gen_mask(input);
    let points = blue_noise(dims, &no_gen, n, seed);
    tracing::debug!(count = points.len(), "sampled splats");

    points
        .iter()
        .map(|&p| {
            let color = kernel_mean(input, p, half_extent);
            Splat {
                pos: Vec2::new(p.x, canvasf.y - p.y) / canvasf,
                size,
                rot: 0.0,
                color,
                scale,
            }
        })
        .collect()
}

pub fn background_color(
    image: &ImageBuffer<Rgba<f32>, Vec<f32>>,
) -> Vec4 {
    if image.pixels().any(|p| p.0[3] < 1.0) {
        return Vec4::ZERO;
    }
    let mode = background_mode(image);
    Vec4::new(mode[0], mode[1], mode[2], 1.0)
}

fn background_mode(image: &ImageBuffer<Rgba<f32>, Vec<f32>>) -> [f32; 3] {
    let samples = sample_colors(image, MS_MAX_SAMPLES);
    let modes = mean_shift(&samples);
    largest_cluster_mode(&modes)
}

fn sample_colors(
    image: &ImageBuffer<Rgba<f32>, Vec<f32>>,
    max: usize,
) -> Vec<[f32; 3]> {
    let (w, h) = image.dimensions();
    let stride =
        (((w * h) as f32 / max as f32).sqrt().ceil() as u32).max(1);
    let mut out = Vec::new();
    for y in (0..h).step_by(stride as usize) {
        for x in (0..w).step_by(stride as usize) {
            let p = image.get_pixel(x, y).0;
            out.push([p[0], p[1], p[2]]);
        }
    }
    out
}

fn mean_shift(samples: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let inv = 1.0 / MS_BANDWIDTH;
    let g = (inv.ceil() as usize).max(1) + 1;
    let mut grid: Vec<Vec<usize>> = vec![Vec::new(); g * g * g];
    for (i, &c) in samples.iter().enumerate() {
        let (a, b, c) = cell(c, inv, g);
        grid[(a * g + b) * g + c].push(i);
    }

    let h2 = MS_BANDWIDTH * MS_BANDWIDTH;
    samples
        .iter()
        .map(|&start| {
            let mut x = start;
            for _ in 0..MS_MAX_ITERS {
                let (mut sx, mut sy, mut sz) = (0.0f64, 0.0f64, 0.0f64);
                let mut count = 0usize;
                let (a, b, c) = cell(x, inv, g);
                for da in a.saturating_sub(1)..=(a + 1).min(g - 1) {
                    for db in b.saturating_sub(1)..=(b + 1).min(g - 1) {
                        for dc in c.saturating_sub(1)..=(c + 1).min(g - 1)
                        {
                            for &j in &grid[(da * g + db) * g + dc] {
                                let q = samples[j];
                                if dist2(x, q) <= h2 {
                                    sx += q[0] as f64;
                                    sy += q[1] as f64;
                                    sz += q[2] as f64;
                                    count += 1;
                                }
                            }
                        }
                    }
                }
                if count == 0 {
                    break;
                }
                let m = [
                    (sx / count as f64) as f32,
                    (sy / count as f64) as f32,
                    (sz / count as f64) as f32,
                ];
                if dist2(x, m) <= MS_EPS * MS_EPS {
                    return m;
                }
                x = m;
            }
            x
        })
        .collect()
}

fn largest_cluster_mode(modes: &[[f32; 3]]) -> [f32; 3] {
    let n = modes.len();
    let merge = MS_BANDWIDTH * 0.5;
    let inv = 1.0 / merge.max(1e-4);
    let g = (inv.ceil() as usize).max(1) + 1;
    let mut grid: Vec<Vec<usize>> = vec![Vec::new(); g * g * g];
    for (i, &m) in modes.iter().enumerate() {
        let (a, b, c) = cell(m, inv, g);
        grid[(a * g + b) * g + c].push(i);
    }

    let mut dsu = UnionFind::new(n);
    let r2 = merge * merge;
    for (i, &m) in modes.iter().enumerate() {
        let (a, b, c) = cell(m, inv, g);
        for da in a.saturating_sub(1)..=(a + 1).min(g - 1) {
            for db in b.saturating_sub(1)..=(b + 1).min(g - 1) {
                for dc in c.saturating_sub(1)..=(c + 1).min(g - 1) {
                    for &j in &grid[(da * g + db) * g + dc] {
                        if j > i && dist2(m, modes[j]) <= r2 {
                            dsu.union(i, j);
                        }
                    }
                }
            }
        }
    }

    let roots: Vec<usize> = (0..n).map(|i| dsu.find(i)).collect();
    let mut size = vec![0usize; n];
    for &r in &roots {
        size[r] += 1;
    }
    let root = (0..n).max_by_key(|&r| size[r]).unwrap_or(0);
    let mut acc = [0.0f64; 3];
    let mut count = 0usize;
    for i in 0..n {
        if roots[i] == root {
            for c in 0..3 {
                acc[c] += modes[i][c] as f64;
            }
            count += 1;
        }
    }
    let inv = 1.0 / count.max(1) as f64;
    let centroid = [
        (acc[0] * inv) as f32,
        (acc[1] * inv) as f32,
        (acc[2] * inv) as f32,
    ];

    let mut best = 0usize;
    let mut best_dist = f32::INFINITY;
    for i in 0..n {
        if roots[i] != root {
            continue;
        }
        let dist = dist2(modes[i], centroid);
        if dist < best_dist {
            best = i;
            best_dist = dist;
        }
    }
    modes[best]
}

fn cell(c: [f32; 3], inv: f32, g: usize) -> (usize, usize, usize) {
    let a =
        ((c[0] * inv).floor() as isize).clamp(0, g as isize - 1) as usize;
    let b =
        ((c[1] * inv).floor() as isize).clamp(0, g as isize - 1) as usize;
    let c =
        ((c[2] * inv).floor() as isize).clamp(0, g as isize - 1) as usize;
    (a, b, c)
}

fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    d0 * d0 + d1 * d1 + d2 * d2
}

fn no_gen_mask(image: &ImageBuffer<Rgba<f32>, Vec<f32>>) -> Vec<bool> {
    let mut mask: Vec<bool> =
        image.pixels().map(|p| p.0[3] >= NO_GEN_ALPHA).collect();
    if mask.iter().all(|&a| !a) {
        mask.fill(true);
    }
    mask
}

fn blue_noise(
    dims: UVec2,
    no_gen: &[bool],
    n: usize,
    seed: u64,
) -> Vec<Vec2> {
    let w = dims.x as usize;
    let (wf, hf) = (dims.x as f32, dims.y as f32);
    let allowed: Vec<u32> = (0..no_gen.len() as u32)
        .filter(|&i| no_gen[i as usize])
        .collect();
    if allowed.is_empty() {
        return Vec::new();
    }
    let cell = (wf * hf / n.max(1) as f32).sqrt().max(1.0) * 0.5;
    let gw = (wf / cell).ceil() as i32 + 1;
    let gh = (hf / cell).ceil() as i32 + 1;
    let mut grid: Vec<Vec<Vec2>> = vec![Vec::new(); (gw * gh) as usize];
    let mut rng = StdRng::seed_from_u64(seed);
    let mut points = Vec::with_capacity(n);
    for _ in 0..n {
        let mut best = Vec2::ZERO;
        let mut best_dist = -1.0f32;
        for _ in 0..CANDIDATES {
            let idx =
                allowed[rng.random_range(0..allowed.len())] as usize;
            let p = Vec2::new(
                (idx % w) as f32 + rng.random::<f32>(),
                (idx / w) as f32 + rng.random::<f32>(),
            );
            let cx = (p.x / cell).floor() as i32;
            let cy = (p.y / cell).floor() as i32;
            let mut dist = f32::INFINITY;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let (gx, gy) = (cx + dx, cy + dy);
                    if gx < 0 || gy < 0 || gx >= gw || gy >= gh {
                        continue;
                    }
                    for q in &grid[(gx + gy * gw) as usize] {
                        dist = dist.min((*q - p).length_squared());
                    }
                }
            }
            if dist > best_dist {
                best_dist = dist;
                best = p;
            }
        }
        let idx = (best.x / cell).floor() as i32
            + (best.y / cell).floor() as i32 * gw;
        grid[idx as usize].push(best);
        points.push(best);
    }
    points
}

fn kernel_mean(
    image: &ImageBuffer<Rgba<f32>, Vec<f32>>,
    center: Vec2,
    half_extent: Vec2,
) -> Vec4 {
    let dims = UVec2::from(image.dimensions()).as_vec2();

    let start = (center - half_extent)
        .floor()
        .clamp(Vec2::ZERO, dims)
        .as_uvec2();
    let end = (center + half_extent)
        .ceil()
        .clamp(Vec2::ZERO, dims)
        .as_uvec2();

    let mut acc = DVec4::ZERO;
    let mut weight_sum = 0.0f64;
    for y in start.y..end.y {
        for x in start.x..end.x {
            let offset = UVec2::new(x, y).as_vec2() + 0.5 - center;
            let weight =
                profile(1.0 - (offset / half_extent).length()) as f64;
            if weight <= 0.0 {
                continue;
            }

            let pixel = Vec4::from(image.get_pixel(x, y).0);
            acc += weight * pixel.as_dvec4();
            weight_sum += weight;
        }
    }

    if weight_sum <= f32::EPSILON as f64 {
        return Vec4::ZERO;
    }

    let inv = 1.0 / weight_sum;
    (acc * inv).as_vec4()
}

fn profile(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * (0.5 + u * (1.5 - u))
}
