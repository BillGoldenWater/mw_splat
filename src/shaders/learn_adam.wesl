/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

import package::libs::types::{Info, Splat, SplatRaw, splat_ramp_frac};
import package::libs::constants::{GRAD_COPIES, PARAM_EPS, WG_SIZE};
import package::libs::learn::{Gradient, GradientBuf, grad_scales};

@group(0) @binding(0)
var<storage, read> info: Info;

// engine space
@group(1) @binding(0)
var<storage, read_write> splats: array<Splat>;

@group(2) @binding(0)
var<storage, read> grads: array<GradientBuf>;

@group(3) @binding(0)
var<storage, read_write> moment1: array<SplatRaw>;
@group(3) @binding(1)
var<storage, read_write> moment2: array<SplatRaw>;

struct Imm {
    lr_scale: f32,
}
var<immediate> imm: Imm;

const BETA1: f32 = 0.5;
const BETA2: f32 = 0.95;
const ADAM_EPS: f32 = 1e-8;
const LN_EXTENT_MIN: f32 = 0.;
const LN_EXTENT_MAX: f32 = log(20000.);
const LN_RAMP_MAX: f32 = 0.;

@compute @workgroup_size(WG_SIZE)
fn adam(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) wg_num: vec3u) {
    let idx = id.x + id.y * WG_SIZE * wg_num.x;
    if idx >= info.splats_count {
        return;
    }

    let g = sum_grad(idx, info.splats_count);
    var grad: SplatRaw;
    grad.pos = vec2f(g.x, g.y);
    grad.extent = vec2f(g.ext_x, g.ext_y);
    grad.rot = g.rot;
    grad.color = vec4f(g.r, g.g, g.b, g.a);
    grad.ramp = vec2f(g.ramp_x, g.ramp_y);

    let splat = splats[idx];
    // straight rgb
    var rgb: vec3f;
    if splat.color.a > PARAM_EPS {
        rgb = splat.color.rgb / splat.color.a;
    } else {
        rgb = vec3f(0.5);
    }

    let extent = splat.size * splat.scale;
    let ramp_frac = splat_ramp_frac(splat, info.canvas.ramp_cap);

    var raw_grad: SplatRaw;
    raw_grad.pos = grad.pos;
    raw_grad.extent = grad.extent * extent;
    raw_grad.rot = grad.rot;
    raw_grad.color = vec4f(grad.color.rgb * splat.color.a, grad.color.a + dot(grad.color.rgb, rgb));
    raw_grad.ramp = grad.ramp * ramp_frac;

    var m = moment1[idx];
    var v = moment2[idx];

    m.pos = m.pos * BETA1 + raw_grad.pos * (1.0 - BETA1);
    v.pos = v.pos * BETA2 + raw_grad.pos * raw_grad.pos * (1.0 - BETA2);
    m.extent = m.extent * BETA1 + raw_grad.extent * (1.0 - BETA1);
    v.extent = v.extent * BETA2 + raw_grad.extent * raw_grad.extent * (1.0 - BETA2);
    m.rot = m.rot * BETA1 + raw_grad.rot * (1.0 - BETA1);
    v.rot = v.rot * BETA2 + raw_grad.rot * raw_grad.rot * (1.0 - BETA2);
    m.color = m.color * BETA1 + raw_grad.color * (1.0 - BETA1);
    v.color = v.color * BETA2 + raw_grad.color * raw_grad.color * (1.0 - BETA2);
    m.ramp = m.ramp * BETA1 + raw_grad.ramp * (1.0 - BETA1);
    v.ramp = v.ramp * BETA2 + raw_grad.ramp * raw_grad.ramp * (1.0 - BETA2);

    let lr_scale = imm.lr_scale;
    let lr = info.lr;
    let lr_col = vec4f(vec3f(lr.color), lr.alpha);

    var raw = raw_from_splat(splat, info.canvas.ramp_cap);
    raw.pos -= lr_scale * (lr.position * m.pos) / (sqrt(v.pos) + vec2f(ADAM_EPS));
    raw.extent -= lr_scale * (lr.size * m.extent) / (sqrt(v.extent) + vec2f(ADAM_EPS));
    raw.rot -= lr_scale * lr.rotation * m.rot / (sqrt(v.rot) + ADAM_EPS);
    raw.color -= lr_scale * (lr_col * m.color) / (sqrt(v.color) + vec4f(ADAM_EPS));
    raw.ramp -= lr_scale * (lr.scale * m.ramp) / (sqrt(v.ramp) + vec2f(ADAM_EPS));

    let pos_prev = raw.pos;
    raw.pos = clamp(raw.pos, vec2f(0.5), info.canvas.dimsf - vec2f(0.5));
    let pos_clamped = raw.pos != pos_prev;
    m.pos = select(m.pos, vec2f(0.0), pos_clamped);
    v.pos = select(v.pos, vec2f(0.0), pos_clamped);

    let extent_prev = raw.extent;
    raw.extent = clamp(raw.extent, vec2f(LN_EXTENT_MIN), vec2f(LN_EXTENT_MAX));
    let extent_clamped = raw.extent != extent_prev;
    m.extent = select(m.extent, vec2f(0.0), extent_clamped);
    v.extent = select(v.extent, vec2f(0.0), extent_clamped);

    let color_prev = raw.color;
    raw.color = clamp(raw.color, vec4f(0.0), vec4f(1.0));
    let color_clamped = raw.color != color_prev;
    m.color = select(m.color, vec4f(0.0), color_clamped);
    v.color = select(v.color, vec4f(0.0), color_clamped);

    let ln_ramp_min = log(2.0 * info.canvas.ramp_cap) - LN_EXTENT_MAX;
    let ramp_prev = raw.ramp;
    raw.ramp = clamp(raw.ramp, vec2f(ln_ramp_min), vec2f(LN_RAMP_MAX));
    let ramp_clamped = raw.ramp != ramp_prev;
    m.ramp = select(m.ramp, vec2f(0.0), ramp_clamped);
    v.ramp = select(v.ramp, vec2f(0.0), ramp_clamped);

    splats[idx] = splat_from_raw(raw, info.canvas.ramp_cap);
    moment1[idx] = m;
    moment2[idx] = v;
}

fn raw_from_splat(splat: Splat, ramp_cap: f32) -> SplatRaw {
    let color = splat.color;
    var rgb: vec3f;
    if color.a > PARAM_EPS {
        rgb = color.rgb / color.a;
    } else {
        rgb = vec3(0.5);
    }

    return SplatRaw(
            splat.pos,
            log(max(splat.size * splat.scale, vec2(PARAM_EPS))),
            vec4f(rgb, color.a),
            log(max(splat_ramp_frac(splat, ramp_cap), vec2(PARAM_EPS))),
            splat.rot,
        );
}

fn splat_from_raw(raw: SplatRaw, ramp_cap: f32) -> Splat {
    let extent = exp(raw.extent);
    let ramp_frac = exp(raw.ramp);
    let size = 2.0 * ramp_cap / ramp_frac;
    let scale = extent * ramp_frac / (2.0 * ramp_cap);

    let color = raw.color;
    let rgb = color.rgb * color.a;

    return Splat(raw.pos, size, vec4f(rgb, color.a), scale, raw.rot);
}

fn sum_grad(idx: u32, splats_count: u32) -> Gradient {
    var total: Gradient;
    for(var copy_idx = 0u; copy_idx < GRAD_COPIES; copy_idx += 1u) {
        let g = grads[splats_count * copy_idx + idx];
        total.x += f32(g.x);
        total.y += f32(g.y);
        total.ext_x += f32(g.ext_x);
        total.ext_y += f32(g.ext_y);
        total.rot += f32(g.rot);
        total.r += f32(g.r);
        total.g += f32(g.g);
        total.b += f32(g.b);
        total.a += f32(g.a);
        total.ramp_x += f32(g.ramp_x);
        total.ramp_y += f32(g.ramp_y);
    }

    let sc = grad_scales(splats[idx], info.canvas.dims);
    total.x /= sc.lin.x;
    total.y /= sc.lin.y;
    total.ext_x /= sc.lin.x;
    total.ext_y /= sc.lin.y;
    total.rot /= sc.quad;
    total.r /= sc.quad;
    total.g /= sc.quad;
    total.b /= sc.quad;
    total.a /= sc.quad;
    total.ramp_x /= sc.ramp_norm.x;
    total.ramp_y /= sc.ramp_norm.y;
    return total;
}
