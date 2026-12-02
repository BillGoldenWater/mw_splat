/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

import package::libs::ui_types::ImmSubView;
import package::libs::loss::loss;

var<immediate> imm: ImmSubView;

@group(0) @binding(0)
var pixels_sampler: sampler;
@group(0) @binding(1)
var pixels: texture_2d<f32>;
@group(0) @binding(2)
var reference: texture_2d<f32>;

struct Out {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

const uvs = array<vec2f, 6>(
        vec2f(0.0, 0.0),
        vec2f(1.0, 0.0),
        vec2f(1.0, 1.0),
        vec2f(0.0, 0.0),
        vec2f(1.0, 1.0),
        vec2f(0.0, 1.0),
    );

@vertex
fn vs_main(@builtin(vertex_index) v_i: u32) -> Out {
    let range = imm.end - imm.start;
    let vertex = imm.start + range * uvs[v_i];

    var out: Out;
    out.pos = vec4f(vertex, 0.0, 1.0);
    out.uv = uvs[v_i];
    return out;
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4f {
    let value = textureSample(pixels, pixels_sampler, in.uv);
    let tgt = textureSample(reference, pixels_sampler, in.uv);
    let l = loss(value, tgt);
    return vec4f(vec3f(pow(l, 1. / 4.)), 1.);
}
