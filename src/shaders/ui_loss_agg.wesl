/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

import package::libs::ui_types::ImmSubView;

var<immediate> imm: ImmSubView;

@group(0) @binding(0)
var pixels_sampler: sampler;
@group(0) @binding(3)
var loss_agg: texture_2d<f32>;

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
    let loss = textureSample(loss_agg, pixels_sampler, in.uv).x;
    return vec4f(vec3f(pow(loss, 1. / 4.)), 1.);
}
