/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

import package::libs::constants::WG_SIZE_2D;
import package::libs::redistribute::level_info;

@group(0) @binding(0)
var<storage, read_write> min_pyramid: array<f32>;

@group(1) @binding(2)
var loss_agg: texture_2d<f32>;

struct Imm {
    level: u32,
}
var<immediate> imm: Imm;

@compute @workgroup_size(WG_SIZE_2D, WG_SIZE_2D)
fn redistribute_build(@builtin(global_invocation_id) id: vec3u) {
    let canvas_dims = textureDimensions(loss_agg);
    let src = level_info(canvas_dims, imm.level - 1);
    let dst = level_info(canvas_dims, imm.level);
    if any(id.xy >= dst.dims) {
        return;
    }

    var sum = 0.;
    for(var j = 0u; j < 4u; j++) {
        for(var i = 0u; i < 4u; i++) {
            let px = id.xy * 4u + vec2u(i, j);
            if any(px >= src.dims) {
                continue;
            }
            if imm.level == 1u {
                sum += textureLoad(loss_agg, px, 0).x;
            } else {
                let src_idx = src.offset + px.y * src.dims.x + px.x;
                sum += min_pyramid[src_idx];
            }
        }
    }

    min_pyramid[dst.offset + id.y * dst.dims.x + id.x] = sum;
}
