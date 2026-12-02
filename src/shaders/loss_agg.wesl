/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

import package::libs::types::Info;
import package::libs::loss::loss;
import package::libs::constants::WG_SIZE_2D;

@group(0) @binding(0)
var<storage, read> info: Info;
@group(0) @binding(1)
var reference: texture_2d<f32>;

@group(1) @binding(0)
var pixels: texture_2d<f32>;
@group(1) @binding(2)
var loss_agg_prev: texture_2d<f32>;

@group(2) @binding(0)
var loss_agg_temp_out: texture_storage_2d<rgba32float, write>;

const LOSS_MIX: f32 = 0.03125;

@compute @workgroup_size(WG_SIZE_2D, WG_SIZE_2D)
fn loss_agg(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= info.canvas.dims) {
        return;
    }

    let value = textureLoad(pixels, id.xy, 0);
    let expected = textureLoad(reference, id.xy, 0);
    let loss = loss(value, expected);

    let prev = textureLoad(loss_agg_prev, id.xy, 0);
    textureStore(loss_agg_temp_out, id.xy,
            vec4f(min(loss, prev.r), mix(prev.g, loss, LOSS_MIX), 0.0, 0.0));
}
