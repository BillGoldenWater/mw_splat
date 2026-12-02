/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

import package::libs::preprocess_blur::{blur_radius, blur_sigma, blur_weight};
import package::libs::constants::WG_SIZE_2D;

@group(0) @binding(1)
var preprocess_blur_map: texture_2d<u32>;

@group(1) @binding(0)
var preprocess_blur_h_out: texture_2d<f32>;
@group(1) @binding(1)
var preprocess_blur_out: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(WG_SIZE_2D, WG_SIZE_2D)
fn preprocess_blur_v(@builtin(global_invocation_id) id: vec3u) {
    let dims = textureDimensions(preprocess_blur_map);
    if any(id.xy >= dims) {
        return;
    }

    let radius = blur_radius(textureLoad(preprocess_blur_map, id.xy, 0).x, dims.y - 1u);
    if radius == 0u {
        textureStore(preprocess_blur_out, id.xy, textureLoad(preprocess_blur_h_out, id.xy, 0));
        return;
    }

    let sigma = blur_sigma(radius);
    var sum = vec4f(0.0);
    var total = 0.0;
    for(var offset = -i32(radius); offset <= i32(radius); offset++) {
        let y = u32(clamp(i32(id.y) + offset, 0, i32(dims.y) - 1));
        let weight = blur_weight(offset, sigma);
        sum += textureLoad(preprocess_blur_h_out, vec2u(id.x, y), 0) * weight;
        total += weight;
    }
    textureStore(preprocess_blur_out, id.xy, sum / total);
}
