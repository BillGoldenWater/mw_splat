/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

import package::libs::constants::WG_SIZE;

fn hash(a: u32, b: u32) -> f32 {
    var h = (a * 747796405u) ^ ((b + 1u) * 2891336453u);
    h = (h ^ (h >> 16u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    return f32((h ^ (h >> 16u)) & 0xffffffu) / 16777216.0;
}

fn chunk_count(splats_count: u32) -> u32 {
    return (splats_count + WG_SIZE - 1u) / WG_SIZE;
}

fn levels_count(canvas_dims: vec2u) -> u32 {
    let longest_side = max(max(canvas_dims.x, canvas_dims.y), 2u);
    return firstLeadingBit(longest_side - 1u) / 2u + 1u;
}

fn level_block_size(level: u32) -> u32 {
    return 1u << (2u * level);
}

fn level_dims(canvas_dims: vec2u, level: u32) -> vec2u {
    let block_size = level_block_size(level);
    return (canvas_dims + vec2u(block_size - 1u)) / block_size;
}

struct LevelInfo {
    dims: vec2u,
    offset: u32,
}

fn level_info(canvas_dims: vec2u, level: u32) -> LevelInfo {
    var offset = 0u;
    for(var prev_level = 1u; prev_level < level; prev_level++) {
        let prev_dims = level_dims(canvas_dims, prev_level);
        offset += prev_dims.x * prev_dims.y;
    }
    return LevelInfo(level_dims(canvas_dims, level), offset);
}


