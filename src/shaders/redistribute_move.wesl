/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

import package::libs::types::{Info, Splat, SplatRaw};
import package::libs::redistribute::{hash, level_block_size, level_dims, level_info, levels_count};
import package::libs::constants::WG_SIZE;

@group(0) @binding(0)
var<storage, read> info: Info;
@group(0) @binding(1)
var reference: texture_2d<f32>;

@group(1) @binding(0)
var<storage, read_write> splats: array<Splat>;

@group(2) @binding(0)
var<storage, read> min_pyramid: array<f32>;
@group(2) @binding(1)
var<storage, read_write> splat_moved: array<u32>;
@group(2) @binding(2)
var<storage, read_write> chunk_base: array<atomic<u32>>;

@group(3) @binding(0)
var<storage, read_write> moment1: array<SplatRaw>;
@group(3) @binding(1)
var<storage, read_write> moment2: array<SplatRaw>;

@group(4) @binding(2)
var loss_agg: texture_2d<f32>;

struct Imm {
    seed: u32,
}
var<immediate> imm: Imm;

const DONOR_MARGIN: f32 = 0.08;
const MOVE_RATE: f32 = 0.1;
const LOSS_BLOCK_LEVEL: u32 = 3u;

fn block_loss(pos: vec2f) -> f32 {
    let grid = level_info(info.canvas.dims, LOSS_BLOCK_LEVEL);
    let block = level_block_size(LOSS_BLOCK_LEVEL);
    let node = min(vec2u(pos) / block, grid.dims - 1u);
    let area = min(vec2u(block), info.canvas.dims - node * block);
    return min_pyramid[grid.offset + node.y * grid.dims.x + node.x] / f32(area.x * area.y);
}

fn draws_nothing(splat: Splat) -> bool {
    let sample_pos = vec2u(clamp(splat.pos, vec2f(0.5), info.canvas.dimsf - 0.5));
    return splat.color.w <= 0.0 || textureLoad(reference, sample_pos, 0).a <= 0.0;
}

fn sample_destination(rand: f32, total_loss: f32) -> vec2f {
    var remaining_loss = rand * total_loss;
    var node = vec2u(0u);
    var offset = arrayLength(&min_pyramid) - 1u;

    for(var level = levels_count(info.canvas.dims); level > 0u; level--) {
        let child_level = level - 1u;
        let child_dims = level_dims(info.canvas.dims, child_level);
        let child_offset = offset - child_dims.x * child_dims.y;
        let child_base = node * 4u;

        var picked = child_base;
        for(var sub_idx = 0u; sub_idx < 16u; sub_idx++) {
            let child = child_base + vec2u(sub_idx % 4, sub_idx / 4);
            if any(child >= child_dims) {
                continue;
            }

            var sub_loss_min = textureLoad(loss_agg, child, 0).x;
            if child_level > 0u {
                sub_loss_min = min_pyramid[child_offset + child.y * child_dims.x + child.x];
            }

            if remaining_loss < sub_loss_min {
                picked = child;
                break;
            }

            remaining_loss -= sub_loss_min;
        }

        node = picked;
        offset = child_offset;
    }

    return vec2f(node) + 0.5;
}

@compute @workgroup_size(WG_SIZE)
fn redistribute_move(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(num_workgroups) wg_num: vec3u,
) {
    let splat_idx = id.x + id.y * WG_SIZE * wg_num.x;
    if splat_idx >= info.splats_count {
        return;
    }

    let total_loss = min_pyramid[arrayLength(&min_pyramid) - 1u];
    if total_loss <= 0.0 {
        splat_moved[splat_idx] = 0u;
        return;
    }
    let mean_loss = total_loss / (info.canvas.dimsf.x * info.canvas.dimsf.y);

    let splat = &splats[splat_idx];
    let own_loss = block_loss(splat.pos);
    let redundancy = max(1.0 - own_loss / mean_loss * (1.0 + DONOR_MARGIN), 0.0);
    let dead = draws_nothing(*splat);

    let is_donor = hash(splat_idx, imm.seed) < redundancy * redundancy * MOVE_RATE;
    let should_move = dead || is_donor;
    if !should_move {
        splat_moved[splat_idx] = 0u;
        return;
    }

    let destination = sample_destination(hash(splat_idx, imm.seed + 101u), total_loss);
    let destination_loss = block_loss(destination);
    if destination_loss <= own_loss && !dead {
        splat_moved[splat_idx] = 0u;
        return;
    }

    let loss_mass = total_loss / f32(info.splats_count);
    let extent = min(sqrt(loss_mass / max(destination_loss, 1e-30)), length(info.canvas.dimsf));
    let size = 2.0 * info.canvas.ramp_cap;

    splat.pos = destination;
    splat.color = textureLoad(reference, vec2u(destination), 0);
    splat.rot = 0.0;
    splat.size = vec2f(size);
    splat.scale = vec2f(extent / size);

    splat_moved[splat_idx] = 1u;

    atomicAdd(&chunk_base[splat_idx / WG_SIZE], 1u);

    moment1[splat_idx] = SplatRaw();
    moment2[splat_idx] = SplatRaw();
}
