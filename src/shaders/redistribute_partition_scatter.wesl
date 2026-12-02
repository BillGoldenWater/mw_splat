/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

import package::libs::types::{Info, Splat, SplatRaw};
import package::libs::constants::WG_SIZE;
import package::libs::redistribute::chunk_count;

@group(0) @binding(0)
var<storage, read> info: Info;

@group(1) @binding(0)
var<storage, read> splat_moved: array<u32>;
@group(1) @binding(1)
var<storage, read> chunk_base: array<u32>;
@group(1) @binding(2)
var<storage, read_write> partition_out_splats: array<Splat>;
@group(1) @binding(3)
var<storage, read_write> partition_out_moment1: array<SplatRaw>;
@group(1) @binding(4)
var<storage, read_write> partition_out_moment2: array<SplatRaw>;

@group(2) @binding(0)
var<storage, read> splats: array<Splat>;

@group(3) @binding(0)
var<storage, read> moment1: array<SplatRaw>;
@group(3) @binding(1)
var<storage, read> moment2: array<SplatRaw>;

var<workgroup> wg_splat_moved: array<u32, WG_SIZE>;

@compute @workgroup_size(WG_SIZE)
fn redistribute_partition_scatter(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(num_workgroups) wg_num: vec3u,
    @builtin(local_invocation_index) l_ii: u32,
) {
    let splat_idx = id.x + id.y * WG_SIZE * wg_num.x;
    var flag = 0u;
    if splat_idx < info.splats_count && splat_moved[splat_idx] != 0u {
        flag = 1u;
    }

    wg_splat_moved[l_ii] = flag;
    workgroupBarrier();
    for(var depth = 1u; depth < WG_SIZE; depth <<= 1) {
        var value = 0u;
        if l_ii >= depth {
            value = wg_splat_moved[l_ii - depth];
        }
        workgroupBarrier();
        if l_ii >= depth {
            wg_splat_moved[l_ii] += value;
        }
        workgroupBarrier();
    }
    let before = wg_splat_moved[l_ii] - flag;

    if splat_idx >= info.splats_count {
        return;
    }

    let chunk = splat_idx / WG_SIZE;
    let base = chunk_base[chunk];
    var dest = chunk * WG_SIZE - base + l_ii - before;
    if flag != 0u {
        dest = info.splats_count - chunk_base[chunk_count(info.splats_count)] + base + before;
    }

    partition_out_splats[dest] = splats[splat_idx];
    partition_out_moment1[dest] = moment1[splat_idx];
    partition_out_moment2[dest] = moment2[splat_idx];
}
