/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

import package::libs::types::Info;
import package::libs::redistribute::chunk_count;

@group(0) @binding(0)
var<storage, read> info: Info;

@group(1) @binding(0)
var<storage, read_write> chunk_base: array<u32>;

@compute @workgroup_size(1)
fn redistribute_partition_scan() {
    let chunk_num = chunk_count(info.splats_count);

    var base = 0u;
    for(var chunk = 0u; chunk < chunk_num; chunk++) {
        let count = chunk_base[chunk];
        chunk_base[chunk] = base;
        base += count;
    }

    chunk_base[chunk_num] = base;
}
