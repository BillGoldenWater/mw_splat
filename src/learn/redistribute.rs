// SPDX-FileCopyrightText: 2026 Golden_Water
//
// SPDX-License-Identifier: MPL-2.0

use glam::UVec2;

use crate::{gpu::GpuLayout, utils::glam_ext::UVec2Ext as _};

pub fn pyramid_levels_count(dims: UVec2) -> u32 {
    (dims.max_element().max(2) - 1).ilog2() / 2 + 1
}

pub fn pyramid_level_dims(dims: UVec2, level: u32) -> UVec2 {
    dims.div_ceil(4u32.saturating_pow(level))
}

pub fn pyramid_level_region_count(dims: UVec2, level: u32) -> u32 {
    pyramid_level_dims(dims, level).element_product()
}

pub fn pyramid_buffer_size(dims: UVec2) -> u64 {
    (1..=pyramid_levels_count(dims))
        .map(|level| u64::from(pyramid_level_region_count(dims, level)))
        .sum::<u64>()
        * f32::STRIDE
}
