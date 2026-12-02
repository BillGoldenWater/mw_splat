/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

fn blur_radius(kernel_size: u32, limit: u32) -> u32 {
    return min(kernel_size / 2u, limit);
}

fn blur_sigma(radius: u32) -> f32 {
    return f32(radius) / 3.0;
}

fn blur_weight(offset: i32, sigma: f32) -> f32 {
    let x = f32(offset);
    return exp(-(x * x) / (2.0 * sigma * sigma));
}
