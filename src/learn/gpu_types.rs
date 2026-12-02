// SPDX-FileCopyrightText: 2026 Golden_Water
//
// SPDX-License-Identifier: MPL-2.0

use std::{fmt::Write, time::Duration};

use eframe::egui;
use glam::{UVec2, UVec4, Vec2, Vec4};
use wgpu::Extent3d;

use crate::{
    gpu::{GpuContext, align_to},
    ir,
};

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(16))]
pub struct Info {
    // offset  0, size 48, align 16
    pub canvas: Canvas,
    // offset 48, size 8, align 8
    pub tile_dims: UVec2,
    // offset 56, size 24, align 4
    pub lr: Lr,
    // offset 80, size 4, align 4
    pub splats_count: u32,
    // offset 84, size 12 (align 16)
    pub _pad: [u8; 12],
}

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(16))]
pub struct Canvas {
    // offset  0, size 8, align 8
    pub dims: UVec2,
    // offset  8, size 8, align 8
    pub dimsf: Vec2,
    // offset 16, size 4, align 4
    pub ramp_cap: f32,
    // offset 20, size 12
    pub _pad: [u8; 12],
    // offset 32, size 16, align 16
    pub background: Vec4,
}

impl Info {
    pub fn canvas_extent3d(&self) -> Extent3d {
        Extent3d {
            width: self.canvas.dims.x,
            height: self.canvas.dims.y,
            depth_or_array_layers: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(4))]
pub struct Lr {
    pub position: f32,
    pub size: f32,
    pub rotation: f32,
    pub color: f32,
    pub alpha: f32,
    pub scale: f32,
}

impl Default for Lr {
    fn default() -> Self {
        Self {
            position: 1.0,
            size: 0.05,
            rotation: 0.02,
            color: 0.01,
            alpha: 0.01,
            scale: 0.05,
        }
    }
}

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(16))]
pub struct Splat {
    // offset 0, size 8, align 8
    pub pos: Vec2,
    // offset 8, size 8, align 8
    pub size: Vec2,
    // offset 16, size 16, align 16
    pub color: Vec4,
    // offset 32, size 8, align 8
    pub scale: Vec2,
    // offset 40, size 4, align 4
    pub rot: f32,
    // offset 44
    pub _pad: [u8; 4],
}

impl From<&ir::Splat> for Splat {
    fn from(value: &ir::Splat) -> Self {
        let ir::Splat {
            pos,
            size,
            rot,
            color,
            scale,
        } = *value;

        Self {
            pos,
            size,
            color,
            scale,
            rot,
            _pad: Default::default(),
        }
    }
}

impl From<ir::Splat> for Splat {
    fn from(value: ir::Splat) -> Self {
        Self::from(&value)
    }
}

impl From<Splat> for ir::Splat {
    fn from(value: Splat) -> Self {
        let Splat {
            pos,
            size,
            color,
            scale,
            rot,
            _pad: _,
        } = value;

        Self {
            pos,
            size,
            rot,
            color,
            scale,
        }
    }
}

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(16))]
pub struct BinOverflow {
    // offset 0, size 4, align 4
    pub overflow: u32,
    // offset 4, size 4, align 4
    pub iter_num: u32,
    // offset 8, size 8, align 1
    pub _pad: [u8; 8],
    // offset 16, size 16, align 16
    pub i_bin_fill: UVec4,
    pub i_bin_sort: UVec4,
    pub i_splats_cache_fill: UVec4,
    pub i_render: UVec4,
    pub i_loss_agg: UVec4,
    pub i_learn_backward: UVec4,
    pub i_learn_adam: UVec4,
}

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(4))]
pub struct ImmBinAlloc {
    pub iter_num: u32,
}

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(4))]
pub struct ImmAdam {
    pub lr_scale: f32,
}

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(4))]
pub struct ImmRedistributeBuild {
    pub level: u32,
}

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(4))]
pub struct ImmRedistributeMove {
    pub seed: u32,
}

pub const STRIDE_SPLAT_CACHE: u64 = align_to(4 + 4 + 8 + 8, 8);
pub const STRIDE_BIN_HEADER: u64 = align_to(4 + 4, 4);
pub const STRIDE_GRADIENT: u64 = align_to(4 * 11, 4);

macro_rules! timestamps {
    ($name:ident; $($field:ident),* $(,)?) => {
        #[derive(
            Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default,
        )]
        #[repr(C, align(8))]
        pub struct $name {
            pub begin: u64,
            $(pub $field: u64),*
        }

        impl $name {
            pub fn normalized(mut self, gpu: &GpuContext) -> Self {
                let period = gpu.queue().get_timestamp_period();

                $(
                    self.$field =
                        self.$field.saturating_sub(self.begin);
                )*
                self.begin = 0;

                let mut prev = 0;
                $(
                    let cur = self.$field;
                    self.$field = self.$field.saturating_sub(prev);
                    prev = cur;
                )*
                let _ = prev;

                $(
                    self.$field =
                        (self.$field as f32 * period) as u64;
                )*

                self
            }

            /// assume normalized
            pub fn log(&self, iter_num: u32) {
                let mut out = String::with_capacity(300);
                let mut total = 0;

                $(
                    let dur = Duration::from_nanos(self.$field);
                    let name = stringify!($field);
                    write!(out, " {name}={dur:.2?}").unwrap();
                    total += self.$field;
                )*

                let dur = Duration::from_nanos(total);
                tracing::debug!(
                    "{} durations({iter_num}={dur:.2?}):{out}",
                    stringify!($name)
                );
            }

            /// assume normalized
            pub fn ui(&self, ui: &mut egui::Ui, grid: bool) {
                let row =
                    |ui: &mut egui::Ui, name: &str, value: String| {
                        if grid {
                            ui.label(name);
                            ui.label(value);
                            ui.end_row();
                        } else {
                            ui.label(format!("{name}={value}"));
                        }
                    };

                let mut total = 0;
                $(
                    let dur = Duration::from_nanos(self.$field);
                    row(ui, stringify!($field), format!("{dur:.2?}"));
                    total += self.$field;
                )*

                let dur = Duration::from_nanos(total);
                row(ui, "total", format!("{dur:.2?}"));
            }
        }
    };
}

timestamps!(
    LearnTimestamps;
    bin_count,
    bin_alloc,
    bin_fill,
    bin_sort,
    splats_cache_fill,
    render,
    loss_agg,
    learn_backward,
    learn_adam,
);

timestamps!(
    RedistributeTimestamps;
    redistribute_build,
    redistribute_move,
    redistribute_partition_scan,
    redistribute_partition_scatter,
);
