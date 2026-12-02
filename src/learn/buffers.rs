// SPDX-FileCopyrightText: 2026 Golden_Water
//
// SPDX-License-Identifier: MPL-2.0

use wgpu::{
    Buffer, BufferUsages, Extent3d, Texture, TextureDescriptor,
    TextureDimension, TextureFormat, TextureUsages,
};

use crate::{
    constants::{GRAD_COPIES, WG_SIZE},
    gpu::{GpuContext, GpuLayout},
    learn::{
        gpu_types::{self, Splat},
        redistribute,
    },
};

#[derive(Clone)]
pub struct Buffers {
    pub info: Buffer,
    pub reference: Texture,

    pub preprocess_reference_original: Texture,
    pub preprocess_blur_map: Texture,
    pub preprocess_blur_h_out: Texture,
    pub preprocess_blur_out: Texture,

    pub splat: SplatBuffers,

    /// clear every pass
    pub bin_counts: Buffer,
    pub bin_heads: Buffer,
    /// clear every pass
    pub bin_bump: Buffer,
    pub bin_overflow: Buffer,
    /// clear every pass
    pub bin_cursor: Buffer,

    pub bin_data: Buffer,

    pub pixels: Texture,
    pub log_transmittance: Texture,

    pub tile_loss: Buffer,
    pub loss_agg: Texture,
    pub loss_agg_temp_out: Texture,

    pub redistribute_min_pyramid: Buffer,
    pub redistribute_splat_moved: Buffer,
    pub redistribute_chunk_base: Buffer,
}

impl Buffers {
    pub fn new(
        gpu: &GpuContext,
        info: &gpu_types::Info,
        splat_capacity: u64,
        bin_capacity: u64,
    ) -> Self {
        let bin_count = info.tile_dims.element_product() as u64;
        let canvas_dims = info.canvas.dims;

        let canvas_extent = Extent3d {
            width: info.canvas.dims.x,
            height: info.canvas.dims.y,
            depth_or_array_layers: 1,
        };
        let create_canvas_texture =
            |label: &str, format: TextureFormat, usage: TextureUsages| {
                gpu.create_texture(&TextureDescriptor {
                    label: Some(label),
                    size: canvas_extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
            };

        let info = gpu.create_buffer(
            "info",
            gpu_types::Info::STRIDE,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        let reference = create_canvas_texture(
            "reference",
            TextureFormat::Rgba32Float,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        );

        let preprocess_reference_original = create_canvas_texture(
            "preprocess_reference_original",
            TextureFormat::Rgba32Float,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        );
        let preprocess_blur_map = create_canvas_texture(
            "preprocess_blur_map",
            TextureFormat::R16Uint,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        );
        let preprocess_blur_h_out = create_canvas_texture(
            "preprocess_blur_h_out",
            TextureFormat::Rgba32Float,
            TextureUsages::STORAGE_BINDING
                | TextureUsages::TEXTURE_BINDING,
        );
        let preprocess_blur_out = create_canvas_texture(
            "preprocess_blur_out",
            TextureFormat::Rgba32Float,
            TextureUsages::STORAGE_BINDING
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
        );

        let splat = Self::create_splat_buffers(gpu, splat_capacity);

        let bin_counts = gpu.create_buffer(
            "bin_counts",
            u32::STRIDE * bin_count,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        let bin_heads = gpu.create_buffer(
            "bin_heads",
            gpu_types::STRIDE_BIN_HEADER * bin_count,
            BufferUsages::STORAGE,
        );
        let bin_bump = gpu.create_buffer(
            "bin_bump",
            u32::STRIDE,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        let bin_overflow = gpu.create_buffer(
            "bin_overflow",
            gpu_types::BinOverflow::STRIDE,
            BufferUsages::STORAGE
                | BufferUsages::COPY_DST
                | BufferUsages::INDIRECT
                | BufferUsages::COPY_SRC,
        );
        let bin_cursor = gpu.create_buffer(
            "bin_cursor",
            u32::STRIDE * bin_count,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );

        let bin_data = Self::create_bin_data(gpu, bin_capacity);

        let pixels = create_canvas_texture(
            "pixels",
            TextureFormat::Rgba32Float,
            TextureUsages::STORAGE_BINDING
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
        );
        let log_transmittance = create_canvas_texture(
            "log_transmittance",
            TextureFormat::R32Float,
            TextureUsages::STORAGE_BINDING
                | TextureUsages::TEXTURE_BINDING,
        );

        let tile_loss = gpu.create_buffer(
            "tile_loss",
            f32::STRIDE * bin_count,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let loss_agg = create_canvas_texture(
            "loss_agg",
            TextureFormat::Rgba32Float,
            TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST,
        );
        let loss_agg_temp_out = create_canvas_texture(
            "loss_agg_temp_out",
            TextureFormat::Rgba32Float,
            TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
        );

        let redistribute_min_pyramid = gpu.create_buffer(
            "redistribute_min_pyramid",
            redistribute::pyramid_buffer_size(canvas_dims),
            BufferUsages::STORAGE,
        );
        let redistribute_splat_moved = gpu.create_buffer(
            "redistribute_splat_moved",
            u32::STRIDE * splat_capacity,
            BufferUsages::STORAGE,
        );
        let redistribute_chunk_base = gpu.create_buffer(
            "redistribute_chunk_base",
            u32::STRIDE
                * Self::redistribute_chunk_slot_count(splat_capacity),
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );

        Self {
            info,
            reference,
            preprocess_reference_original,
            preprocess_blur_map,
            preprocess_blur_h_out,
            preprocess_blur_out,
            splat,
            bin_counts,
            bin_heads,
            bin_bump,
            bin_overflow,
            bin_cursor,
            bin_data,
            pixels,
            log_transmittance,
            tile_loss,
            loss_agg,
            loss_agg_temp_out,
            redistribute_min_pyramid,
            redistribute_splat_moved,
            redistribute_chunk_base,
        }
    }

    pub fn create_splat_buffers(
        gpu: &GpuContext,
        capacity: u64,
    ) -> SplatBuffers {
        let splats = gpu.create_buffer(
            "splats",
            Splat::STRIDE * capacity,
            BufferUsages::STORAGE
                | BufferUsages::COPY_DST
                | BufferUsages::COPY_SRC,
        );
        let splat_caches = gpu.create_buffer(
            "splat_caches",
            gpu_types::STRIDE_SPLAT_CACHE * capacity,
            BufferUsages::STORAGE,
        );
        let gradients = gpu.create_buffer(
            "gradients",
            gpu_types::STRIDE_GRADIENT * capacity * GRAD_COPIES,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        let adam_moment1 = gpu.create_buffer(
            "adam_moment1",
            Splat::STRIDE * capacity,
            BufferUsages::STORAGE
                | BufferUsages::COPY_DST
                | BufferUsages::COPY_SRC,
        );
        let adam_moment2 = gpu.create_buffer(
            "adam_moment2",
            Splat::STRIDE * capacity,
            BufferUsages::STORAGE
                | BufferUsages::COPY_DST
                | BufferUsages::COPY_SRC,
        );
        let partition_out_splats = gpu.create_buffer(
            "partition_out_splats",
            Splat::STRIDE * capacity,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let partition_out_moment1 = gpu.create_buffer(
            "partition_out_moment1",
            Splat::STRIDE * capacity,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let partition_out_moment2 = gpu.create_buffer(
            "partition_out_moment2",
            Splat::STRIDE * capacity,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );

        SplatBuffers {
            splats,
            splat_caches,
            gradients,
            adam_moment1,
            adam_moment2,
            partition_out_splats,
            partition_out_moment1,
            partition_out_moment2,
        }
    }

    pub fn realloc_splats(
        &mut self,
        gpu: &GpuContext,
        new_capacity: u64,
    ) {
        tracing::debug!("realloc splats to {new_capacity}");
        let splat = Self::create_splat_buffers(gpu, new_capacity);

        let mut encoder =
            gpu.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("realloc splats"),
            });

        let copy_size = self.splat.splats.size().min(splat.splats.size());
        encoder.copy_buffer_to_buffer(
            &self.splat.splats,
            0,
            &splat.splats,
            0,
            copy_size,
        );

        let copy_size = self
            .splat
            .adam_moment1
            .size()
            .min(splat.adam_moment1.size());
        encoder.copy_buffer_to_buffer(
            &self.splat.adam_moment1,
            0,
            &splat.adam_moment1,
            0,
            copy_size,
        );

        let copy_size = self
            .splat
            .adam_moment2
            .size()
            .min(splat.adam_moment2.size());
        encoder.copy_buffer_to_buffer(
            &self.splat.adam_moment2,
            0,
            &splat.adam_moment2,
            0,
            copy_size,
        );

        gpu.submit([encoder.finish()]);

        self.splat = splat;
    }

    pub fn create_bin_data(
        gpu: &GpuContext,
        bin_capacity: u64,
    ) -> Buffer {
        gpu.create_buffer(
            "bin_data",
            u32::STRIDE * bin_capacity,
            BufferUsages::STORAGE,
        )
    }

    pub fn realloc_bin_data(
        &mut self,
        gpu: &GpuContext,
        new_capacity: u64,
    ) {
        tracing::debug!("realloc bin data to {new_capacity}");
        self.bin_data = Self::create_bin_data(gpu, new_capacity);
    }

    pub fn realloc_redistribute(
        &mut self,
        gpu: &GpuContext,
        new_capacity: u64,
    ) {
        tracing::debug!("realloc redistribute to {new_capacity}");
        self.redistribute_splat_moved = gpu.create_buffer(
            "redistribute_splat_moved",
            u32::STRIDE * new_capacity,
            BufferUsages::STORAGE,
        );
        self.redistribute_chunk_base = gpu.create_buffer(
            "redistribute_chunk_base",
            u32::STRIDE
                * Self::redistribute_chunk_slot_count(new_capacity),
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
    }

    fn redistribute_chunk_slot_count(capacity: u64) -> u64 {
        capacity.div_ceil(u64::from(WG_SIZE)) + 1
    }
}

#[derive(Clone)]
pub struct SplatBuffers {
    pub splats: Buffer,
    pub splat_caches: Buffer,

    /// clear every pass
    pub gradients: Buffer,

    pub adam_moment1: Buffer,
    pub adam_moment2: Buffer,

    pub partition_out_splats: Buffer,
    pub partition_out_moment1: Buffer,
    pub partition_out_moment2: Buffer,
}
