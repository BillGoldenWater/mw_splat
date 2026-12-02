// SPDX-FileCopyrightText: 2026 Golden_Water
//
// SPDX-License-Identifier: MPL-2.0

use wgpu::BindGroup;

use crate::{
    gpu::GpuContext,
    learn::{buffers::Buffers, pipelines::Pipelines},
};

pub struct BindGroups {
    pub base_ro: BindGroup,

    pub preprocess_blur_ro: BindGroup,
    pub preprocess_blur_h: BindGroup,
    pub preprocess_blur_v: BindGroup,

    pub splat: SplatBindGroups,

    pub bin_count: BindGroup,
    pub bin_alloc: BindGroup,
    pub bin_fill: BindGroup,
    pub bin_sort: BindGroup,

    pub bin_heads_ro: BindGroup,

    pub bin_data_ro: BindGroup,
    pub bin_data_rw: BindGroup,

    pub canvas_ro: BindGroup,
    pub canvas_rw: BindGroup,

    pub loss_agg_temp_out: BindGroup,

    pub redistribute: RedistributeBindGroups,
}

impl BindGroups {
    pub fn new(
        gpu: &GpuContext,
        pipelines: &Pipelines,
        buffers: &Buffers,
    ) -> Self {
        let reference_view =
            buffers.reference.create_view(&Default::default());
        let base_ro = gpu
            .bindgroup("base_ro", &pipelines.layout_base_ro)
            .push_entry_buffer(&buffers.info)
            .push_entry_texture_view(&reference_view)
            .build();

        let reference_original_view = buffers
            .preprocess_reference_original
            .create_view(&Default::default());
        let blur_map_view =
            buffers.preprocess_blur_map.create_view(&Default::default());
        let blur_h_out_view = buffers
            .preprocess_blur_h_out
            .create_view(&Default::default());
        let blur_out_view =
            buffers.preprocess_blur_out.create_view(&Default::default());

        let preprocess_blur_ro = gpu
            .bindgroup(
                "preprocess_blur_ro",
                &pipelines.layout_preprocess_blur_ro,
            )
            .push_entry_texture_view(&reference_original_view)
            .push_entry_texture_view(&blur_map_view)
            .build();
        let preprocess_blur_h = gpu
            .bindgroup(
                "preprocess_blur_h",
                &pipelines.layout_preprocess_blur_h,
            )
            .push_entry_texture_view(&blur_h_out_view)
            .build();
        let preprocess_blur_v = gpu
            .bindgroup(
                "preprocess_blur_v",
                &pipelines.layout_preprocess_blur_v,
            )
            .push_entry_texture_view(&blur_h_out_view)
            .push_entry_texture_view(&blur_out_view)
            .build();

        let splat =
            Self::create_splat_bind_groups(gpu, pipelines, buffers);

        let bin_count = gpu
            .bindgroup("bin_count", &pipelines.layout_bin_count)
            .push_entry_buffer(&buffers.bin_counts)
            .build();
        let bin_alloc = gpu
            .bindgroup("bin_alloc", &pipelines.layout_bin_alloc)
            .push_entry_buffer(&buffers.bin_counts)
            .push_entry_buffer(&buffers.bin_heads)
            .push_entry_buffer(&buffers.bin_bump)
            .push_entry_buffer(&buffers.bin_overflow)
            .build();
        let bin_fill = gpu
            .bindgroup("bin_fill", &pipelines.layout_bin_fill)
            .push_entry_buffer(&buffers.bin_heads)
            .push_entry_buffer(&buffers.bin_cursor)
            .build();
        let bin_sort = gpu
            .bindgroup("bin_sort", &pipelines.layout_bin_sort)
            .push_entry_buffer(&buffers.bin_heads)
            .build();

        let bin_heads_ro = gpu
            .bindgroup("bin_heads_ro", &pipelines.layout_bin_heads_ro)
            .push_entry_buffer(&buffers.bin_heads)
            .build();

        let (bin_data_ro, bin_data_rw) =
            Self::create_bin_data(gpu, pipelines, buffers);

        let pixels_view = buffers.pixels.create_view(&Default::default());
        let log_transmittance_view =
            buffers.log_transmittance.create_view(&Default::default());
        let loss_agg_view =
            buffers.loss_agg.create_view(&Default::default());
        let canvas_ro = gpu
            .bindgroup("canvas_ro", &pipelines.layout_canvas_ro)
            .push_entry_texture_view(&pixels_view)
            .push_entry_texture_view(&log_transmittance_view)
            .push_entry_texture_view(&loss_agg_view)
            .build();
        let canvas_rw = gpu
            .bindgroup("canvas_rw", &pipelines.layout_canvas_rw)
            .push_entry_texture_view(&pixels_view)
            .push_entry_texture_view(&log_transmittance_view)
            .build();

        let loss_agg_temp_out_view =
            buffers.loss_agg_temp_out.create_view(&Default::default());
        let loss_agg_temp_out = gpu
            .bindgroup(
                "loss_agg_temp_out",
                &pipelines.layout_loss_agg_temp_out,
            )
            .push_entry_texture_view(&loss_agg_temp_out_view)
            .build();

        let redistribute =
            Self::create_redistribute(gpu, pipelines, buffers);

        Self {
            base_ro,
            preprocess_blur_ro,
            preprocess_blur_h,
            preprocess_blur_v,
            splat,
            bin_count,
            bin_alloc,
            bin_fill,
            bin_sort,
            bin_heads_ro,
            bin_data_ro,
            bin_data_rw,
            canvas_ro,
            canvas_rw,
            loss_agg_temp_out,
            redistribute,
        }
    }

    pub fn create_splat_bind_groups(
        gpu: &GpuContext,
        pipelines: &Pipelines,
        buffers: &Buffers,
    ) -> SplatBindGroups {
        let splats_ro = gpu
            .bindgroup("splats_ro", &pipelines.layout_splats_ro)
            .push_entry_buffer(&buffers.splat.splats)
            .push_entry_buffer(&buffers.splat.splat_caches)
            .build();
        let splats_adam = gpu
            .bindgroup("splats_adam", &pipelines.layout_splats_adam)
            .push_entry_buffer(&buffers.splat.splats)
            .build();
        let splats_redistribute = gpu
            .bindgroup(
                "splats_redistribute",
                &pipelines.layout_splats_redistribute,
            )
            .push_entry_buffer(&buffers.splat.splats)
            .build();
        let splats_cache_fill = gpu
            .bindgroup(
                "splats_cache_fill",
                &pipelines.layout_splats_cache_fill,
            )
            .push_entry_buffer(&buffers.splat.splats)
            .push_entry_buffer(&buffers.splat.splat_caches)
            .build();
        let learn_backward = gpu
            .bindgroup("learn_backward", &pipelines.layout_learn_backward)
            .push_entry_buffer(&buffers.splat.gradients)
            .push_entry_buffer(&buffers.tile_loss)
            .build();
        let learn_gradients_ro = gpu
            .bindgroup(
                "learn_gradients_ro",
                &pipelines.layout_learn_gradients_ro,
            )
            .push_entry_buffer(&buffers.splat.gradients)
            .build();
        let adam_ro = gpu
            .bindgroup("adam_ro", &pipelines.layout_adam_ro)
            .push_entry_buffer(&buffers.splat.adam_moment1)
            .push_entry_buffer(&buffers.splat.adam_moment2)
            .build();
        let adam_rw = gpu
            .bindgroup("adam_rw", &pipelines.layout_adam_rw)
            .push_entry_buffer(&buffers.splat.adam_moment1)
            .push_entry_buffer(&buffers.splat.adam_moment2)
            .build();

        SplatBindGroups {
            splats_ro,
            splats_adam,
            splats_redistribute,
            splats_cache_fill,
            learn_backward,
            learn_gradients_ro,
            adam_ro,
            adam_rw,
        }
    }

    pub fn recreate_splats(
        &mut self,
        gpu: &GpuContext,
        pipelines: &Pipelines,
        buffers: &Buffers,
    ) {
        self.splat =
            Self::create_splat_bind_groups(gpu, pipelines, buffers);
    }

    pub fn create_bin_data(
        gpu: &GpuContext,
        pipelines: &Pipelines,
        buffers: &Buffers,
    ) -> (BindGroup, BindGroup) {
        let bin_data_ro = gpu
            .bindgroup("bin_data_ro", &pipelines.layout_bin_data_ro)
            .push_entry_buffer(&buffers.bin_data)
            .build();
        let bin_data_rw = gpu
            .bindgroup("bin_data_rw", &pipelines.layout_bin_data_rw)
            .push_entry_buffer(&buffers.bin_data)
            .build();
        (bin_data_ro, bin_data_rw)
    }

    pub fn recreate_bin_data(
        &mut self,
        gpu: &GpuContext,
        pipelines: &Pipelines,
        buffers: &Buffers,
    ) {
        let (bin_data_ro, bin_data_rw) =
            Self::create_bin_data(gpu, pipelines, buffers);
        self.bin_data_ro = bin_data_ro;
        self.bin_data_rw = bin_data_rw;
    }

    pub fn create_redistribute(
        gpu: &GpuContext,
        pipelines: &Pipelines,
        buffers: &Buffers,
    ) -> RedistributeBindGroups {
        let build = gpu
            .bindgroup(
                "redistribute_build",
                &pipelines.layout_redistribute_build,
            )
            .push_entry_buffer(&buffers.redistribute_min_pyramid)
            .build();
        let r#move = gpu
            .bindgroup(
                "redistribute_move",
                &pipelines.layout_redistribute_move,
            )
            .push_entry_buffer(&buffers.redistribute_min_pyramid)
            .push_entry_buffer(&buffers.redistribute_splat_moved)
            .push_entry_buffer(&buffers.redistribute_chunk_base)
            .build();
        let partition_scan = gpu
            .bindgroup(
                "redistribute_partition_scan",
                &pipelines.layout_redistribute_partition_scan,
            )
            .push_entry_buffer(&buffers.redistribute_chunk_base)
            .build();
        let partition_scatter = gpu
            .bindgroup(
                "redistribute_partition_scatter",
                &pipelines.layout_redistribute_partition_scatter,
            )
            .push_entry_buffer(&buffers.redistribute_splat_moved)
            .push_entry_buffer(&buffers.redistribute_chunk_base)
            .push_entry_buffer(&buffers.splat.partition_out_splats)
            .push_entry_buffer(&buffers.splat.partition_out_moment1)
            .push_entry_buffer(&buffers.splat.partition_out_moment2)
            .build();

        RedistributeBindGroups {
            build,
            r#move,
            partition_scan,
            partition_scatter,
        }
    }

    pub fn recreate_redistribute(
        &mut self,
        gpu: &GpuContext,
        pipelines: &Pipelines,
        buffers: &Buffers,
    ) {
        self.redistribute =
            Self::create_redistribute(gpu, pipelines, buffers);
    }
}

pub struct RedistributeBindGroups {
    pub build: BindGroup,
    pub r#move: BindGroup,
    pub partition_scan: BindGroup,
    pub partition_scatter: BindGroup,
}

pub struct SplatBindGroups {
    pub splats_ro: BindGroup,
    pub splats_adam: BindGroup,
    pub splats_redistribute: BindGroup,
    pub splats_cache_fill: BindGroup,

    pub learn_backward: BindGroup,
    pub learn_gradients_ro: BindGroup,

    pub adam_ro: BindGroup,
    pub adam_rw: BindGroup,
}
