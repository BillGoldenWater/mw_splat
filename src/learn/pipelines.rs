// SPDX-FileCopyrightText: 2026 Golden_Water
//
// SPDX-License-Identifier: MPL-2.0

use wgpu::{
    BindGroupLayout, ComputePipeline, TextureFormat, TextureSampleType,
};

use crate::{
    gpu::{GpuContext, GpuLayout},
    learn::gpu_types::{
        ImmAdam, ImmBinAlloc, ImmRedistributeBuild, ImmRedistributeMove,
    },
};

pub struct Pipelines {
    // info, reference
    pub layout_base_ro: BindGroupLayout,

    // reference original, blur map
    pub layout_preprocess_blur_ro: BindGroupLayout,
    // blur h out
    pub layout_preprocess_blur_h: BindGroupLayout,
    // blur h out, blur out
    pub layout_preprocess_blur_v: BindGroupLayout,

    // splats, splats cache
    pub layout_splats_ro: BindGroupLayout,
    pub layout_splats_adam: BindGroupLayout,
    pub layout_splats_redistribute: BindGroupLayout,
    pub layout_splats_cache_fill: BindGroupLayout,

    pub layout_bin_count: BindGroupLayout,
    pub layout_bin_alloc: BindGroupLayout,
    pub layout_bin_fill: BindGroupLayout,
    pub layout_bin_sort: BindGroupLayout,

    pub layout_bin_heads_ro: BindGroupLayout,

    pub layout_bin_data_ro: BindGroupLayout,
    pub layout_bin_data_rw: BindGroupLayout,

    // pixels, log transmittance, loss agg
    pub layout_canvas_ro: BindGroupLayout,
    // pixels, log transmittance
    pub layout_canvas_rw: BindGroupLayout,

    // loss agg temp out
    pub layout_loss_agg_temp_out: BindGroupLayout,

    // gradients, loss
    pub layout_learn_backward: BindGroupLayout,
    // gradients
    pub layout_learn_gradients_ro: BindGroupLayout,

    // moment1, moment2
    pub layout_adam_ro: BindGroupLayout,
    pub layout_adam_rw: BindGroupLayout,

    // min pyramid
    pub layout_redistribute_build: BindGroupLayout,
    // min pyramid, splat moved, chunk base
    pub layout_redistribute_move: BindGroupLayout,
    // chunk base
    pub layout_redistribute_partition_scan: BindGroupLayout,
    // splat moved, chunk base,
    // partition out splats, partition out moment1, partition out moment2
    pub layout_redistribute_partition_scatter: BindGroupLayout,

    pub preprocess_blur_h: ComputePipeline,
    pub preprocess_blur_v: ComputePipeline,

    pub bin_count: ComputePipeline,
    pub bin_alloc: ComputePipeline,
    // bin_fill, bin_sort, splats_cache_fill,
    // render, learn_backward, learn_adam
    // gated by bin_alloc
    pub bin_fill: ComputePipeline,
    pub bin_sort: ComputePipeline,

    pub splats_cache_fill: ComputePipeline,

    pub render: ComputePipeline,

    pub loss_agg: ComputePipeline,

    pub learn_backward: ComputePipeline,
    pub learn_adam: ComputePipeline,

    pub redistribute_build: ComputePipeline,
    pub redistribute_move: ComputePipeline,
    pub redistribute_partition_scan: ComputePipeline,
    pub redistribute_partition_scatter: ComputePipeline,
}

impl Pipelines {
    pub fn new(gpu: &GpuContext) -> Self {
        let layout_base_ro = gpu
            .bindgroup_layout("base_ro")
            .push_buffer_storage(true, None)
            .push_texture_2d(TextureSampleType::Float {
                filterable: false,
            })
            .build();

        let layout_preprocess_blur_ro = gpu
            .bindgroup_layout("preprocess_blur_ro")
            .push_texture_2d(TextureSampleType::Float {
                filterable: false,
            })
            .push_texture_2d(TextureSampleType::Uint)
            .build();
        let layout_preprocess_blur_h = gpu
            .bindgroup_layout("preprocess_blur_h")
            .push_storage_texture_2d(TextureFormat::Rgba32Float)
            .build();
        let layout_preprocess_blur_v = gpu
            .bindgroup_layout("preprocess_blur_v")
            .push_texture_2d(TextureSampleType::Float {
                filterable: false,
            })
            .push_storage_texture_2d(TextureFormat::Rgba32Float)
            .build();

        let layout_splats_ro = gpu
            .bindgroup_layout("splats_ro")
            .push_buffer_storage(true, None)
            .push_buffer_storage(true, None)
            .build();
        let layout_splats_adam = gpu
            .bindgroup_layout("splats_adam")
            .push_buffer_storage(false, None)
            .build();
        let layout_splats_redistribute = gpu
            .bindgroup_layout("splats_redistribute")
            .push_buffer_storage(false, None)
            .build();
        let layout_splats_cache_fill = gpu
            .bindgroup_layout("splats_cache_fill")
            .push_buffer_storage(true, None)
            .push_buffer_storage(false, None)
            .build();

        let layout_bin_count = gpu
            .bindgroup_layout("bin_count")
            .push_buffer_storage(false, None)
            .build();
        let layout_bin_alloc = gpu
            .bindgroup_layout("bin_alloc")
            .push_buffer_storage(true, None)
            .push_buffer_storage(false, None)
            .push_buffer_storage(false, None)
            .push_buffer_storage(false, None)
            .build();
        let layout_bin_fill = gpu
            .bindgroup_layout("bin_fill")
            .push_buffer_storage(true, None)
            .push_buffer_storage(false, None)
            .build();
        let layout_bin_sort = gpu
            .bindgroup_layout("bin_sort")
            .push_buffer_storage(true, None)
            .build();

        let layout_bin_heads_ro = gpu
            .bindgroup_layout("bin_heads_ro")
            .push_buffer_storage(true, None)
            .build();

        let layout_bin_data_ro = gpu
            .bindgroup_layout("bin_data_ro")
            .push_buffer_storage(true, None)
            .build();
        let layout_bin_data_rw = gpu
            .bindgroup_layout("bin_data_rw")
            .push_buffer_storage(false, None)
            .build();

        let layout_canvas_ro = gpu
            .bindgroup_layout("canvas_ro")
            .push_texture_2d(TextureSampleType::Float {
                filterable: false,
            })
            .push_texture_2d(TextureSampleType::Float {
                filterable: false,
            })
            .push_texture_2d(TextureSampleType::Float {
                filterable: false,
            })
            .build();
        let layout_canvas_rw = gpu
            .bindgroup_layout("canvas_rw")
            .push_storage_texture_2d(TextureFormat::Rgba32Float)
            .push_storage_texture_2d(TextureFormat::R32Float)
            .build();

        let layout_loss_agg_temp_out = gpu
            .bindgroup_layout("loss_agg_temp_out")
            .push_storage_texture_2d(TextureFormat::Rgba32Float)
            .build();

        let layout_learn_backward = gpu
            .bindgroup_layout("learn_backward")
            .push_buffer_storage(false, None)
            .push_buffer_storage(false, None)
            .build();
        let layout_learn_gradients_ro = gpu
            .bindgroup_layout("learn_gradients_ro")
            .push_buffer_storage(true, None)
            .build();

        let layout_adam_ro = gpu
            .bindgroup_layout("adam_ro")
            .push_buffer_storage(true, None)
            .push_buffer_storage(true, None)
            .build();
        let layout_adam_rw = gpu
            .bindgroup_layout("adam_rw")
            .push_buffer_storage(false, None)
            .push_buffer_storage(false, None)
            .build();

        let layout_redistribute_build = gpu
            .bindgroup_layout("redistribute_build")
            .push_buffer_storage(false, None)
            .build();
        let layout_redistribute_move = gpu
            .bindgroup_layout("redistribute_move")
            .push_buffer_storage(true, None)
            .push_buffer_storage(false, None)
            .push_buffer_storage(false, None)
            .build();
        let layout_redistribute_partition_scan = gpu
            .bindgroup_layout("redistribute_partition_scan")
            .push_buffer_storage(false, None)
            .build();
        let layout_redistribute_partition_scatter = gpu
            .bindgroup_layout("redistribute_partition_scatter")
            .push_buffer_storage(true, None)
            .push_buffer_storage(true, None)
            .push_buffer_storage(false, None)
            .push_buffer_storage(false, None)
            .push_buffer_storage(false, None)
            .build();

        let preprocess_blur_h = gpu
            .pipeline_layout("preprocess_blur_h")
            .push_bind_group_layout(Some(&layout_preprocess_blur_ro))
            .push_bind_group_layout(Some(&layout_preprocess_blur_h))
            .build_compute_pipeline(
                &gpu.shaders().preprocess_blur_h,
                "preprocess_blur_h",
            );
        let preprocess_blur_v = gpu
            .pipeline_layout("preprocess_blur_v")
            .push_bind_group_layout(Some(&layout_preprocess_blur_ro))
            .push_bind_group_layout(Some(&layout_preprocess_blur_v))
            .build_compute_pipeline(
                &gpu.shaders().preprocess_blur_v,
                "preprocess_blur_v",
            );

        let bin_count = gpu
            .pipeline_layout("bin_count")
            .push_bind_group_layout(Some(&layout_base_ro))
            .push_bind_group_layout(Some(&layout_splats_ro))
            .push_bind_group_layout(Some(&layout_bin_count))
            .build_compute_pipeline(
                &gpu.shaders().bin_count,
                "bin_count",
            );
        let bin_alloc = gpu
            .pipeline_layout("bin_alloc")
            .push_bind_group_layout(None)
            .push_bind_group_layout(None)
            .push_bind_group_layout(Some(&layout_bin_alloc))
            .push_bind_group_layout(Some(&layout_bin_data_ro))
            .with_immediate_size(ImmBinAlloc::SIZE as _)
            .build_compute_pipeline(
                &gpu.shaders().bin_alloc,
                "bin_alloc",
            );
        let bin_fill = gpu
            .pipeline_layout("bin_fill")
            .push_bind_group_layout(Some(&layout_base_ro))
            .push_bind_group_layout(Some(&layout_splats_ro))
            .push_bind_group_layout(Some(&layout_bin_fill))
            .push_bind_group_layout(Some(&layout_bin_data_rw))
            .build_compute_pipeline(&gpu.shaders().bin_fill, "bin_fill");
        let bin_sort = gpu
            .pipeline_layout("bin_sort")
            .push_bind_group_layout(None)
            .push_bind_group_layout(None)
            .push_bind_group_layout(Some(&layout_bin_sort))
            .push_bind_group_layout(Some(&layout_bin_data_rw))
            .build_compute_pipeline(&gpu.shaders().bin_sort, "bin_sort");

        let splats_cache_fill = gpu
            .pipeline_layout("splats_cache_fill")
            .push_bind_group_layout(Some(&layout_base_ro))
            .push_bind_group_layout(Some(&layout_splats_cache_fill))
            .build_compute_pipeline(
                &gpu.shaders().splats_cache_fill,
                "splats_cache_fill",
            );

        let render = gpu
            .pipeline_layout("render")
            .push_bind_group_layout(Some(&layout_base_ro))
            .push_bind_group_layout(Some(&layout_splats_ro))
            .push_bind_group_layout(Some(&layout_bin_heads_ro))
            .push_bind_group_layout(Some(&layout_bin_data_ro))
            .push_bind_group_layout(Some(&layout_canvas_rw))
            .build_compute_pipeline(&gpu.shaders().render, "render");

        let loss_agg = gpu
            .pipeline_layout("loss_agg")
            .push_bind_group_layout(Some(&layout_base_ro))
            .push_bind_group_layout(Some(&layout_canvas_ro))
            .push_bind_group_layout(Some(&layout_loss_agg_temp_out))
            .build_compute_pipeline(&gpu.shaders().loss_agg, "loss_agg");

        let learn_backward = gpu
            .pipeline_layout("learn_backward")
            .push_bind_group_layout(Some(&layout_base_ro))
            .push_bind_group_layout(Some(&layout_splats_ro))
            .push_bind_group_layout(Some(&layout_bin_heads_ro))
            .push_bind_group_layout(Some(&layout_bin_data_ro))
            .push_bind_group_layout(Some(&layout_canvas_ro))
            .push_bind_group_layout(Some(&layout_learn_backward))
            .build_compute_pipeline(
                &gpu.shaders().learn_backward,
                "backward",
            );
        let learn_adam = gpu
            .pipeline_layout("learn_adam")
            .push_bind_group_layout(Some(&layout_base_ro))
            .push_bind_group_layout(Some(&layout_splats_adam))
            .push_bind_group_layout(Some(&layout_learn_gradients_ro))
            .push_bind_group_layout(Some(&layout_adam_rw))
            .with_immediate_size(ImmAdam::SIZE as _)
            .build_compute_pipeline(&gpu.shaders().learn_adam, "adam");

        let redistribute_build = gpu
            .pipeline_layout("redistribute_build")
            .push_bind_group_layout(Some(&layout_redistribute_build))
            .push_bind_group_layout(Some(&layout_canvas_ro))
            .with_immediate_size(ImmRedistributeBuild::SIZE as _)
            .build_compute_pipeline(
                &gpu.shaders().redistribute_build,
                "redistribute_build",
            );
        let redistribute_move = gpu
            .pipeline_layout("redistribute_move")
            .push_bind_group_layout(Some(&layout_base_ro))
            .push_bind_group_layout(Some(&layout_splats_redistribute))
            .push_bind_group_layout(Some(&layout_redistribute_move))
            .push_bind_group_layout(Some(&layout_adam_rw))
            .push_bind_group_layout(Some(&layout_canvas_ro))
            .with_immediate_size(ImmRedistributeMove::SIZE as _)
            .build_compute_pipeline(
                &gpu.shaders().redistribute_move,
                "redistribute_move",
            );
        let redistribute_partition_scan = gpu
            .pipeline_layout("redistribute_partition_scan")
            .push_bind_group_layout(Some(&layout_base_ro))
            .push_bind_group_layout(Some(
                &layout_redistribute_partition_scan,
            ))
            .build_compute_pipeline(
                &gpu.shaders().redistribute_partition_scan,
                "redistribute_partition_scan",
            );
        let redistribute_partition_scatter = gpu
            .pipeline_layout("redistribute_partition_scatter")
            .push_bind_group_layout(Some(&layout_base_ro))
            .push_bind_group_layout(Some(
                &layout_redistribute_partition_scatter,
            ))
            .push_bind_group_layout(Some(&layout_splats_ro))
            .push_bind_group_layout(Some(&layout_adam_ro))
            .build_compute_pipeline(
                &gpu.shaders().redistribute_partition_scatter,
                "redistribute_partition_scatter",
            );

        Self {
            layout_base_ro,
            layout_preprocess_blur_ro,
            layout_preprocess_blur_h,
            layout_preprocess_blur_v,
            layout_splats_ro,
            layout_splats_adam,
            layout_splats_redistribute,
            layout_splats_cache_fill,
            layout_bin_count,
            layout_bin_alloc,
            layout_bin_fill,
            layout_bin_sort,
            layout_bin_heads_ro,
            layout_bin_data_ro,
            layout_bin_data_rw,
            layout_canvas_ro,
            layout_canvas_rw,
            layout_loss_agg_temp_out,
            layout_learn_backward,
            layout_learn_gradients_ro,
            layout_adam_ro,
            layout_adam_rw,
            layout_redistribute_build,
            layout_redistribute_move,
            layout_redistribute_partition_scan,
            layout_redistribute_partition_scatter,
            preprocess_blur_h,
            preprocess_blur_v,
            bin_count,
            bin_alloc,
            bin_fill,
            bin_sort,
            splats_cache_fill,
            render,
            loss_agg,
            learn_backward,
            learn_adam,
            redistribute_build,
            redistribute_move,
            redistribute_partition_scan,
            redistribute_partition_scatter,
        }
    }
}
