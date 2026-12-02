// SPDX-FileCopyrightText: 2026 Golden_Water
//
// SPDX-License-Identifier: MPL-2.0

use std::{
    collections::VecDeque,
    mem::offset_of,
    time::{Duration, Instant},
};

use bytemuck::bytes_of;
use glam::{UVec2, UVec3, UVec4, Vec4};
use image::{ImageBuffer, Luma, Rgba};
use wgpu::{
    Color, ColorTargetState, ColorWrites, CommandBuffer, CommandEncoder,
    CommandEncoderDescriptor, ComputePassDescriptor, FragmentState,
    LoadOp, MultisampleState, Operations, Origin3d, PollType,
    RenderPassColorAttachment, RenderPassDescriptor,
    RenderPipelineDescriptor, SubmissionIndex, TexelCopyTextureInfo,
    Texture, TextureAspect, TextureDescriptor, TextureDimension,
    TextureFormat, TextureUsages, TextureViewDescriptor, VertexState,
};

pub use self::gpu_types::Lr;
use crate::{
    constants::{
        GPU_MAX_IN_FLIGHT, REF_HEIGHT, RFE_RAMP_CAP, TILE_SIZE, WG_SIZE,
        WG_SIZE_2D,
    },
    gpu::{
        BufferReader, CommandEncoderExt, GpuContext, GpuLayout,
        Profiling, ProfilingExt,
    },
    ir::Splat,
    learn::{
        bind_groups::BindGroups,
        buffers::Buffers,
        gpu_types::{
            BinOverflow, ImmAdam, ImmBinAlloc, ImmRedistributeBuild,
            ImmRedistributeMove, LearnTimestamps, RedistributeTimestamps,
        },
        pipelines::Pipelines,
        scheduler::{RedistributeStep, Scheduler},
    },
    learn_dispatch, learn_write_ts,
    utils::{glam_ext::UVec2Ext as _, image_ext::ImageBufferExt as _},
};

mod bind_groups;
pub mod buffers;
pub mod gpu_types;
mod pipelines;
mod redistribute;
pub mod scheduler;
pub mod ui;

pub struct Learner {
    pub gpu: GpuContext,

    pub info: gpu_types::Info,
    pub splat_capacity: u32,
    pub blur_map_changed: bool,

    pub pipelines: Pipelines,

    pub buffers: Buffers,
    pub bind_groups: BindGroups,

    pub bin_overflow_reader: BufferReader<BinOverflow, ()>,

    pub learn_profiling: Option<Profiling<LearnTimestamps, u32>>,
    pub redistribute_profiling:
        Option<Profiling<RedistributeTimestamps, u32>>,
}

impl Learner {
    pub fn new(
        gpu: GpuContext,
        reference: &ImageBuffer<Rgba<f32>, Vec<f32>>,
        lr: Lr,
    ) -> Self {
        let canvas = UVec2::from(reference.dimensions());
        let splat_capacity = 1;

        let canvas_info = gpu_types::Canvas {
            dims: canvas,
            dimsf: canvas.as_vec2(),
            ramp_cap: RFE_RAMP_CAP * canvas.y as f32 / REF_HEIGHT,
            _pad: Default::default(),
            background: Vec4::ZERO,
        };

        let info = gpu_types::Info {
            canvas: canvas_info,
            tile_dims: canvas.div_ceil(TILE_SIZE),
            lr,
            splats_count: 0,
            _pad: Default::default(),
        };

        let pipelines = Pipelines::new(&gpu);
        let buffers =
            Buffers::new(&gpu, &info, splat_capacity.into(), 1 << 18);
        let bind_groups = BindGroups::new(&gpu, &pipelines, &buffers);

        gpu.texture_write_image(
            reference,
            &buffers.preprocess_reference_original,
            true,
        );

        let bin_overflow_reader =
            gpu.buffer_reader(buffers.bin_overflow.clone());

        let learn_profiling = Profiling::new(&gpu);
        let redistribute_profiling = Profiling::new(&gpu);

        let this = Self {
            gpu,
            info,
            splat_capacity,
            blur_map_changed: true,
            pipelines,
            buffers,
            bind_groups,
            bin_overflow_reader,
            learn_profiling,
            redistribute_profiling,
        };

        this.sync_info();
        this.reset_overflow();
        this.clear_loss_agg();

        this
    }
}

/// run
impl Learner {
    pub fn run(&mut self, scheduler: impl Scheduler) {
        let mut iter_num = 0;
        let mut pending = VecDeque::<SubmissionIndex>::new();
        let mut avg_time = 0.;

        loop {
            macro_rules! ensure_no_overflow {
                () => {
                    self.gpu.poll_blocking();
                    if let Some((it, _)) =
                        self.bin_overflow_reader.try_resolve_read_pod()
                        && it.overflow > 0
                    {
                        iter_num = it.iter_num;
                        let _ = self.grow_bin_data();
                        continue;
                    }
                };
            }

            if let Some((it, _)) =
                self.bin_overflow_reader.try_resolve_read_pod()
                && it.overflow > 0
            {
                iter_num = it.iter_num;
                let _ = self.grow_bin_data();
            }
            if let Some((timestamps, iter_num)) =
                self.learn_profiling.try_read()
            {
                timestamps.normalized(&self.gpu).log(iter_num);
            }
            if let Some((timestamps, iter_num)) =
                self.redistribute_profiling.try_read()
            {
                timestamps.normalized(&self.gpu).log(iter_num);
            }

            let Some(schedule) = scheduler.step(self, iter_num) else {
                ensure_no_overflow!();
                break;
            };

            let avg_dur = Duration::from_secs_f64(avg_time);
            tracing::debug!(
                "issuing iter: {iter_num}, lr: {lr}, avg_time: {avg_dur:.2?}",
                lr = schedule.lr_scale
            );
            let cmd = self.step(iter_num, schedule.lr_scale);
            let idx = self.gpu.submit([cmd]);
            pending.push_back(idx);

            if let Some(redistribute) = schedule.redistribute {
                ensure_no_overflow!();
                pending.clear();

                let _ = self.run_redistribute(redistribute, iter_num);
            }

            if pending.len() >= GPU_MAX_IN_FLIGHT {
                let start = Instant::now();
                self.gpu
                    .device()
                    .poll(PollType::Wait {
                        submission_index: pending.pop_front(),
                        timeout: None,
                    })
                    .unwrap();
                avg_time += start.elapsed().as_secs_f64();
                avg_time /= 2.;
            }

            iter_num += 1;
        }
    }

    #[must_use]
    pub fn run_render(&mut self) -> bool {
        let mut buffer_changed = false;
        loop {
            let mut encoder = self.gpu.create_command_encoder(
                &CommandEncoderDescriptor {
                    label: Some("render to texture"),
                },
            );

            self.step_render(&mut encoder, 0);
            self.bin_overflow_reader.try_initiate_read(&mut encoder, ());

            self.gpu.submit([encoder.finish()]);

            self.gpu.poll_blocking();
            let (it, _) =
                self.bin_overflow_reader.try_resolve_read_pod().unwrap();
            if it.overflow == 0 {
                break;
            }

            buffer_changed |= self.grow_bin_data();
        }
        buffer_changed
    }

    #[must_use]
    pub fn run_redistribute(
        &mut self,
        step: RedistributeStep,
        iter_num: u32,
    ) -> bool {
        let buffer_changed = self.run_render();

        let mut encoder = self.gpu.device().create_command_encoder(
            &CommandEncoderDescriptor {
                label: Some("redistribute"),
            },
        );

        self.step_redistribute(&mut encoder, step, iter_num);

        self.gpu.submit([encoder.finish()]);

        buffer_changed
    }
}

/// render
impl Learner {
    pub fn render(&mut self) -> ImageBuffer<Rgba<f32>, Vec<f32>> {
        let _ = self.run_render();

        self.read_canvas(&self.buffers.pixels)
    }

    pub fn render_outlined(
        &mut self,
    ) -> ImageBuffer<Rgba<f32>, Vec<f32>> {
        let format = TextureFormat::Rgba32Float;

        let texture = self.gpu.create_texture(&TextureDescriptor {
            label: Some("render outline"),
            size: self.info.canvas_extent3d(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC
                | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[format],
        });

        let _ = self.run_render();

        let info_layout = self
            .gpu
            .bindgroup_layout("render outline info")
            .with_visibility(wgpu::ShaderStages::VERTEX_FRAGMENT)
            .push_buffer_storage(true, None)
            .build();
        let splats_layout = self
            .gpu
            .bindgroup_layout("render outline splats")
            .with_visibility(wgpu::ShaderStages::VERTEX_FRAGMENT)
            .push_buffer_storage(true, None)
            .build();

        let pipeline_layout = self
            .gpu
            .pipeline_layout("render outline")
            .push_bind_group_layout(Some(&info_layout))
            .push_bind_group_layout(Some(&splats_layout))
            .build();

        let shader = &self.gpu.shaders().render_outline;
        let pipeline = self.gpu.device().create_render_pipeline(
            &RenderPipelineDescriptor {
                label: Some("render outline"),
                layout: Some(&pipeline_layout),
                vertex: VertexState {
                    module: shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(FragmentState {
                    module: shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(ColorTargetState {
                        format,
                        blend: None,
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        let info_bind_group = self
            .gpu
            .bindgroup("render outline info", &info_layout)
            .push_entry_buffer(&self.buffers.info)
            .build();
        let splats_bind_group = self
            .gpu
            .bindgroup("render outline splats", &splats_layout)
            .push_entry_buffer(&self.buffers.splat.splats)
            .build();

        let mut encoder =
            self.gpu.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("render outlined"),
            });

        encoder.copy_texture_to_texture(
            TexelCopyTextureInfo {
                texture: &self.buffers.pixels,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            self.info.canvas_extent3d(),
        );

        let view = &texture.create_view(&TextureViewDescriptor {
            label: Some("render outlined"),
            ..Default::default()
        });

        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("render outlined"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Load,
                    store: Default::default(),
                },
            })],
            ..Default::default()
        });

        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &info_bind_group, &[]);
        pass.set_bind_group(1, &splats_bind_group, &[]);
        pass.draw(0..6, 0..self.info.splats_count);

        drop(pass);

        self.gpu.submit([encoder.finish()]);
        self.gpu.poll_blocking();

        self.read_canvas(&texture)
    }

    fn read_canvas(
        &self,
        texture: &Texture,
    ) -> ImageBuffer<Rgba<f32>, Vec<f32>> {
        let mut img = self.gpu.read_texture_blocking(
            texture,
            self.info.canvas.dims,
            true,
        );
        img.unpremultiply();

        img
    }
}

/// getter, read, setter, write
impl Learner {
    pub fn buffers(&self) -> &Buffers {
        &self.buffers
    }

    pub fn set_background(&mut self, background: Vec4) {
        self.info.canvas.background = background;
        self.sync_info();
    }

    #[must_use]
    pub fn set_splats(&mut self, splats: &[Splat]) -> bool {
        self.write_splats(0, splats)
    }

    #[must_use]
    pub fn extend_splats(&mut self, splats: &[Splat]) -> bool {
        self.write_splats(self.info.splats_count, splats)
    }

    pub fn set_blur_map(
        &mut self,
        blur_map: &ImageBuffer<Luma<u16>, Vec<u16>>,
    ) {
        let dims = self.info.canvas.dims;
        assert_eq!(
            blur_map.dimensions(),
            (dims.x, dims.y),
            "blur map must match the canvas size",
        );

        self.gpu.texture_write_image(
            blur_map,
            &self.buffers.preprocess_blur_map,
            true,
        );
        self.blur_map_changed = true;
    }

    pub fn read_splats(&self) -> Box<[Splat]> {
        let mut out =
            Vec::<Splat>::with_capacity(self.info.splats_count as usize);

        let splats = self.buffers.splat.splats.clone();
        self.gpu.read_buffer(splats, |buffer| {
            for i in 0..self.info.splats_count as usize {
                let base = i * gpu_types::Splat::STRIDE as usize;
                let end = base + gpu_types::Splat::SIZE as usize;
                let mut splat: gpu_types::Splat =
                    bytemuck::pod_read_unaligned(&buffer[base..end]);
                splat.pos /= self.info.canvas.dimsf;
                splat.size /= self.info.canvas.dimsf;
                out.push(splat.into());
            }
        });

        out.into_boxed_slice()
    }

    pub fn read_loss(&self) -> f32 {
        let mut total = 0.0;

        self.gpu
            .read_buffer(self.buffers.tile_loss.clone(), |buffer| {
                total =
                    bytemuck::cast_slice::<u8, f32>(buffer).iter().sum();
            });

        total
    }

    pub fn read_psnr(&self) -> f32 {
        self.read_loss().log10() * -10.
    }
}

/// step
impl Learner {
    fn step(&mut self, iter_num: u32, lr_scale: f32) -> CommandBuffer {
        let mut encoder = self.gpu.device().create_command_encoder(
            &CommandEncoderDescriptor {
                label: Some("step encoders;"),
            },
        );

        self.step_render(&mut encoder, iter_num);

        encoder.clear_buffers(&[&self.buffers.splat.gradients]);

        let mut pass =
            encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("step compute pass"),
                timestamp_writes: None,
            });

        learn_dispatch! {
            pass, self, LearnTimestamps, learn_profiling;
            learn_backward@i(i_learn_backward): {
                0 = base_ro;
                1 = splat.splats_ro;
                2 = bin_heads_ro;
                3 = bin_data_ro;
                4 = canvas_ro;
                5 = splat.learn_backward;
            },
            learn_adam@i(i_learn_adam)(&ImmAdam { lr_scale }): {
                1 = splat.splats_adam;
                2 = splat.learn_gradients_ro;
                3 = splat.adam_rw;
            },
        };

        drop(pass);

        self.bin_overflow_reader.try_initiate_read(&mut encoder, ());
        self.learn_profiling.begin_read(&mut encoder, iter_num);

        encoder.finish()
    }

    fn step_preprocess_blur(&self, encoder: &mut CommandEncoder) {
        let canvas_wg = self.info.canvas.dims.div_ceil(WG_SIZE_2D);

        let mut pass =
            encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("preprocess blur compute pass"),
                timestamp_writes: None,
            });

        pass.set_pipeline(&self.pipelines.preprocess_blur_h);
        pass.set_bind_group(0, &self.bind_groups.preprocess_blur_ro, &[]);
        pass.set_bind_group(1, &self.bind_groups.preprocess_blur_h, &[]);
        pass.dispatch_workgroups(canvas_wg.x, canvas_wg.y, 1);

        pass.set_pipeline(&self.pipelines.preprocess_blur_v);
        pass.set_bind_group(0, &self.bind_groups.preprocess_blur_ro, &[]);
        pass.set_bind_group(1, &self.bind_groups.preprocess_blur_v, &[]);
        pass.dispatch_workgroups(canvas_wg.x, canvas_wg.y, 1);

        drop(pass);

        encoder.copy_texture_to_texture(
            TexelCopyTextureInfo {
                texture: &self.buffers.preprocess_blur_out,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            TexelCopyTextureInfo {
                texture: &self.buffers.reference,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            self.info.canvas_extent3d(),
        );
    }

    fn step_render(
        &mut self,
        encoder: &mut CommandEncoder,
        iter_num: u32,
    ) {
        if self.blur_map_changed {
            self.step_preprocess_blur(encoder);
            self.blur_map_changed = false;
        }

        encoder.clear_buffers(&[
            &self.buffers.bin_counts,
            &self.buffers.bin_bump,
            &self.buffers.bin_cursor,
        ]);

        let mut pass =
            encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("step_render compute pass"),
                timestamp_writes: None,
            });

        let bin_wg_num = UVec3::new(
            self.info.tile_dims.element_product().div_ceil(WG_SIZE),
            1,
            1,
        );

        let splats_wg = self.splat_wg_num(1);

        learn_write_ts!(
            LearnTimestamps,
            self.learn_profiling,
            pass,
            begin
        );
        learn_dispatch! {
            pass, self, LearnTimestamps, learn_profiling;
            bin_count@n(splats_wg): {
                0 = base_ro;
                1 = splat.splats_ro;
                2 = bin_count;
            },
            bin_alloc@n(bin_wg_num)(&ImmBinAlloc { iter_num }): {
                2 = bin_alloc;
                3 = bin_data_ro;
            },
            bin_fill@i(i_bin_fill): {
                2 = bin_fill;
                3 = bin_data_rw;
            },
            bin_sort@i(i_bin_sort): {
                2 = bin_sort;
                3 = bin_data_rw;
            },
            splats_cache_fill@i(i_splats_cache_fill): {
                1 = splat.splats_cache_fill;
            },
            render@i(i_render): {
                1 = splat.splats_ro;
                2 = bin_heads_ro;
                3 = bin_data_ro;
                4 = canvas_rw;
            },
            loss_agg@i(i_loss_agg): {
                1 = canvas_ro;
                2 = loss_agg_temp_out;
            },
        };

        drop(pass);

        encoder.copy_texture_to_texture(
            TexelCopyTextureInfo {
                texture: &self.buffers.loss_agg_temp_out,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            TexelCopyTextureInfo {
                texture: &self.buffers.loss_agg,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            self.info.canvas_extent3d(),
        );
    }

    fn step_redistribute(
        &mut self,
        encoder: &mut CommandEncoder,
        step: RedistributeStep,
        iter_num: u32,
    ) {
        encoder.clear_buffers(&[&self.buffers.redistribute_chunk_base]);

        let mut pass =
            encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("step redistribute compute pass"),
                timestamp_writes: None,
            });

        learn_write_ts!(
            RedistributeTimestamps,
            self.redistribute_profiling,
            pass,
            begin
        );

        let dims = self.info.canvas.dims;

        pass.set_pipeline(&self.pipelines.redistribute_build);
        pass.set_bind_group(0, &self.bind_groups.redistribute.build, &[]);
        pass.set_bind_group(1, &self.bind_groups.canvas_ro, &[]);
        for level in 1..=redistribute::pyramid_levels_count(dims) {
            let imm = ImmRedistributeBuild { level };
            pass.set_immediates(0, bytes_of(&imm));
            let wg = redistribute::pyramid_level_dims(dims, level)
                .div_ceil(WG_SIZE_2D)
                .extend(1);
            pass.dispatch_workgroups(wg.x, wg.y, 1);
        }
        learn_write_ts!(
            RedistributeTimestamps,
            self.redistribute_profiling,
            pass,
            redistribute_build
        );

        let splats_wg = self.splat_wg_num(WG_SIZE);
        let imm_move = ImmRedistributeMove { seed: step.seed };
        learn_dispatch! {
            pass, self, RedistributeTimestamps, redistribute_profiling;
            redistribute_move@n(splats_wg)(&imm_move): {
                0 = base_ro;
                1 = splat.splats_redistribute;
                2 = redistribute.r#move;
                3 = splat.adam_rw;
                4 = canvas_ro;
            },
            redistribute_partition_scan@n(UVec3::ONE): {
                1 = redistribute.partition_scan;
            },
            redistribute_partition_scatter@n(splats_wg): {
                1 = redistribute.partition_scatter;
                2 = splat.splats_ro;
                3 = splat.adam_ro;
            },
        };

        drop(pass);

        let size =
            gpu_types::Splat::STRIDE * u64::from(self.info.splats_count);
        let splat = &self.buffers.splat;
        for (from, to) in [
            (&splat.partition_out_splats, &splat.splats),
            (&splat.partition_out_moment1, &splat.adam_moment1),
            (&splat.partition_out_moment2, &splat.adam_moment2),
        ] {
            encoder.copy_buffer_to_buffer(from, 0, to, 0, size);
        }

        self.step_clear_loss_agg(encoder);

        self.redistribute_profiling.begin_read(encoder, iter_num);
    }

    fn step_clear_loss_agg(&self, encoder: &mut CommandEncoder) {
        let loss_agg_view =
            self.buffers.loss_agg.create_view(&Default::default());
        let _pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("loss agg clear"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &loss_agg_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::RED),
                    store: Default::default(),
                },
            })],
            ..Default::default()
        });
    }

    fn spread_workgroup_to_x_y(&self, num: u32) -> UVec4 {
        let limit = self
            .gpu
            .device()
            .limits()
            .max_compute_workgroups_per_dimension;
        if num > limit {
            let y = num.div_ceil(limit);
            let x = num.div_ceil(y);
            UVec4::new(x, y, 1, 0)
        } else {
            UVec4::new(num, 1, 1, 0)
        }
    }

    fn splat_wg_num(&self, splats_per_wg: u32) -> UVec4 {
        self.spread_workgroup_to_x_y(
            self.info.splats_count.div_ceil(splats_per_wg).max(1),
        )
    }
}

/// buffers
impl Learner {
    fn sync_info(&self) {
        self.gpu.write_buffer(
            &self.buffers.info,
            0,
            bytes_of(&self.info),
        );
    }

    fn reset_overflow(&self) {
        let splats_wg = self.splat_wg_num(WG_SIZE);
        let bin_fill_wg = self.splat_wg_num(1);
        let bin_num = self.info.tile_dims.element_product();
        let bin_sort_wg = self.spread_workgroup_to_x_y(bin_num);

        let canvas_wg = self
            .info
            .canvas
            .dims
            .div_ceil(WG_SIZE_2D)
            .extend(1)
            .extend(0);
        let backward_wg = self.info.tile_dims.extend(1).extend(0);

        let bin_overflow = BinOverflow {
            overflow: 0,
            iter_num: 0,
            _pad: Default::default(),
            i_bin_fill: bin_fill_wg,
            i_bin_sort: bin_sort_wg,
            i_splats_cache_fill: splats_wg,
            i_render: canvas_wg,
            i_loss_agg: canvas_wg,
            i_learn_backward: backward_wg,
            i_learn_adam: splats_wg,
        };

        self.gpu.write_buffer(
            &self.buffers.bin_overflow,
            0,
            bytes_of(&bin_overflow),
        );
    }

    #[must_use]
    fn ensure_splat_capacity(&mut self, n: u32) -> bool {
        let mut cap = self.splat_capacity.max(1);

        while cap < n {
            cap = cap.saturating_mul(2);
        }

        if cap == self.splat_capacity {
            return false;
        }

        self.buffers.realloc_splats(&self.gpu, u64::from(cap));
        self.buffers.realloc_redistribute(&self.gpu, u64::from(cap));
        self.bind_groups.recreate_splats(
            &self.gpu,
            &self.pipelines,
            &self.buffers,
        );
        self.bind_groups.recreate_redistribute(
            &self.gpu,
            &self.pipelines,
            &self.buffers,
        );
        self.splat_capacity = cap;

        true
    }

    #[must_use]
    fn write_splats(&mut self, offset: u32, splats: &[Splat]) -> bool {
        assert!(offset <= self.info.splats_count);

        let offset: u64 = offset.into();
        let count: u64 = splats.len().try_into().unwrap();
        let new_len: u32 = (offset + count).try_into().unwrap();
        let buffer_changed = self.ensure_splat_capacity(new_len);

        if !splats.is_empty() {
            let stride = gpu_types::Splat::STRIDE;
            let offset = offset * stride;
            let size = count * stride;

            let write_size = size.try_into().unwrap();
            let splats_buffer = &self.buffers.splat.splats;
            let mut write_view = self
                .gpu
                .write_buffer_with(splats_buffer, offset, write_size)
                .unwrap();

            for (idx, splat) in splats.iter().enumerate() {
                let mut splat = gpu_types::Splat::from(splat);
                splat.pos *= self.info.canvas.dimsf;
                splat.size *= self.info.canvas.dimsf;

                let base = idx * gpu_types::Splat::STRIDE as usize;
                write_view
                    .slice(base..base + gpu_types::Splat::SIZE as usize)
                    .copy_from_slice(bytes_of(&splat));
            }

            let adam_buffers = [
                &self.buffers.splat.adam_moment1,
                &self.buffers.splat.adam_moment2,
            ];
            for buffer in adam_buffers {
                self.gpu
                    .write_buffer_with(buffer, offset, write_size)
                    .unwrap()
                    .slice(..)
                    .fill(0);
            }
        }

        self.info.splats_count = new_len;
        self.sync_info();
        self.reset_overflow();

        buffer_changed
    }

    #[must_use]
    fn grow_bin_data(&mut self) -> bool {
        let new_cap =
            self.buffers.bin_data.size().div_ceil(u32::STRIDE) * 2;
        self.buffers.realloc_bin_data(&self.gpu, new_cap);
        self.bind_groups.recreate_bin_data(
            &self.gpu,
            &self.pipelines,
            &self.buffers,
        );

        self.reset_overflow();
        true
    }

    fn clear_loss_agg(&self) {
        let mut encoder =
            self.gpu.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("clear loss agg"),
            });
        self.step_clear_loss_agg(&mut encoder);
        self.gpu.submit([encoder.finish()]);
    }
}

#[macro_export]
macro_rules! learn_dispatch {
    (
        $pass:expr, $self:expr, $timestamps:path, $profiling:ident;
        $(
            $pipeline:ident$(@i($indirect_field:ident))?$(@n($workgroups:expr))?$(($imm:expr))?:
            { $($bg_idx:literal = $($bg_path:ident).+);* $(;)? }
        ),* $(,)?
    ) => {
        $(
            $pass.set_pipeline(&$self.pipelines.$pipeline);
            $(
                $pass.set_bind_group($bg_idx, &$self.bind_groups.$($bg_path).+, &[]);
            )*
            $(
                $pass.set_immediates(0, bytes_of($imm));
            )?
            $(
                $pass.dispatch_workgroups_indirect(
                    &$self.buffers.bin_overflow,
                    offset_of!(BinOverflow, $indirect_field) as u64,
                );
            )?
            $(
                $pass.dispatch_workgroups(
                    $workgroups.x,
                    $workgroups.y,
                    $workgroups.z
                );
            )?
            learn_write_ts!(
                $timestamps,
                $self.$profiling,
                $pass,
                $pipeline
            );
        )*
    };
}

#[macro_export]
macro_rules! learn_write_ts {
    ($timestamps:path, $profiling:expr, $pass:expr, $name:ident) => {
        if let Some(profiling) = &$profiling {
            $pass.write_timestamp(
                &profiling.query_set,
                (offset_of!($timestamps, $name) as u64 / u64::STRIDE)
                    as u32,
            );
        }
    };
}
