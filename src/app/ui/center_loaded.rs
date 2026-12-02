use std::sync::{Arc, atomic};

use bytemuck::bytes_of;
use eframe::{
    egui::{self, Color32},
    egui_wgpu::{Callback, CallbackTrait},
};
use glam::{USizeVec2, UVec2, Vec2};
use ulid::Ulid;
use wgpu::{
    BindGroup, BindGroupLayout, BlendState, ColorTargetState,
    ColorWrites, Device, RenderPipeline, Sampler, SamplerBindingType,
    SamplerDescriptor, ShaderStages,
};

use crate::{
    app::Env,
    gpu::{GpuContext, GpuLayout},
    learn::{self, buffers::Buffers},
};

impl crate::app::App {
    pub fn ui_center_loaded(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();

        let project = self.project_state.as_loaded_mut();
        let shared = project.learner.clone();

        let mut subviews = vec![
            SubView::new(SubViewType::Render),
            SubView::new(SubViewType::Loss),
            SubView::new(SubViewType::Reference),
            SubView::new(SubViewType::LossAgg),
        ];
        let canvas_dims =
            UVec2::from(project.reference.dimensions()).as_vec2();
        let ar_canvas = canvas_dims.x / canvas_dims.y;
        let ar_view = rect.size().x / rect.size().y;

        let grid_w = (subviews.len() as f32).sqrt().ceil() as usize;
        let grid_h = subviews.len().div_ceil(grid_w);
        let ar_grid = (grid_w as f32 / grid_h as f32) * ar_canvas;

        let size_view = if ar_view < ar_grid {
            Vec2::new(1., ar_view / ar_grid)
        } else {
            Vec2::new(ar_grid / ar_view, 1.)
        };
        let offset = (1. - size_view) / 2.;
        let start = Vec2::new(0., 1.) + offset * Vec2::new(1., -1.);
        let size_subview =
            size_view / USizeVec2::new(grid_w, grid_h).as_vec2();

        for (idx, subview) in subviews.iter_mut().enumerate() {
            let x = (idx % grid_w) as f32;
            let y = (idx / grid_w) as f32;

            subview.start = start
                + Vec2::new(
                    x * size_subview.x,
                    y * -size_subview.y - size_subview.y,
                );
            subview.end = start
                + Vec2::new(
                    x * size_subview.x + size_subview.x,
                    y * -size_subview.y,
                );
        }

        let cb = CenterCallback {
            shared,
            subviews: subviews.into_boxed_slice(),
        };
        let cb = Callback::new_paint_callback(rect, cb);
        ui.painter().add(cb);

        self.ui_center_preview_stats(ui, rect);
    }

    fn ui_center_preview_stats(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
    ) {
        let project = self.project_state.as_loaded_mut();

        let stats_kv = |ui: &mut egui::Ui| {
            fn r(ui: &mut egui::Ui, name: &'static str, value: String) {
                ui.label(name);
                ui.label(value);
                ui.end_row();
            }

            let stats = project.learner.stats.read().unwrap();
            let progress = format!("{: >2.1}%", stats.progress * 100.);
            r(ui, "progress", progress);
            r(ui, "iter_num", stats.iter_num.to_string());
            r(ui, "lr", stats.lr.to_string());
            r(ui, "PSNR", format!("{}dB", stats.psnr));

            ui.allocate_space(egui::Vec2::new(0., 5.));
            ui.end_row();

            if let Some(ts) = &stats.last_learn_ts {
                ts.ui(ui, true);
            }

            ui.allocate_space(egui::Vec2::new(0., 5.));
            ui.end_row();

            if let Some(ts) = &stats.last_redistribute_ts {
                ts.ui(ui, true);
            }
        };

        let stats_ui = |ui: &mut egui::Ui| {
            ui.scope(|ui| {
                ui.style_mut().visuals.override_text_color =
                    Some(Color32::WHITE);

                egui::Grid::new("stats_kv_grid")
                    .num_columns(2)
                    .spacing([10., 0.])
                    .min_col_width(0.)
                    .show(ui, stats_kv);
            });
        };

        egui::Area::new(egui::Id::unique("preview_stats"))
            .fixed_pos(rect.min)
            .show(ui.ctx(), |ui| {
                ui.allocate_ui(rect.size(), |ui| {
                    let style = ui.style();
                    let mut corner_radius = egui::CornerRadius::ZERO;
                    corner_radius.se = 5;

                    egui::Frame::central_panel(style)
                        .fill(egui::Color32::from_black_alpha(127))
                        .corner_radius(corner_radius)
                        .show(ui, stats_ui);
                })
            });
    }
}

struct CenterCallback {
    shared: Arc<learn::ui::Shared>,
    subviews: Box<[SubView]>,
}

impl CallbackTrait for CenterCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _screen_descriptor: &eframe::egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        res: &mut eframe::egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let res: &mut CenterRes = res.get_mut().unwrap();

        let state_id = self.shared.id;
        let changed = self
            .shared
            .buffer_changed
            .fetch_and(false, atomic::Ordering::Acquire);

        let bg = res.bind_groups.as_ref();
        let uninit_or_outdated =
            bg.is_none() || bg.is_some_and(|(it, _)| *it != state_id);

        if changed || uninit_or_outdated {
            let buffers = self.shared.buffers.read().unwrap();
            res.update_bind_groups(device, &buffers, state_id);
        }

        Vec::new()
    }

    fn paint(
        &self,
        info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        res: &eframe::egui_wgpu::CallbackResources,
    ) {
        let res: &CenterRes = res.get().unwrap();
        let (_, bg) = res.bind_groups.as_ref().unwrap();

        let canvas_size = info.clip_rect.size().max(egui::Vec2::ONE);

        let imm = ImmCheckerboard {
            canvas_dims: Vec2::from_array(canvas_size.into()),
        };
        pass.set_pipeline(&res.rp_checkerboard);
        pass.set_immediates(0, bytes_of(&imm));
        pass.draw(0..6, 0..1);

        for view in &self.subviews {
            let imm = ImmSubView {
                start: view.start * 2. - 1.,
                end: view.end * 2. - 1.,
            };
            match view.ty {
                SubViewType::Render => {
                    pass.set_pipeline(&res.rp_render);
                    pass.set_bind_group(0, &bg.bg_sub_view, &[]);
                    pass.set_immediates(0, bytes_of(&imm));
                    pass.draw(0..6, 0..1);
                }
                SubViewType::RenderOutlined => todo!(),
                SubViewType::Loss => {
                    pass.set_pipeline(&res.rp_loss);
                    pass.set_bind_group(0, &bg.bg_sub_view, &[]);
                    pass.set_immediates(0, bytes_of(&imm));
                    pass.draw(0..6, 0..1);
                }
                SubViewType::LossAgg => {
                    pass.set_pipeline(&res.rp_loss_agg);
                    pass.set_bind_group(0, &bg.bg_sub_view, &[]);
                    pass.set_immediates(0, bytes_of(&imm));
                    pass.draw(0..6, 0..1);
                }
                SubViewType::Reference => {
                    pass.set_pipeline(&res.rp_reference);
                    pass.set_bind_group(0, &bg.bg_sub_view, &[]);
                    pass.set_immediates(0, bytes_of(&imm));
                    pass.draw(0..6, 0..1);
                }
            }
        }
    }
}

pub struct CenterRes {
    rp_checkerboard: RenderPipeline,

    // sampler, pixels, reference, loss agg
    bgl_sub_view: BindGroupLayout,

    rp_render: RenderPipeline,
    rp_loss: RenderPipeline,
    rp_loss_agg: RenderPipeline,
    rp_reference: RenderPipeline,

    sampler_nearest: Sampler,

    bind_groups: Option<(Ulid, BindGroups)>,
}

impl CenterRes {
    pub fn new(env: &Env) -> Self {
        let gpu = &env.gpu;

        let rp_checkerboard = gpu
            .pipeline_layout("ui_checkerboard")
            .with_immediate_size(ImmCheckerboard::STRIDE as _)
            .build_render_pipeline(
                &gpu.shaders().ui_checkerboard,
                &[Some(ColorTargetState {
                    format: env.target_format,
                    blend: Some(BlendState::REPLACE),
                    write_mask: ColorWrites::ALL,
                })],
            );

        let sub_view_targets = [Some(ColorTargetState {
            format: env.target_format,
            blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            write_mask: ColorWrites::ALL,
        })];

        let bgl_sub_view = gpu
            .bindgroup_layout("ui_sub_view")
            .with_visibility(ShaderStages::VERTEX_FRAGMENT)
            .push_sampler(SamplerBindingType::NonFiltering)
            .push_texture_2d(wgpu::TextureSampleType::Float {
                filterable: false,
            })
            .push_texture_2d(wgpu::TextureSampleType::Float {
                filterable: false,
            })
            .push_texture_2d(wgpu::TextureSampleType::Float {
                filterable: false,
            })
            .build();

        let rp_render = gpu
            .pipeline_layout("ui_render")
            .push_bind_group_layout(Some(&bgl_sub_view))
            .with_immediate_size(ImmSubView::STRIDE as _)
            .build_render_pipeline(
                &gpu.shaders().ui_render,
                &sub_view_targets,
            );

        let rp_loss = gpu
            .pipeline_layout("ui_loss")
            .push_bind_group_layout(Some(&bgl_sub_view))
            .with_immediate_size(ImmSubView::STRIDE as _)
            .build_render_pipeline(
                &gpu.shaders().ui_loss,
                &sub_view_targets,
            );

        let rp_loss_agg = gpu
            .pipeline_layout("ui_loss_agg")
            .push_bind_group_layout(Some(&bgl_sub_view))
            .with_immediate_size(ImmSubView::STRIDE as _)
            .build_render_pipeline(
                &gpu.shaders().ui_loss_agg,
                &sub_view_targets,
            );

        let rp_reference = gpu
            .pipeline_layout("ui_reference")
            .push_bind_group_layout(Some(&bgl_sub_view))
            .with_immediate_size(ImmSubView::STRIDE as _)
            .build_render_pipeline(
                &gpu.shaders().ui_reference,
                &sub_view_targets,
            );

        let sampler_nearest =
            gpu.device().create_sampler(&SamplerDescriptor::default());

        Self {
            rp_checkerboard,
            bgl_sub_view,
            rp_render,
            rp_loss,
            rp_loss_agg,
            rp_reference,
            sampler_nearest,
            bind_groups: None,
        }
    }

    pub fn update_bind_groups(
        &mut self,
        device: &Device,
        buffers: &Buffers,
        state_id: Ulid,
    ) {
        let pixels = buffers.pixels.create_view(&Default::default());
        let reference =
            buffers.reference.create_view(&Default::default());
        let loss_agg = buffers.loss_agg.create_view(&Default::default());
        let bg_sub_view = GpuContext::s_bindgroup(
            device,
            "ui_sub_view",
            &self.bgl_sub_view,
        )
        .push_entry_sampler(&self.sampler_nearest)
        .push_entry_texture_view(&pixels)
        .push_entry_texture_view(&reference)
        .push_entry_texture_view(&loss_agg)
        .build();

        self.bind_groups = Some((state_id, BindGroups { bg_sub_view }));
    }
}

struct BindGroups {
    bg_sub_view: BindGroup,
}

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(8))]
struct ImmCheckerboard {
    // offset 0, size 8, align 8
    pub canvas_dims: Vec2,
}

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(8))]
struct ImmSubView {
    // offset 0, size 8, align 8
    pub start: Vec2,
    // offset 8, size 8, align 8
    pub end: Vec2,
}

struct SubView {
    pub ty: SubViewType,
    pub start: Vec2,
    pub end: Vec2,
}

impl SubView {
    fn new(ty: SubViewType) -> Self {
        Self {
            ty,
            start: Vec2::ZERO,
            end: Vec2::ZERO,
        }
    }
}

impl SubViewType {}

enum SubViewType {
    Render,
    RenderOutlined,
    Loss,
    LossAgg,
    Reference,
    // BlurMap,
}
