use std::{path::Path, sync::Arc};

use anyhow::Context;
use eframe::{
    AppCreator, WgpuConfiguration,
    egui::{self, ViewportBuilder},
    egui_wgpu::WgpuSetup,
};
use wgpu::TextureFormat;

use crate::{app::ui::center_loaded::CenterRes, gpu::GpuContext};

mod project;
mod ui;

pub fn run() -> anyhow::Result<()> {
    let viewport = ViewportBuilder::default();

    let gpu = GpuContext::new().context("GpuContext::new")?;

    let wgpu_setup = WgpuSetup::Existing(gpu.to_wgpu_setup_existing());

    let wgpu_options = WgpuConfiguration {
        wgpu_setup,
        ..Default::default()
    };

    let data_dir =
        dirs::data_dir().context("dirs::data_dir")?.join("mw_splat");

    let persistence_path = Some(data_dir.join("eframe.ron"));

    let native_options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        centered: true,
        wgpu_options,
        persistence_path,
        ..Default::default()
    };

    let app_creator: AppCreator<'_> = Box::new(move |cc| {
        Ok(Box::new({
            let egui_ctx = cc.egui_ctx.clone();
            let render_state = cc.wgpu_render_state.as_ref().unwrap();
            let target_format = render_state.target_format;

            let env: Arc<Env> = Env {
                gpu,
                egui: egui_ctx,
                target_format,
                data_dir: data_dir.into_boxed_path(),
            }
            .into();
            let project_state = Default::default();

            let center_res = CenterRes::new(&env);
            render_state
                .renderer
                .write()
                .callback_resources
                .insert(center_res);

            App { env, project_state }
        }))
    });

    eframe::run_native(
        "Miliastra Wonderland Splatting",
        native_options,
        app_creator,
    )
    .context("eframe::run_native")
}

struct App {
    env: Arc<Env>,
    project_state: project::State,
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.ui_left(ui, frame);

        // egui::Panel::right("right").show(ui, |ui| ui.label("right"));

        // egui::Panel::top("top").show(ui, |ui| ui.label("top"));

        // egui::Panel::bottom("bottom").show(ui, |ui| ui.label("bottom"));

        self.ui_center(ui)
    }
}

struct Env {
    gpu: GpuContext,
    egui: egui::Context,
    target_format: TextureFormat,
    data_dir: Box<Path>,
}
