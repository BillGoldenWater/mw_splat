use std::{fmt::Write as _, fs, sync::atomic};

use eframe::egui::{self, Widget};
use glam::{UVec2, Vec2, Vec4Swizzles};
use serde::{Deserialize, Serialize};

use crate::{
    app::project,
    ir,
    learn::{scheduler, ui::Cmd},
    utils::rfd_ext::msg_error,
};

impl crate::app::App {
    pub fn ui_left(
        &mut self,
        ui: &mut egui::Ui,
        frame: &mut eframe::Frame,
    ) {
        let project::State::Loaded(p) = &self.project_state else {
            return;
        };
        let resizable = !p.learner.running.load(atomic::Ordering::SeqCst);
        if resizable != frame.winit_window().unwrap().is_resizable() {
            ui.send_viewport_cmd(egui::ViewportCommand::Resizable(
                resizable,
            ));
        }

        egui::Panel::left("left")
            .frame(egui::Frame::central_panel(ui.style()))
            .min_size(200.)
            .show(ui, |ui| self.ui_left_inner(ui));
    }

    fn ui_left_inner(&mut self, ui: &mut egui::Ui) {
        let mut closed = false;
        ui.horizontal(|ui| {
            if ui.button("Close").clicked() {
                self.project_state = project::State::None;
                closed = true;
                return;
            }

            let p = self.project_state.as_loaded_mut();
            if ui.button("Save").clicked() {
                p.splats_read_back();
                if let Err(err) = p.save(&self.env) {
                    msg_error(err);
                }
            }

            if ui.button("Export IR").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("IR", &["json"])
                    .save_file()
            {
                p.splats_read_back();
                let dims =
                    UVec2::from(p.reference.dimensions()).as_vec2();
                let ir = ir::Ir {
                    aspect_ratio: dims.x / dims.y,
                    background: p.current.background,
                    splats: p.current.splats.clone().into(),
                };

                if let Err(err) = ir.save_json(path) {
                    msg_error(err);
                }
            }
        });
        if closed {
            return;
        }

        ui.separator();

        let p = self.project_state.as_loaded_mut();
        let name = &mut p.meta.name;
        ui.text_edit_singleline(name);

        ui.horizontal(|ui| {
            ui.label("Background:");

            let srgba = &mut p.ui.background;
            let changed =
                ui.color_edit_button_srgba_premultiplied(srgba).changed();
            if changed {
                p.sync_bg_from_ui();
            }
        });

        ui.separator();

        let mem_id = egui::Id::unique("ui_left_memory");
        let mut memory = ui.memory_mut(|mem| {
            mem.data
                .get_persisted_mut_or_default::<LeftMemory>(mem_id)
                .clone()
        });

        let n = &mut memory.splats_count;
        egui::Slider::new(n, 1..=100_000).logarithmic(true).ui(ui);

        if ui.button("Spawn").clicked() {
            let splats =
                crate::init::splats(&p.reference, *n, rand::random());
            let _ = p.learner.cmd_tx.send(Cmd::ExtendSplats { splats });
        }

        if ui.button("Respawn").clicked() {
            let splats =
                crate::init::splats(&p.reference, *n, rand::random());
            let _ = p.learner.cmd_tx.send(Cmd::SetSplats { splats });
        }

        if ui.button("Clear").clicked() {
            let _ = p.learner.cmd_tx.send(Cmd::SetSplats {
                splats: Default::default(),
            });
        }

        ui.separator();

        if ui.button("Run").clicked() {
            let _ = p.learner.cmd_tx.send(Cmd::Run {
                scheduler: Box::new(scheduler::default(
                    2000,
                    1.,
                    None,
                    Some(50),
                    0,
                )),
            });
        }

        if ui.button("Refine").clicked() {
            let _ = p.learner.cmd_tx.send(Cmd::Run {
                scheduler: Box::new(scheduler::default(
                    2000,
                    0.5,
                    Some(0.01),
                    None,
                    0,
                )),
            });
        }

        if ui.button("Run-NoRedis").clicked() {
            let _ = p.learner.cmd_tx.send(Cmd::Run {
                scheduler: Box::new(scheduler::default(
                    2000, 1., None, None, 0,
                )),
            });
        }

        if ui.button("Redis").clicked() {
            let _ = p.learner.cmd_tx.send(Cmd::Run {
                scheduler: Box::new(scheduler::redistribute(
                    1.,
                    rand::random(),
                )),
            });
        }

        ui.separator();

        ui.horizontal(|ui| {
            ui.label("TemplId: ");
            egui::DragValue::new(&mut memory.templ_id_img).ui(ui);
        })
        .response
        .on_hover_text("Client template id for ClientUIImageControl");

        ui.horizontal(|ui| {
            ui.label("TemplIdC: ");
            egui::DragValue::new(&mut memory.templ_id_container).ui(ui);
        })
        .response
        .on_hover_text("Client template id for ClientUIContainerControl");

        if memory.templ_id_container != 0 {
            ui.horizontal(|ui| {
                ui.label("PerFrameMax: ");
                egui::DragValue::new(&mut memory.per_frame_max).ui(ui);
            })
            .response
            .on_hover_text("Max control created per frame");
        }

        if ui.button("Export Lua").clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("Lua", &["lua"])
                .save_file()
        {
            p.splats_read_back();

            const TEMPL: &str =
                include_str!("../../lua_templates/simple.lua");
            const TEMPL_G: &str =
                include_str!("../../lua_templates/grouped.lua");

            let dims = UVec2::from(p.reference.dimensions()).as_vec2();
            let aspect_ratio = dims.x / dims.y;
            let canvas = Vec2::new(900. * aspect_ratio, 900.);

            let bg = p.current.background;
            let bg = if bg.w > 0. {
                bg.with_xyz(bg.xyz() / bg.w)
            } else {
                bg
            };
            let [bg_r, bg_g, bg_b, bg_a] =
                (bg * 255.).as_u8vec4().to_array();

            let bg = format!(
                "{bg_r}, {bg_g}, {bg_b}, {bg_a}, {}, {}",
                canvas.x, canvas.y
            );

            let mut splats = String::new();
            for (idx, &splat) in p.current.splats.iter().enumerate() {
                let [x, y] =
                    (splat.pos * canvas - canvas * 0.5).to_array();
                let [w, h] = (splat.size * canvas).to_array();
                let rot = splat.rot * (360. / core::f32::consts::TAU);

                let color = splat.color;
                let color = if color.w > 0. {
                    color.with_xyz(color.xyz() / color.w)
                } else {
                    color
                };
                let [r, g, b, a] = (color * 255.).as_u8vec4().to_array();

                let [sx, sy] = splat.scale.to_array();

                write!(&mut splats, "{{{x}, {y}, {w}, {h}, {rot}, {r}, {g}, {b}, {a}, {sx}, {sy}}}").unwrap();
                if idx + 1 != p.current.splats.len() {
                    write!(&mut splats, ",").unwrap();
                }
            }

            let src = if memory.templ_id_container == 0 {
                TEMPL
            } else {
                TEMPL_G
            };

            let data = src
                .replace(
                    "\"%controlId%\"",
                    &memory.templ_id_img.to_string(),
                )
                .replace(
                    "\"%grpControlId%\"",
                    &memory.templ_id_container.to_string(),
                )
                .replace(
                    "\"%perFrameMax%\"",
                    &memory.per_frame_max.to_string(),
                )
                .replace("\"%background%\"", &bg)
                .replace("\"%splats%\"", &splats);

            if let Err(err) = fs::write(path, data) {
                msg_error(err);
            }
        }

        ui.memory_mut(|mem| {
            mem.data.insert_persisted(mem_id, memory);
        });
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct LeftMemory {
    splats_count: usize,
    templ_id_img: u64,
    templ_id_container: u64,
    per_frame_max: u64,
}

impl Default for LeftMemory {
    fn default() -> Self {
        Self {
            splats_count: 1000,
            templ_id_img: 0,
            templ_id_container: 0,
            per_frame_max: 250,
        }
    }
}
