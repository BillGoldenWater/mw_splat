use std::{path::Path, sync::mpsc, thread};

use anyhow::Context;
use eframe::egui::{self, text::LayoutJob};

use crate::{
    app::project::{self, Project},
    utils::rfd_ext::{msg_error, msg_error_fatal},
};

impl crate::app::App {
    pub fn ui_center(&mut self, ui: &mut egui::Ui) {
        let panel =
            if matches!(self.project_state, project::State::Loaded(_)) {
                egui::CentralPanel::no_frame()
            } else {
                egui::CentralPanel::default()
            };

        panel.show(ui, |ui| match &self.project_state {
            project::State::None => self.ui_center_no_project(ui),
            project::State::Loading(_) => self.ui_center_loading(ui),
            project::State::Loaded(_) => self.ui_center_loaded(ui),
        });
    }

    fn ui_center_no_project(&mut self, ui: &mut egui::Ui) {
        if ui.button("Open Image").clicked() {
            let all_ext = image::ImageFormat::all()
                .filter(|it| it.reading_enabled())
                .flat_map(|it| it.extensions_str())
                .copied()
                .collect::<Box<[&str]>>();

            let mut picker = rfd::FileDialog::new()
                .add_filter("All supported", &all_ext);

            for it in image::ImageFormat::all()
                .filter(|it| it.reading_enabled())
            {
                let name = format!("{it:?}");
                picker = picker.add_filter(name, it.extensions_str());
            }

            if let Some(path) = picker.pick_file() {
                self.project_create_new(path);
            }
        }

        let existing_projects =
            match project::Project::list_projects(&self.env)
                .context("list projects")
            {
                Ok(projects) => projects,
                Err(err) => {
                    msg_error_fatal(err);
                    std::process::exit(1);
                }
            };

        if !existing_projects.is_empty() {
            ui.separator();

            for meta in existing_projects {
                let mut item =
                    |ui: &mut egui::Ui, meta: project::Metadata| {
                        let load = ui.button("Load").clicked();

                        let mut job = LayoutJob::default();
                        job.append(
                            &meta.name,
                            0.0,
                            egui::TextFormat::default(),
                        );
                        job.append(
                            &format!("#{}", meta.id),
                            5.0,
                            egui::TextFormat {
                                color: ui
                                    .style()
                                    .visuals
                                    .weak_text_color(),
                                ..Default::default()
                            },
                        );

                        ui.label(job);

                        if load {
                            self.project_load_existing(meta);
                        }
                    };

                ui.push_id(meta.id, |ui| {
                    ui.horizontal(|ui| item(ui, meta));
                });
            }
        }
    }

    fn project_load_existing(&mut self, meta: project::Metadata) {
        tracing::info!("loading project {}", meta.id);

        let (tx, rx) = mpsc::sync_channel(1);
        let env = self.env.clone();

        thread::spawn(move || {
            let _ = tx.send(Project::load(&env, meta));
            env.egui.request_repaint();
        });

        self.project_state = project::State::Loading(rx);
    }

    fn project_create_new(&mut self, path: impl Into<Box<Path>>) {
        let path = path.into();

        tracing::info!("creating project from image {}", path.display());

        let (tx, rx) = mpsc::sync_channel(1);
        let env = self.env.clone();

        thread::spawn(move || {
            let _ = tx.send(Project::new(&env, &path));
            env.egui.request_repaint();
        });

        self.project_state = project::State::Loading(rx);
    }

    fn ui_center_loading(&mut self, ui: &mut egui::Ui) {
        let project::State::Loading(rx) = &self.project_state else {
            unreachable!()
        };

        match rx.try_recv() {
            Ok(Ok(project)) => {
                self.project_state = project::State::Loaded(project);
                self.ui_center_loaded(ui);
            }
            Ok(Err(err)) => {
                msg_error(err);
                self.project_state = project::State::None;
            }
            Err(mpsc::TryRecvError::Empty) => {
                ui.label("Loading...");
            }
            Err(err) => {
                msg_error(err);
                self.project_state = project::State::None;
            }
        };
    }
}
