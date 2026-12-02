use std::{
    fmt::Display,
    fs,
    io::{self, BufReader, BufWriter},
    path::Path,
    sync::{
        Arc,
        mpsc::{self, Receiver},
    },
};

use anyhow::Context;
use glam::{U8Vec4, Vec2, Vec4};
use image::{DynamicImage, ImageBuffer, ImageEncoder, Rgba, codecs::png};
use serde::{Deserialize, Serialize};
use ulid::Ulid;

use crate::{
    app::Env,
    ir::Splat,
    learn::{self, Learner, ui::Cmd},
    utils::load_premultiplied,
};

#[derive(Default)]
pub enum State {
    #[default]
    None,
    Loading(Receiver<anyhow::Result<Project>>),
    Loaded(Project),
}

impl State {
    pub fn as_loaded_mut(&mut self) -> &mut Project {
        match self {
            State::Loaded(project) => project,
            _ => unreachable!(),
        }
    }
}

impl Drop for State {
    fn drop(&mut self) {
        if let State::Loaded(project) = self {
            let _ = project.learner.cmd_tx.send(Cmd::Stop);
        }
    }
}

pub struct Project {
    pub meta: Metadata,
    pub reference: ImageBuffer<Rgba<f32>, Vec<f32>>,
    pub current: Checkpoint,
    pub ui: UiState,
    pub learner: Arc<learn::ui::Shared>,
}

impl Project {
    const F_META: &'static str = "meta.ron";
    /// saved as premultiplied alpha
    const F_REFERENCE: &'static str = "reference.png";
    const F_CURRENT: &'static str = "current.cbor";

    fn dir(env: &Env) -> Box<Path> {
        env.data_dir.join("projects").into_boxed_path()
    }

    fn path(env: &Env, id: &Ulid) -> Box<Path> {
        Self::dir(env).join(id.to_string()).into_boxed_path()
    }

    pub fn new(env: &Env, img_path: &Path) -> anyhow::Result<Self> {
        let reference = load_premultiplied(img_path)
            .context("load reference image as premultiplied")?;
        let meta = Metadata {
            name: img_path
                .file_stem()
                .map(|it| it.to_string_lossy().to_string())
                .unwrap_or_else(|| "Unnamed".to_owned()),
            ..Default::default()
        };
        let current = Checkpoint::new(&reference);

        tracing::info!("new project {}", meta.id);

        Ok(Self::new_inner(env, meta, reference, current))
    }

    pub fn load(env: &Env, meta: Metadata) -> anyhow::Result<Self> {
        let path = Self::path(env, &meta.id);

        let reference = path.join(Self::F_REFERENCE);
        let reference =
            image::open(reference).context("load reference image")?;
        let reference = reference.into_rgba32f();

        let current = path.join(Self::F_CURRENT);
        let current = fs::OpenOptions::new()
            .read(true)
            .open(current)
            .map(BufReader::new)
            .context("load current checkpoint::open file")?;
        let current = ciborium::from_reader(current)
            .context("load current checkpoint::read and decode")?;

        Ok(Self::new_inner(env, meta, reference, current))
    }

    fn new_inner(
        env: &Env,
        meta: Metadata,
        reference: ImageBuffer<Rgba<f32>, Vec<f32>>,
        current: Checkpoint,
    ) -> Self {
        let ui = UiState::new(&current);
        let mut learner =
            Learner::new(env.gpu.clone(), &reference, Default::default());
        learner.set_background(current.background);
        let _ = learner.set_splats(&current.splats);
        let learner = learn::ui::spawn(env.egui.clone(), learner);

        Self {
            meta,
            reference,
            current,
            ui,
            learner,
        }
    }

    pub fn list_projects(env: &Env) -> anyhow::Result<Vec<Metadata>> {
        let mut result = vec![];

        let dir = Self::dir(env);
        if !fs::exists(&dir).context("check dir exists")? {
            return Ok(result);
        }

        for entry in fs::read_dir(dir).context("read dir")? {
            let entry = entry.context("read dir::read entry")?;
            let log_skip = |action: &str, err: &dyn Display| {
                tracing::warn!(
                    "scan {} as project failed when {action}: {err}",
                    entry.path().display()
                );
            };

            match entry.file_type() {
                Ok(ty) => {
                    if !ty.is_dir() {
                        tracing::trace!(
                            "skip {} for project: isn't dir",
                            entry.path().display()
                        );
                        continue;
                    }
                }
                Err(err) => {
                    log_skip("check entry type", &err);
                    continue;
                }
            };

            let id = match entry
                .file_name()
                .into_string()
                .map(|it| it.parse::<Ulid>())
            {
                Ok(Ok(id)) => id,
                Ok(Err(err)) => {
                    log_skip("parsing dir name as id", &err);
                    continue;
                }
                Err(_) => {
                    log_skip(
                        "reading dir name as id",
                        &"dir name isn't valid Unicode",
                    );
                    continue;
                }
            };

            let meta = entry.path().join(Self::F_META);
            let meta = match fs::read_to_string(meta) {
                Ok(meta) => meta,
                Err(err) => {
                    log_skip("reading metadata", &err);
                    continue;
                }
            };
            let meta: Metadata = match ron::from_str(&meta) {
                Ok(meta) => meta,
                Err(err) => {
                    log_skip("parsing metadata", &err);
                    continue;
                }
            };

            if id != meta.id {
                log_skip(
                    "checking invariant",
                    &"dir name not match metadata id",
                );
                continue;
            }

            result.push(meta);
        }

        Ok(result)
    }

    pub fn save(&self, env: &Env) -> anyhow::Result<()> {
        let path = Self::path(env, &self.meta.id);
        fs::create_dir_all(&path).context("create project dir")?;

        let meta = path.join(Self::F_META);
        let meta_content = ron::to_string(&self.meta).unwrap();
        fs::write(meta, meta_content).context("save meta::write file")?;

        let reference = path.join(Self::F_REFERENCE);
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(reference)
            .map(BufWriter::new)
        {
            Ok(writer) => {
                let reference =
                    DynamicImage::from(self.reference.clone())
                        .into_rgba16();
                let (width, height) = reference.dimensions();

                let encoder = png::PngEncoder::new_with_quality(
                    writer,
                    png::CompressionType::Fast,
                    png::FilterType::default(),
                );
                encoder
                    .write_image(
                        bytemuck::cast_slice(reference.as_raw()),
                        width,
                        height,
                        image::ExtendedColorType::Rgba16,
                    )
                    .context("save reference::write image")?;
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
            it => {
                it.context("save reference::open file")?;
            }
        }

        let current = path.join(Self::F_CURRENT);
        let current = fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .create(true)
            .open(current)
            .map(BufWriter::new)
            .context("save current checkpoint::open file")?;
        ciborium::into_writer(&self.current, current)
            .context("save current checkpoint::encode and write")?;

        Ok(())
    }
}

impl Project {
    pub fn sync_bg_from_ui(&mut self) {
        self.current.background = U8Vec4::from_array(self.ui.background)
            .as_vec4()
            .map(|it| it / 255.);
        let _ = self.learner.cmd_tx.send(Cmd::SetBackground {
            background: self.current.background,
        });
    }

    pub fn splats_read_back(&mut self) {
        let (ret_tx, ret_rx) = mpsc::sync_channel(1);
        let res =
            self.learner.cmd_tx.send(Cmd::ReadbackSplats { ret_tx });
        if res.is_ok() {
            let splats = ret_rx.recv().unwrap();
            self.current.splats = splats.into();
        } else {
            tracing::warn!("unexpected termination of command channel");
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metadata {
    pub id: Ulid,
    pub name: String,
}

impl Default for Metadata {
    fn default() -> Self {
        Self {
            id: Ulid::generate(),
            name: "Unnamed".to_owned(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checkpoint {
    /// premultiplied
    pub background: Vec4,
    pub splats: Vec<Splat>,
    pub blur_map: Vec<BlurStroke>,
}

impl Checkpoint {
    pub fn new(reference: &ImageBuffer<Rgba<f32>, Vec<f32>>) -> Self {
        let background = crate::init::background_color(reference);
        Self {
            background,
            splats: Vec::new(),
            blur_map: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlurStroke {
    /// 0 ~ 1, 1 = canvas height
    pub radius: f32,
    /// 0 ~ 1, 1 = start falloff at center
    pub feather: f32,
    pub value: u16,
    pub samples: Vec<BlurSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlurSample {
    /// 0 ~ 1, uv space, y-up
    pub pos: Vec2,
    /// 0 ~ 1
    pub alpha: f32,
}

pub struct UiState {
    pub background: [u8; 4],
}

impl UiState {
    fn new(current: &Checkpoint) -> Self {
        Self {
            background: current
                .background
                .map(|it| it * 255.)
                .as_u8vec4()
                .to_array(),
        }
    }
}
