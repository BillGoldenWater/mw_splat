// SPDX-FileCopyrightText: 2026 Golden_Water
//
// SPDX-License-Identifier: MPL-2.0

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result};
use clap::Parser;
use image::{ColorType, DynamicImage, ImageBuffer, Luma};
use mw_splat::{
    gpu::GpuContext,
    init::init,
    ir::Ir,
    learn::{Learner, scheduler},
    utils::{init_env, load_premultiplied},
};

#[derive(Parser)]
struct Cli {
    /// Image to load.
    #[arg(short = 'i', long)]
    input: PathBuf,

    /// Optional per-pixel blur kernel size map (grayscale).
    #[arg(short = 'b', long)]
    blur: Option<PathBuf>,

    /// Kernel size that a full intensity pixel of an 8-bit blur map maps to.
    #[arg(long, default_value_t = 255)]
    blur_max: u16,

    /// Optional initial splats JSON to load instead of running init.
    #[arg(short = 'R', long)]
    reuse: Option<PathBuf>,

    /// Splats to emit.
    #[arg(short = 'n', long, default_value_t = 8000)]
    splats: usize,

    /// Iterations to fit for.
    #[arg(short = 'I', long, default_value_t = 2000)]
    iters: u32,

    /// Redistribute every this many iterations.
    #[arg(short = 'r', long, default_value_t = 50)]
    redistribute: u32,

    /// Global learning-rate scale.
    #[arg(long, default_value_t = 1.0)]
    lr: f32,

    /// Additional refinement iterations after the main fit (0 to skip).
    #[arg(long, default_value_t = 2000)]
    refine: u32,

    /// End learning-rate for the refinement phase.
    #[arg(long, default_value_t = 0.01)]
    lr_refine_to: f32,

    /// Seed for intentionally random stuffs.
    #[arg(short = 'e', long, default_value_t = 0)]
    seed: u64,

    /// Output directory.
    #[arg(short = 'o', long, default_value = "./out")]
    output: PathBuf,
}

fn main() -> Result<()> {
    init_env();

    let cli = Cli::parse();
    let input = load_premultiplied(&cli.input)?;
    let gpu = GpuContext::new()?;

    let mut ir = match &cli.reuse {
        Some(path) => Ir::load_json(path)?,
        None => init(&input, cli.splats, cli.seed),
    };
    let mut learner = Learner::new(gpu, &input, Default::default());
    learner.set_background(ir.background);
    let _ = learner.set_splats(&ir.splats);
    if let Some(blur) = &cli.blur {
        learner.set_blur_map(&load_blur_map(blur, cli.blur_max)?);
    }
    learner.run(scheduler::default(
        cli.iters,
        cli.lr,
        None,
        Some(cli.redistribute),
        cli.seed,
    ));
    tracing::info!(
        "main run loss: {:.6e}, PSNR {:.2} dB",
        learner.read_loss(),
        learner.read_psnr()
    );
    if cli.refine != 0 {
        learner.run(scheduler::default(
            cli.refine,
            cli.lr * 0.5,
            Some(cli.lr_refine_to),
            None,
            cli.seed,
        ));
        tracing::info!(
            "refine loss: {:.6e}, PSNR {:.2} dB",
            learner.read_loss(),
            learner.read_psnr()
        );
    }
    ir.splats = learner.read_splats();

    std::fs::create_dir_all(&cli.output)?;
    ir.save_json(cli.output.join("splats.json"))?;

    DynamicImage::ImageRgba32F(learner.render())
        .into_rgba8()
        .save(cli.output.join("render.png"))?;

    DynamicImage::ImageRgba32F(learner.render_outlined())
        .into_rgba8()
        .save(cli.output.join("render_outlined.png"))?;

    Ok(())
}

fn load_blur_map(
    path: &Path,
    max_kernel_size: u16,
) -> Result<ImageBuffer<Luma<u16>, Vec<u16>>> {
    let image = image::open(path)
        .with_context(|| format!("failed to load {}", path.display()))?;

    let is_8_bit = matches!(
        image.color(),
        ColorType::L8
            | ColorType::La8
            | ColorType::Rgb8
            | ColorType::Rgba8
    );
    if !is_8_bit {
        return Ok(image.to_luma16());
    }

    let source = image.to_luma8();
    Ok(ImageBuffer::from_fn(
        source.width(),
        source.height(),
        |x, y| {
            let value = u32::from(source.get_pixel(x, y).0[0]);
            Luma([
                ((value * u32::from(max_kernel_size) + 127) / 255) as u16
            ])
        },
    ))
}
