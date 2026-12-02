use std::{
    collections::VecDeque,
    sync::{
        Arc, RwLock,
        atomic::{self, AtomicBool},
        mpsc,
    },
};

use eframe::egui;
use glam::Vec4;
use ulid::Ulid;
use wgpu::{PollType, SubmissionIndex};

use super::{Learner, buffers::Buffers};
use crate::{
    gpu::ProfilingExt,
    ir,
    learn::{
        gpu_types::{LearnTimestamps, RedistributeTimestamps},
        scheduler::Scheduler,
    },
};

struct Loop {
    state: State,

    learner: Learner,
    shared: Arc<Shared>,
    cmd_rx: mpsc::Receiver<Cmd>,
}

enum State {
    Init,
    Idle,
    Run {
        scheduler: Box<dyn Scheduler + Send>,
        iter_num: u32,
        pending: VecDeque<SubmissionIndex>,
    },
    Stop,
}

pub fn spawn(egui: egui::Context, learner: Learner) -> Arc<Shared> {
    let (cmd_tx, cmd_rx) = mpsc::channel();

    let shared: Arc<Shared> = Shared {
        id: Ulid::generate(),
        egui,
        cmd_tx,

        buffers: learner.buffers.clone().into(),
        buffer_changed: AtomicBool::new(false),

        stats: Stats::default().into(),

        running: AtomicBool::new(false),
    }
    .into();

    let mut r#loop = Loop {
        state: State::Init,

        learner,
        shared: shared.clone(),
        cmd_rx,
    };

    std::thread::spawn(move || {
        tracing::debug!(id = %r#loop.shared.id, "spawned");
        r#loop.run();
    });

    shared
}

impl Loop {
    fn run(&mut self) {
        loop {
            let running = matches!(self.state, State::Run { .. });
            self.shared.running.store(running, atomic::Ordering::SeqCst);
            match self.state {
                State::Init => {
                    tracing::debug!(id = %self.shared.id, "State::Init");
                    self.run_init()
                }
                State::Idle => self.run_idle(),
                State::Run { .. } => self.run_run(),
                State::Stop => {
                    tracing::debug!(id = %self.shared.id, "State::Stop");
                    self.learner.gpu.poll_blocking();
                    break;
                }
            }
        }
    }

    fn run_init(&mut self) {
        assert!(matches!(self.state, State::Init));

        if self.learner.run_render() {
            self.buffer_sync();
        }
        self.repaint();

        self.state = State::Idle;
    }

    fn run_idle(&mut self) {
        assert!(matches!(self.state, State::Idle));

        #[expect(unused_must_use)]
        self.handle_cmd(true);
    }

    fn run_run(&mut self) {
        macro_rules! as_run {
            ($($tt:tt)*) => {
                let State::Run {
                    $($tt)*,
                    ..
                } = &mut self.state
                else {
                    unreachable!()
                };
            };
        }

        macro_rules! ensure_no_overflow {
            () => {
                self.learner.gpu.poll_blocking();
                if let Some((it, _)) = self
                    .learner
                    .bin_overflow_reader
                    .try_resolve_read_pod()
                    && it.overflow > 0
                {
                    as_run!(iter_num);
                    *iter_num = it.iter_num;
                    if self.learner.grow_bin_data() {
                        self.buffer_sync();
                    }
                    return;
                }
            };
        }

        if self.handle_cmd(false) {
            return;
        }

        as_run!(iter_num, scheduler);
        let Some(schedule) = scheduler.step(&self.learner, *iter_num)
        else {
            ensure_no_overflow!();
            let mut stats = self.shared.stats.write().unwrap();
            stats.psnr = self.learner.read_psnr();
            self.state = State::Idle;
            return;
        };

        tracing::debug!(
            "issuing iter: {iter_num}, lr: {lr}",
            lr = schedule.lr_scale
        );
        let cmd = self.learner.step(*iter_num, schedule.lr_scale);
        self.repaint_queue();
        let idx = self.learner.gpu.submit([cmd]);
        as_run!(pending);
        pending.push_back(idx);

        if let Some(redistribute) = schedule.redistribute {
            ensure_no_overflow!();
            pending.clear();

            as_run!(iter_num);
            if self.learner.run_redistribute(redistribute, *iter_num) {
                self.buffer_sync();
            }
        }

        let overflow_res =
            self.learner.bin_overflow_reader.try_resolve_read_pod();
        if let Some((it, _)) = overflow_res
            && it.overflow > 0
        {
            as_run!(iter_num);
            *iter_num = it.iter_num;
            if self.learner.grow_bin_data() {
                self.buffer_sync();
            }
        }

        let mut stats = self.shared.stats.write().unwrap();
        as_run!(iter_num);
        stats.progress = schedule.progress;
        stats.iter_num = *iter_num;
        stats.lr = schedule.lr_scale;

        if let Some((ts, _)) = self.learner.learn_profiling.try_read() {
            stats.last_learn_ts = Some(ts.normalized(&self.learner.gpu));
        }
        if let Some((ts, _)) =
            self.learner.redistribute_profiling.try_read()
        {
            stats.last_redistribute_ts =
                Some(ts.normalized(&self.learner.gpu));
        }
        drop(stats);

        as_run!(pending);
        if pending.len() >= 2 {
            self.learner
                .gpu
                .device()
                .poll(PollType::Wait {
                    submission_index: pending.pop_front(),
                    timeout: None,
                })
                .unwrap();
        }

        as_run!(iter_num);
        *iter_num += 1;
    }

    /// # Returns
    /// true if state changes
    #[must_use]
    fn handle_cmd(&mut self, blocking: bool) -> bool {
        let res = if blocking {
            self.cmd_rx
                .recv()
                .map_err(|_| mpsc::TryRecvError::Disconnected)
        } else {
            self.cmd_rx.try_recv()
        };

        let cmd = match res {
            Ok(cmd) => cmd,
            Err(mpsc::TryRecvError::Empty) => return false,
            Err(mpsc::TryRecvError::Disconnected) => {
                tracing::warn!(
                    "unexpected termination of command channel"
                );
                self.state = State::Stop;
                return true;
            }
        };

        match cmd {
            Cmd::Stop => {
                self.state = State::Stop;
                true
            }
            Cmd::SetBackground { background } => {
                self.learner.set_background(background);
                if self.learner.run_render() {
                    self.buffer_sync();
                }
                self.repaint();
                false
            }
            Cmd::ExtendSplats { splats } => {
                let mut changed = self.learner.extend_splats(&splats);
                changed |= self.learner.run_render();
                if changed {
                    self.buffer_sync();
                }
                self.repaint();
                false
            }
            Cmd::SetSplats { splats } => {
                let mut changed = self.learner.set_splats(&splats);
                changed |= self.learner.run_render();
                if changed {
                    self.buffer_sync();
                }
                self.repaint();
                false
            }
            Cmd::Run { scheduler } => {
                self.state = State::Run {
                    scheduler,
                    iter_num: 0,
                    pending: Default::default(),
                };
                true
            }
            Cmd::ReadbackSplats { ret_tx } => {
                let _ = ret_tx.send(self.learner.read_splats());
                false
            }
        }
    }

    fn buffer_sync(&self) {
        let mut buffers = self.shared.buffers.write().unwrap();
        *buffers = self.learner.buffers.clone();
        drop(buffers);
        self.shared
            .buffer_changed
            .store(true, atomic::Ordering::Release);
    }

    fn repaint(&self) {
        self.shared.egui.request_repaint();
    }

    fn repaint_queue(&self) {
        let shared = self.shared.clone();
        self.learner.gpu.on_submitted_work_done(move || {
            shared.egui.request_repaint();
        });
    }
}

pub enum Cmd {
    Stop,
    SetBackground {
        background: Vec4,
    },
    ExtendSplats {
        splats: Box<[ir::Splat]>,
    },
    SetSplats {
        splats: Box<[ir::Splat]>,
    },
    Run {
        scheduler: Box<dyn Scheduler + Send>,
    },
    ReadbackSplats {
        ret_tx: mpsc::SyncSender<Box<[ir::Splat]>>,
    },
}

pub struct Shared {
    pub id: Ulid,
    pub egui: egui::Context,
    pub cmd_tx: mpsc::Sender<Cmd>,

    pub buffers: RwLock<Buffers>,
    pub buffer_changed: AtomicBool,

    pub stats: RwLock<Stats>,

    // HACK: mitigate https://github.com/emilk/egui/pull/8615
    pub running: AtomicBool,
}

#[derive(Default)]
pub struct Stats {
    pub progress: f32,
    pub iter_num: u32,
    pub lr: f32,
    pub psnr: f32,
    pub last_learn_ts: Option<LearnTimestamps>,
    pub last_redistribute_ts: Option<RedistributeTimestamps>,
}
