use crate::learn::Learner;

pub trait Scheduler {
    /// return None if no more iteration,
    /// this should be pure
    fn step(
        &self,
        learner: &Learner,
        iter_num: u32,
    ) -> Option<ScheduleStep>;
}

impl<F> Scheduler for F
where
    F: Fn(&Learner, u32) -> Option<ScheduleStep>,
{
    fn step(
        &self,
        learner: &Learner,
        iter_num: u32,
    ) -> Option<ScheduleStep> {
        self(learner, iter_num)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ScheduleStep {
    pub progress: f32,
    pub lr_scale: f32,
    pub redistribute: Option<RedistributeStep>,
}

#[derive(Debug, Clone, Copy)]
pub struct RedistributeStep {
    pub seed: u32,
}

pub fn default(
    iters: u32,
    lr_scale: f32,
    lr_anneal_to: Option<f32>,
    redistribute_every: Option<u32>,
    seed: u64,
) -> impl Scheduler {
    move |_learner: &Learner, iter_num: u32| {
        if iter_num >= iters {
            return None;
        }

        let progress = iter_num as f32 / iters as f32;
        let lr_scale = match lr_anneal_to {
            Some(min) => {
                let c =
                    0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
                lr_scale * (min + (1.0 - min) * c)
            }
            None => lr_scale,
        };

        let redistribute = redistribute_every
            .filter(|every| *every > 0)
            .filter(|every| {
                iter_num > 0 && iter_num.is_multiple_of(*every)
            })
            .map(|_| RedistributeStep {
                seed: hash_seed(seed, iter_num),
            });

        Some(ScheduleStep {
            progress,
            lr_scale,
            redistribute,
        })
    }
}

pub fn redistribute(lr_scale: f32, seed: u64) -> impl Scheduler {
    move |_learner: &Learner, iter_num: u32| {
        if iter_num >= 2 {
            return None;
        }

        if iter_num >= 1 {
            return Some(ScheduleStep {
                progress: 1.,
                lr_scale,
                redistribute: None,
            });
        };

        let redistribute = Some(RedistributeStep {
            seed: hash_seed(seed, iter_num),
        });

        Some(ScheduleStep {
            progress: 0.,
            lr_scale,
            redistribute,
        })
    }
}

fn hash_seed(base: u64, iter_num: u32) -> u32 {
    let mut x =
        base ^ u64::from(iter_num).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 31)) as u32
}
