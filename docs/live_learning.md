# Study data modes: pre-recorded vs. live learning

Every study phase (setup) can run in one of two modes:

| Mode | What happens between rounds | Enabled by |
| --- | --- | --- |
| **Pre-recorded** (passive data collection) | The UI steps through the experiment's pre-computed checkpoints. | default |
| **Live learning** | Submitted feedback is used to retrain the reward model and the RL agent, then new trajectories are sampled from the updated agent and shown in the next round. | `backend_config.feedbackModelTrainingEnabled: true` in the setup, **or** start the server with `SIMULATE_TRAINING=false` (forces live mode for all phases) |

Live learning works for both the standard feedback interface (baseline / mixed phases) and the
visual interactive (active learning) interface. Only the visual interactive interface computes the
2D projection and the reward/uncertainty grid; the other phases skip this step.

## Configuration

Optional keys in `backend_config.feedbackModelConfig`:

| Key | Default | Meaning |
| --- | --- | --- |
| `num_iterations` | remaining checkpoints of the setup experiment (else 5) | number of retraining rounds per phase |
| `n_trajectories` | 15 | trajectories sampled per round ($\binom{15}{2} = 105$ unique pairs) |
| `phase1_comparisons` | 20 | pairwise comparisons shown in Phase 1 (initial cold-start round) |
| `subsequent_comparisons` | 15 | pairwise comparisons shown in each subsequent phase (Phase 2+) |
| `segment_length` | 200 | max. steps per trajectory |
| `rl_steps_per_iteration` | 100 000 (env `RLHFBLENDER_LIVE_RL_STEPS`) | RL training steps per round (main knob for round duration) |
| `n_workers` | `min(n_trajectories, cpu_count - 2, 8)` | parallel rollout worker processes |
| `init_from_checkpoint` | `true` | start from the policy of the setup's checkpoint (`rl_model_<ckpt>_steps.zip`) |
| `vec_env_type` | `subproc` (env `RLHFBLENDER_LIVE_VEC_ENV`) | vectorized env type for RL training |
| `rl_hyperparams` | – | dict overriding the algorithm hyperparams, e.g. `{"n_envs": 64, "n_steps": 128, "batch_size": 512, "n_epochs": 10}` |

Environment variables:

* `RLHFBLENDER_LIVE_WORKERS`: override the number of rollout workers
* `RLHFBLENDER_LIVE_VEC_ENV=dummy|subproc`: env type for RL training (default `subproc`)
* `RLHFBLENDER_LIVE_TORCH_THREADS`: torch threads during RL training (default 4)
* `RLHFBLENDER_LIVE_PROJECT`: project the per-session live experiments are attached to
  (default `RLHF-Blender-Live`)

## RL training throughput (benchmark)

MetaWorld sweep-into, 10-core Apple Silicon, full training stack (VecNormalize + learned-reward
wrapper with an active 4-model ensemble). Script: `bench_rl_parallel.py` (see PR notes).

| Config | Wall time per 100K steps |
| --- | --- |
| PPO, 16 envs, n_steps 256, batch 64, 20 epochs (current yml), dummy / subproc | 82 s / 67 s |
| PPO, 16 envs, batch 256, 10 epochs, dummy / subproc | 35 s / 22 s |
| PPO, 32 envs, batch 256, 10 epochs, subproc (4 threads) | 18 s |
| PPO, 64 envs, n_steps 128, batch 512, 10 epochs, subproc | 17 s |
| PPO, 64 envs, n_steps 256, batch 1024, 10 epochs, subproc | 15 s |
| SAC default (1 env, UTD 1) | ~500 s |
| SAC, 1 env, train_freq 4 (UTD 0.25) | ~200 s |
| SAC, 8 envs, gradient_steps 2 (UTD 0.25), subproc | ~95-125 s |
| SAC, 8 envs, gradient_steps 1 (UTD 0.125), subproc | ~70 s |

Env stepping alone saturates at ~4.5K steps/s with `DummyVecEnv` (≥8 envs) and ~10K steps/s with
`SubprocVecEnv` (16-32 envs); beyond 32 envs there is no further gain on this machine.

**Live default:** PPO (SB3), 32 subproc envs, `n_steps` 256, `batch_size` 1024, `n_epochs` 10
(`DEFAULT_LIVE_PPO_HYPERPARAMS` in `routes/dynamic_rlhf.py`, disable with
`RLHFBLENDER_LIVE_PPO_DEFAULTS=0`, override per setup via `rl_hyperparams`).

Batch-size ablation (PPO, 32 subproc envs, n_steps 256, 4 threads), time per 100K steps:

| batch / epochs | 256/10 | 512/10 | 1024/10 | 2048/10 | 4096/10 | 512/5 | 1024/5 | 2048/5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| time | 20 s | 18 s | 14 s | 17 s | 14 s | 15 s | 13 s | 14 s |

Above batch ~1024, collection (~10 s per 100K steps) dominates.

### Ground-truth reward learning ablation (performance vs. wall-clock time)

Trained on `metaworld-sweep-into-v3` with ground-truth rewards + `VecNormalize(norm_obs=True, norm_reward=True)`
for **300 s of pure training wall-clock time** per run (2 seeds: 0 and 1; evaluated every ~16 s on
20 deterministic episodes, evaluation time excluded from the 300 s budget):

| Config (`n_steps=256`, `lr=3e-4`) | Grad steps / rollout | Steps in 300s (throughput) | Time to ≥50% / ≥80% success | Peak success | Mean success (90–300 s) | Mean return (90–300 s) |
| --- | --- | --- | --- | --- | --- | --- |
| `offline-e16-bs64-ep20` | 1 280 | 588K (1 960/s) | never / never | 0% | 0% | 36 |
| `e32-bs256-ep10` | 320 | 1.85M (6 155/s) | 174 s / 198 s | 85% | 24% | 814 |
| `e32-bs512-ep10` | 160 | 2.17M (7 216/s) | **111 s** / 111 s (1/2 seeds) | 83% | 31% | 924 |
| `e32-bs1024-ep10` | 80 | **2.28M (7 586/s)** | **118 s / 165 s (both seeds)** | **95%** | **44%** | **1 532** |

Success rate and return averaged across seeds by training wall-clock window:

| Config | 0–60 s | 60–120 s | 120–180 s | 180–240 s | 240–300 s |
| --- | --- | --- | --- | --- | --- |
| `offline-e16-bs64-ep20` | 0.0% (25) | 0.0% (26) | 0.0% (70) | 0.0% (25) | 0.0% (16) |
| `e32-bs256-ep10` | 3.8% (202) | 10.0% (650) | 28.1% (836) | 25.6% (772) | 20.0% (812) |
| `e32-bs512-ep10` | 0.6% (341) | 16.9% (1 046) | 50.6% (1 371) | 17.5% (571) | 25.5% (665) |
| `e32-bs1024-ep10` | **7.5% (444)** | **17.5% (834)** | **45.6% (1 634)** | **45.0% (1 659)** | **48.5% (1 555)** |

With a 32-env buffer (`8 192` transitions), `batch_size=1024` (80 updates/rollout) and `batch_size=512`
(160 updates/rollout) both reach ≥50% success in ~110–118 s (~750K–850K steps), ~60 s faster than
`batch_size=256`. Furthermore, `batch_size=1024` avoids the late-training policy collapse seen with
smaller minibatches (where 160–1 280 updates per rollout at `lr=3e-4` cause excessive policy drift).

SBX (JAX PPO, sbx-rl 0.28 / jax 0.11, CPU) on the same stack: 16 s vs. 20 s (batch 256), 14 s vs.
17 s (512), 15 s vs. 16.5 s (1024) and 14 s vs. 12 s (2048/5, slower). The speed-up is limited
because only the update step gets faster. It also needs SB3 ≥ 2.9 and JAX, and its checkpoints are
not compatible with the SB3 zips used by rollout workers and projections, so it is not used.

### PufferLib-inspired rollout optimizations (`BatchedSubprocVecEnv` + fast RLHF eval)

Profiling `SawyerSweepIntoGoalEnvV3.step()` and `SubprocVecEnv(32)` revealed three rollout bottlenecks:

1. **Gymnasium `PassiveEnvChecker` overhead (`disable_env_checker=True`)**: MetaWorld V3's observation
   space has equal `low == high` bounds on fixed goal dimensions, causing `PassiveEnvChecker` to run
   bounds checks and trigger `logger.warn(...)` stack inspections on every step. Disabling it doubles
   32-env `SubprocVecEnv` throughput from ~10.0K to **20.6K steps/s** (`4.86 s / 100K`).
2. **Unused ground-truth shaped reward in RLHF training (`fast_rlhf=True`)**: Inside MetaWorld's
   `step()`, MuJoCo physics (`mj_step` + `mj_forward`) takes only ~21% of step time (`~56 µs`),
   whereas `_gripper_caging_reward` (6 calls to `reward_utils.tolerance`, 5 MuJoCo string body
   lookups, and contact-force list comprehensions) takes ~68% (`~186 µs`). During RLHF training,
   `RewardVecEnvWrapper` overwrites `reward` anyway and `MetaWorldMonitor` only reads
   `info["success"]`. Computing only `info["success"]` during RLHF training raises 32-env throughput
   to **25.7K steps/s** (`3.89 s / 100K`). (Disable with `RLHFBLENDER_FAST_MW_EVAL=0`.)
3. **Sub-batched multi-env workers (`BatchedSubprocVecEnv`, `RLHFBLENDER_VEC_WORKERS=8`)**: Inspired
   by PufferLib's `Multiprocessing` vectorization, grouping 32 environments into **8 worker processes
   × 4 envs per worker** (and stripping unused per-step `info` keys) cuts OS pipe IPC and process
   context switches by 4× on a 10-core CPU, reaching **30.2K steps/s (`3.31 s / 100K`)** for env
   stepping and **9.58 s / 100K steps (`10 441 steps/s`: `5.72 s` rollout + `3.86 s` PPO update)**
   for the full PPO + RLHF ensemble + `VecNormalize` loop.

### Pairwise comparison sample-size benchmark & reward-model tuning

To evaluate how many pairwise comparisons are realistically needed in a live study, we benchmarked:
1. **Held-out reward model accuracy & rank correlation** (`40` training trajectories vs. `20` held-out test trajectories on `metaworld-sweep-into-v3`, pairs labeled by ground-truth trajectory return):

| Pairwise comparisons ($N$) | Legacy RM (`lr=1e-5, accum=32, ep=10`) Test Pair Acc / Spearman | Tuned RM (`lr=3e-4, accum=1, ep=25, seg=200`) Test Pair Acc / Spearman | Tuned RM + 50-step sub-segments (`lr=3e-4, accum=1, ep=25`) Test Pair Acc / Spearman / Step Pearson |
| --- | --- | --- | --- |
| `5` pairs | 65.8% / 0.394 | 53.7% / 0.059 | 60.5% / 0.293 / 0.053 |
| `10` pairs | 65.8% / 0.453 | 58.4% / 0.253 | 61.6% / 0.400 / 0.110 |
| `20` pairs | 64.2% / 0.414 | 68.9% / 0.484 | **74.7% / 0.639 / 0.140** |
| `40` pairs | 63.2% / 0.394 | **79.5% / 0.687** | **76.8% / 0.672 / 0.206** |
| `80` pairs | 65.8% / 0.450 | **78.4% / 0.699** | 72.1% / 0.565 / 0.122 |

2. **End-to-end 3-phase live PPO + Reward Model loop** starting from the 300K pretrained checkpoint (`rl_model_300000_steps.zip`, initial return `112.7`, success `5%`), grading candidate pairs by ground-truth return:

| Configuration | Phase 0 (Init) | Phase 1 | Phase 2 | Phase 3 | Peak Return (Success) |
| --- | --- | --- | --- | --- | --- |
| Unmodified baseline (`10` pairs/phase, `lr=1e-5, accum=32`) | 112.7 (5%) | 20.0 (0%) | 84.7 (5%) | 69.6 (0%) | 112.7 (5%) |
| Fixed pipeline, `5` pairs/phase (`15` total, `10` cands/phase) | 112.7 (5%) | 179.7 (10%) | 117.3 (10%) | 109.7 (10%) | 179.7 (10%) |
| Fixed pipeline, `10` pairs/phase (`30` total, `10` cands/phase) | 112.7 (5%) | 99.2 (10%) | **185.8 (25%)** | 108.3 (20%) | **316.1 (25%)** (at 100K/phase) |
| Fixed pipeline, `20` pairs/phase (`60` total, `15` cands/phase) | 112.7 (5%) | **349.0 (20%)** (100K) / 173.2 (10%) (50K) | **333.1 (25%)** (100K) | **266.3 (20%)** (50K) | **349.0 (25%)** |
| Fixed pipeline, `40` pairs/phase (`120` total, `20` cands/phase) | 112.7 (5%) | 183.4 (15%) | 116.2 (5%) | **186.1 (20–25%)** | **186.1 (25%)** |

Key takeaways implemented in the live pipeline:
* **Why the unmodified baseline struggled**: (a) `UnifiedNetwork` defaulted to `learning_rate=1e-5` with `accumulate_grad_batches=32` and `10` epochs (tuned for 10K+ offline chunks), which only took ~10 tiny gradient updates on human-scale buffers (`val_loss` stayed at `0.691 ≈ ln(2)`), and (b) when resuming from a ground-truth pretrained checkpoint (`rl_model_300000_steps.zip`), `VecNormalize` inherited `ret_rms.std ≈ 32.3` (`count = 1M`) from ground-truth rewards while the critic (`value_net`) still predicted on the ground-truth scale, causing a large value-scale shock on the first RLHF update.
* **Sweet spot for human pairwise collection**: **20 comparisons in Phase 1** followed by **15 comparisons in each subsequent phase** (drawn from **15 candidate trajectories** per phase, reaching 35 cumulative pairs in Phase 2 and 50 in Phase 3) immediately clears the 20-pair cold-start threshold (`~75%` held-out accuracy, `Spearman ≈ 0.64`) in Phase 1 and triples initial return (`112.7 → 266–349`, `5% → 25%` success) without fatiguing the annotator.

For the full publication-ready ablation tables and analysis, see [`docs/live_learning_ablation_appendix.md`](live_learning_ablation_appendix.md).

## Data flow of one live round

1. The UI submits the round's feedback (`/data/submit_session?saveDynamicRLHFFormat=true`).
2. `/dynamic_rlhf/train_iteration?mode=live&...` starts the round in the background. Each session
   writes into its own experiment (`<base experiment>-live-<session>`), so pre-recorded experiments
   are never modified and parallel participants do not collide.
3. Feedback is loaded (and moved to `sessions/<id>/consumed/phase_<n>/`), the reward models are
   trained, and the agent is trained for `rl_steps_per_iteration` steps.
4. Trajectories are collected by a persistent, pre-warmed process pool. Workers write episode files,
   videos, thumbnails and env states directly; the full checkpoint is saved concurrently.
5. Reward-model uncertainty is computed for all steps in one batched pass.
6. Visual interactive interface only: projection + reward/uncertainty grid are computed in a
   persistent worker process.
7. The new checkpoint is added to the live experiment; the UI switches to it.

`/dynamic_rlhf/get_training_status` reports the stage, progress and per-stage `timings` (seconds).
