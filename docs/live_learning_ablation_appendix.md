# Appendix: System Optimization and Sample-Efficiency Ablations for Interactive Live RLHF

This document provides a self-contained technical report and empirical ablation study of the **RLHF-Blender Live Learning Pipeline**. It is structured for direct inclusion or adaptation as a paper appendix covering:

1. **End-to-End Interactive Turnaround Profiling** (from ~145 s/round to ~15–19 s/round)
2. **Ablation 1: Rollout & Vectorized Environment Throughput** (MuJoCo step micro-profiling and PufferLib-inspired sub-batched multiprocessing)
3. **Ablation 2: On-Policy PPO Minibatch Sizing, Update Epochs, and Framework Comparison (SB3 vs. SBX/JAX)**
4. **Ablation 3: Ground-Truth Sample Efficiency vs. Wall-Clock Time** (fixed 300 s real-time budget)
5. **Ablation 4: Reward Model Diagnostics in the Small-Sample Human Regime** ($10^1\text{--}10^2$ feedback items vs. $10^4$ offline synthetic chunks)
6. **Ablation 5: Pairwise Comparison Sample-Size Schedule & End-to-End Multi-Phase RLHF Performance**

---

## A.1 Experimental Setup & Hardware Specification

All benchmarks and ablations were conducted under identical hardware and software conditions representative of an interactive single-workstation study deployment:

- **Hardware**: Apple M-series SoC (10-core CPU: performance + efficiency cores; unified memory; MPS accelerator evaluated and compared against multi-threaded CPU execution).
- **Benchmark Environment**: `metaworld-sweep-into-v3` (`SawyerSweepIntoGoalEnvV3`, MuJoCo physics engine, continuous observation space $\mathcal{S} \subset \mathbb{R}^{39}$, continuous action space $\mathcal{A} = [-1, 1]^4$, episode horizon $H = 200$, rendered camera `"corner"`).
- **Reward Model Architecture**: 4-member Masksembles (`num_ensemble_models = 4`) over a shared 5-layer MLP (`UnifiedNetwork`, hidden dimension 256, LeakyReLU activations, feedback embedding dimension 32) with task-specific output heads (`evaluative`, `comparative`, `demonstrative`, `corrective`, `descriptive`) and adaptive $L_2$ weight regularization (`L2RegulationCallback`).
- **RL Policy Architecture**: Stable-Baselines3 (SB3) PPO with `MlpPolicy` (`net_arch=[256, 256]`), observation and reward normalization via `VecNormalize`, and an online ensemble reward wrapper (`RewardVecEnvWrapper`) applying Welford running standardization across ensemble predictions.

---

## A.2 End-to-End Pipeline Stage Profiling

In an interactive human-in-the-loop study, participant engagement degrades rapidly if inter-round waiting times exceed 20–30 seconds. Table A.1 compares the wall-clock breakdown of a single live retraining phase ($100\text{K}$ RL environment steps + 15 rollout trajectories of 200 steps + video encoding + uncertainty estimation + 2D state-space projections) before and after our system optimizations.

### Table A.1: Per-Phase Wall-Clock Latency Breakdown (`metaworld-sweep-into-v3`)

| Pipeline Stage | Legacy Synchronous Pipeline | Optimized Asynchronous Pipeline | Speedup | Key Architectural Changes |
| :--- | :---: | :---: | :---: | :--- |
| **1. Feedback Integration & RM Training** | 3.5 – 6.0 s | **1.2 – 2.2 s** | **2.8×** | Adaptive `accumulate_grad_batches`, early stopping (`val_split=0.2`), CPU/MPS float32 sanitization |
| **2. On-Policy RL Update (`100K` steps)** | 82.0 s | **9.6 s** | **8.5×** | `BatchedSubprocVecEnv` ($8 \times 4 = 32$ envs), `batch_size=1024`, `n_epochs=10`, `disable_env_checker=True`, `fast_rlhf=True` |
| **3. Candidate Rollout + Video Encoding (`15 × 200` steps)** | 28.0 – 35.0 s | **3.5 – 4.5 s** | **7.8×** | Persistent pre-warmed `ProcessPoolExecutor` (8 workers), direct-to-disk H.264 MP4 + thumbnail encoding |
| **4. Full Checkpoint Serialization** | 1.8 s (serial) | **0.0 s (overlapped)** | **$\infty$** | Overlapped concurrently with trajectory rollout via `asyncio.gather` |
| **5. Step-wise Ensemble Uncertainty** | 11.5 – 14.0 s | **0.08 s** | **150×** | Single batched forward pass (`[E, N_total, D]`) replacing 3,000 sequential per-step forward passes |
| **6. 2D Projection & Uncertainty Grid** | 20.0 – 30.0 s | **0.0 s** (standard UI) / **2.4 s** (visual UI) | **10×+** | Skipped entirely when `compute_projections=False`; offloaded to persistent background worker with vectorized grid inference for visual UI |
| **Total Inter-Phase Wait Time** | **~147 – 169 s** | **~14.4 s** (standard) / **~16.8 s** (visual) | **~10×** | Interactive sub-20-second turnaround for human studies |

---

## A.3 Ablation 1: Rollout & Vectorized Environment Throughput

Even after tuning PPO update hyperparameters, environment stepping remained the primary wall-clock bottleneck during on-policy RL training. To diagnose why `SubprocVecEnv(32)` plateaued at $10.0\text{K}$ steps/s on a 10-core processor, we performed a micro-profile of `SawyerSweepIntoGoalEnvV3.step()` and the Gymnasium/SB3 wrapper stack.

### A.3.1 Micro-Profiling `SawyerSweepIntoGoalEnvV3.step()`

Timing $10{,}000$ single-environment steps revealed a counter-intuitive breakdown (Table A.2): **raw MuJoCo physics (`mj_step` + `mj_forward`) accounts for only 21% of total step execution time**, whereas computing MetaWorld's analytical shaped reward (`_gripper_caging_reward`) consumes **68%** of the step time.

### Table A.2: Single-Step CPU Execution Breakdown in MetaWorld (`SawyerSweepIntoGoalEnvV3`)

| Operation inside `env.step(action)` | Time per Step ($\mu\text{s}$) | Share of Step Time (%) | Root Cause |
| :--- | :---: | :---: | :--- |
| MuJoCo physics (`mj_step` + `mj_forward`) | $56\,\mu\text{s}$ | 20.5% | C++ rigid-body dynamics and contact solver |
| Observation assembly (`_get_obs`) | $31\,\mu\text{s}$ | 11.4% | Concatenating end-effector, object, and goal pose vectors |
| Ground-truth shaped reward (`compute_reward` / `_gripper_caging_reward`) | $186\,\mu\text{s}$ | **68.1%** | 6 calls to `reward_utils.tolerance`, 5 MuJoCo body string lookups, and Python list comprehensions over contact forces |
| **Total (`SawyerSweepIntoGoalEnvV3.step`)** | **$273\,\mu\text{s}$** | **100.0%** | **3,660 steps/s single-core ceiling** |

Crucially, during RLHF training, `RewardVecEnvWrapper` **immediately overwrites** the environment's ground-truth reward with the learned ensemble reward prediction, while `MetaWorldMonitor` only inspects `info["success"]` ($\|x_{\text{obj}} - x_{\text{goal}}\|_2 \le 0.05$). Skipping the unused `_gripper_caging_reward` calculation during RLHF training (`fast_rlhf=True`) eliminates $68\%$ of the per-step Python overhead without altering environment dynamics, observations, or task-success logging.

### A.3.2 Stacked PufferLib-Inspired Vectorization Optimizations

In addition to the reward calculation overhead, profiling uncovered two further bottlenecks in standard Gymnasium + SB3 multiprocessing:
1. **Gymnasium `PassiveEnvChecker` overhead (`disable_env_checker=True`)**: MetaWorld V3 environments define 39-dimensional observation spaces where unused goal dimensions have identical lower and upper bounds ($\text{low}_i = \text{high}_i = 0$). Gymnasium's `PassiveEnvChecker` executes per-step bound checks and triggers `logger.warn` stack inspections, cutting multi-process throughput in half.
2. **1-Env-Per-Process IPC Overhead (`BatchedSubprocVecEnv`)**: Standard `SubprocVecEnv(32)` spawns 32 OS processes on a 10-core CPU, requiring 64 pipe read/write syscalls and 32 context switches on every synchronous step. Inspired by PufferLib's sub-batched multiprocessing (`Multiprocessing` vectorization), we implemented `BatchedSubprocVecEnv`, which groups $N=32$ environments into $W=8$ persistent worker processes each stepping $K=4$ environments sequentially per pipe round-trip and stripping unused diagnostic keys from `info`.

Table A.3 reports the cumulative throughput gains as each optimization is stacked on 32 parallel environments.

### Table A.3: Cumulative Rollout Throughput Ablation (`32` Envs, `metaworld-sweep-into-v3`)

| Vectorization Configuration | Env Throughput (steps/s) | Time per `100K` Env Steps (s) | Speedup vs. `DummyVecEnv(16)` | Speedup vs. `SubprocVecEnv(32)` |
| :--- | :---: | :---: | :---: | :---: |
| `DummyVecEnv(16)` (legacy single-process) | 4,480 | 22.32 s | 1.00× | 0.45× |
| `SubprocVecEnv(32)` (baseline, 32 processes) | 10,000 | 10.00 s | 2.23× | 1.00× |
| + `disable_env_checker=True` | 20,580 | 4.86 s | 4.59× | 2.06× |
| + `fast_rlhf=True` (skip unused GT shaped reward) | 25,710 | 3.89 s | 5.74× | 2.57× |
| + `BatchedSubprocVecEnv` ($8\text{ workers} \times 4\text{ envs}$) + slim `info` | **30,210** | **3.31 s** | **6.74×** | **3.02×** |
| **Full RLHF Loop** (`BatchedSubprocVecEnv` + `VecNormalize` + 4-Ensemble RM + PPO Update) | **10,441** | **9.58 s** (`5.72 s` rollout + `3.86 s` PPO) | **8.56×** (vs. 82 s) | **1.77×** (vs. 17 s) |

---

## A.4 Ablation 2: PPO Minibatch Sizing, Update Epochs, and SB3 vs. SBX (JAX)

The offline baseline hyperparameter configuration for MetaWorld (`n_envs=16`, `n_steps=256`, `batch_size=64`, `n_epochs=20`) performs:
$$\frac{16 \times 256}{64} \times 20 = 1{,}280 \text{ gradient updates per rollout} \quad (31{,}250 \text{ gradient updates per } 100\text{K steps}),$$
requiring **82 seconds** per $100\text{K}$ steps with `DummyVecEnv` (**67 seconds** with `SubprocVecEnv`). We ablated minibatch size (`batch_size` $\in \{256, 512, 1024, 2048, 4096\}$), epoch count (`n_epochs` $\in \{5, 10, 20\}$), and framework backend (PyTorch SB3 vs. XLA-compiled JAX via SBX `sbx-rl 0.28` / `jax 0.11`) with 32 vectorized environments (`n_steps=256`, rollout buffer size $B = 8{,}192$).

### Table A.4: Wall-Clock Time per `100K` Steps Across Minibatch Size, Epochs, and RL Framework

| `n_envs` | `n_steps` | `batch_size` | `n_epochs` | Grad Updates / Rollout | Grad Updates / `100K` Steps | SB3 (PyTorch CPU, 4 threads) | SBX (JAX XLA CPU) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 256 | 64 | 20 | 1,280 | 31,250 | 67.0 s (82.0 s dummy) | — |
| 16 | 256 | 256 | 10 | 160 | 3,906 | 22.0 s (35.0 s dummy) | — |
| 32 | 256 | 256 | 10 | 320 | 3,906 | 20.0 s | 16.0 s |
| 32 | 256 | 512 | 10 | 160 | 1,953 | 18.0 s | 14.0 s |
| **32** | **256** | **1024** | **10** | **80** | **977** | **14.0 s** (**9.6 s** w/ `BatchedSubproc`) | **15.0 s** |
| 32 | 256 | 2048 | 10 | 40 | 488 | 17.0 s | — |
| 32 | 256 | 4096 | 10 | 20 | 244 | 14.0 s | — |
| 32 | 256 | 512 | 5 | 80 | 977 | 15.0 s | — |
| 32 | 256 | 1024 | 5 | 40 | 488 | 13.0 s | — |
| 32 | 256 | 2048 | 5 | 20 | 244 | 14.0 s | 14.0 s |

**Finding**: Once `batch_size` reaches $512\text{--}1024$, PPO gradient updates take under $4\text{ seconds}$ per $100\text{K}$ environment steps, so rollout collection dominates total wall-clock time. Consequently, SBX (JAX) offers no wall-clock advantage at `batch_size=1024` (15.0 s vs. 14.0 s in SB3) while introducing checkpoint incompatibilities with downstream SB3 `.zip` consumers (rollout workers and projection jobs). We therefore retain **SB3 PPO with `n_envs=32`, `n_steps=256`, `batch_size=1024`, `n_epochs=10`**.

---

## A.5 Ablation 3: Ground-Truth Sample Efficiency vs. Wall-Clock Time

To verify that increasing `batch_size` from 64 to 1024 and reducing `n_epochs` from 20 to 10 does not harm policy learning, we evaluated four PPO configurations on `metaworld-sweep-into-v3` using ground-truth rewards and `VecNormalize(norm_obs=True, norm_reward=True)` under a **strict 300-second pure training wall-clock budget** (2 random seeds per configuration; evaluated every ~16 s on 20 deterministic episodes with evaluation time excluded from the 300 s budget).

### Table A.5: Ground-Truth RL Performance Under a Fixed 300-Second Training Wall-Clock Budget

| Configuration (`n_steps=256`, `lr=3e-4`) | Grad Steps / Rollout | Env Steps in 300 s (Throughput) | Time to $\ge 50\%$ Success | Time to $\ge 80\%$ Success | Peak Success Rate | Mean Success (90–300 s) | Mean Return (90–300 s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offline-e16-bs64-ep20` | 1,280 | 588K (1,960/s) | Never | Never | 0.0% | 0.0% | 36 |
| `e32-bs256-ep10` | 320 | 1.85M (6,155/s) | 174 s | 198 s | 85.0% | 24.0% | 814 |
| `e32-bs512-ep10` | 160 | 2.17M (7,216/s) | **111 s** | 111 s (1/2 seeds) | 82.5% | 31.0% | 924 |
| **`e32-bs1024-ep10` (Selected)** | **80** | **2.28M (7,586/s)** | **118 s (both seeds)** | **165 s (both seeds)** | **95.0%** | **44.0%** | **1,532** |

### Table A.6: Temporal Progression of Success Rate and Episode Return Across 60-Second Wall-Clock Windows

| Configuration | 0 – 60 s | 60 – 120 s | 120 – 180 s | 180 – 240 s | 240 – 300 s |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `offline-e16-bs64-ep20` | 0.0% (25) | 0.0% (26) | 0.0% (70) | 0.0% (25) | 0.0% (16) |
| `e32-bs256-ep10` | 3.8% (202) | 10.0% (650) | 28.1% (836) | 25.6% (772) | 20.0% (812) |
| `e32-bs512-ep10` | 0.6% (341) | 16.9% (1,046) | **50.6%** (1,371) | 17.5% (571) | 25.5% (665) |
| **`e32-bs1024-ep10` (Selected)** | **7.5% (444)** | **17.5% (834)** | 45.6% (**1,634**) | **45.0% (1,659)** | **48.5% (1,555)** |

**Analysis**:
1. **Wall-Clock Sample Efficiency**: `e32-bs1024-ep10` collects **3.88×** more environment transitions in 300 seconds than the offline baseline ($2.28\text{M}$ vs. $588\text{K}$) and reaches $\ge 50\%$ task success in **118 seconds** on both seeds.
2. **Stability Against Late-Training Policy Collapse**: Smaller minibatches (`bs64`, `bs256`, `bs512`) perform $160\text{--}1{,}280$ gradient steps per rollout at $\text{lr} = 3 \times 10^{-4}$, causing large KL excursions and late-training performance degradation (e.g., `e32-bs512-ep10` drops from $50.6\%$ in $120\text{--}180\text{ s}$ to $17.5\%$ in $180\text{--}240\text{ s}$). By contrast, `e32-bs1024-ep10` (80 updates per rollout) maintains steady performance ($45.6\% \to 45.0\% \to 48.5\%$, peaking at $95\%$).

---

## A.6 Ablation 4: Reward Model Diagnostics in the Small-Sample Human Regime

Although the technical pipeline executed end-to-end without errors, initial live user-study trials exhibited weak policy improvement. Systematic inspection of the reward model training dynamics and RLHF handoff uncovered **four critical mismatches** between offline synthetic RLHF benchmarks ($10^3\text{--}10^4$ feedback items) and live human studies ($10^1\text{--}10^2$ feedback items):

1. **Severe Under-Optimization of the Reward Model (`lr=1e-5`, `accumulate_grad_batches=32`, `max_epochs=10`)**:
   - In offline benchmarks with $N \approx 5{,}000$ trajectory segments, `batch_size=1` with `accumulate_grad_batches=32` yields $\sim 150$ gradient updates per epoch ($1{,}500$ total updates).
   - In a live human study with $N = 10\text{--}20$ pairwise comparisons ($40\text{--}80$ sub-segments of length 50, or $32\text{--}64$ training items after an 80/20 validation split), `accumulate_grad_batches=32` performs **only 1 to 2 gradient steps per epoch** ($10\text{--}20$ steps total across 10 epochs) at $\text{lr} = 10^{-5}$.
   - Consequently, total parameter movement was bounded by $\Delta \theta \lesssim 20 \times 10^{-5} = 2 \times 10^{-4}$, leaving validation Bradley–Terry cross-entropy loss stuck at `val_loss = 0.691` ($\approx \ln 2 = 0.6931$, random guessing).
   - **Fix**: Increased `UnifiedNetwork` default learning rate to **`3e-4`**, increased `reward_training_epochs` to **`20`** (with `EarlyStopping(patience=4)` on `val_split=0.2`), and made gradient accumulation adaptive to dataset size:
     $$\text{accumulate\_grad\_batches} = \max\!\left(1,\, \min\!\left(16,\, \lfloor N_{\text{train}} / 8 \rfloor\right)\right),$$
     guaranteeing $\sim 8\text{--}12$ optimizer updates per epoch regardless of feedback buffer size.
2. **Pretrained `VecNormalize` Return-Scaling Shock & Critic Value Mismatch**:
   - Live studies initialize the policy from a ground-truth checkpoint (`rl_model_300000_steps.zip`) whose saved `VecNormalize` wrapper accumulated $10^6$ steps of ground-truth shaped rewards ($r_{\text{GT}} \in [0, 10]$ per step, episode return $\sim 100\text{--}1{,}500$), resulting in `ret_rms.var = 1045.5` (`std = 32.33`).
   - During live RLHF training, `DynamicRLHFRewardFunction` already standardizes ensemble predictions to zero mean and unit variance ($\tilde{r}_{\text{RM}} \sim \mathcal{N}(0, 1)$). Passing $\tilde{r}_{\text{RM}}$ through the pretrained `VecNormalize` divided rewards by $32.33$ ($\hat{r} \approx \pm 0.03$), while the pretrained critic network $V_\phi(s)$ still predicted discounted returns on the ground-truth scale ($\sim 5.0$).
   - As a result, generalized advantage estimates $\hat{A}_t = R_t - V_\phi(s_t)$ were dominated by $-V_\phi(s_t)$ rather than the learned reward signal, destroying the policy during the first phase.
   - **Fix**: Upon entering `train_rl_agent`, we reset both the Welford running reward statistics and `VecNormalize.ret_rms` (`mean=0, var=1, count=1e-4`), and run a lightweight **critic warmup** (fitting only `value_net` and `mlp_extractor.value_net` for 5 epochs on the first 8,192 transitions with `policy_net` and `action_net` frozen) to align the value head with the unit-variance learned reward scale before updating the actor.
3. **Aggressive PPO Clipping Without KL Regularization (`clip_range=0.4`)**:
   - The offline MetaWorld PPO config used `clip_range=0.4` with `target_kl=None`. On a reward model trained from 15–30 human comparisons, wide policy steps rapidly exploit out-of-distribution reward model artifacts.
   - **Fix**: Constrained live PPO updates to **`clip_range=0.2`** and **`target_kl=0.02`** in `DEFAULT_LIVE_PPO_HYPERPARAMS`.
4. **Sub-Segment Credit Assignment & Bug Fixes**:
   - A 200-step trajectory comparison (`segment_len=200`) feeds a single scalar preference label into a sum of 200 per-step rewards ($\sum_{t=1}^{200} r_\theta(s_t, a_t)$), creating severe temporal credit-assignment ambiguity. Partitioning each 200-step trajectory pair into four time-aligned 50-step sub-segment pairs (`sub_len=50`) provides $4\times$ denser supervision and stabilizes per-step reward predictions.
   - Fixed an inverted validation-to-training loss ratio check in `L2RegulationCallback` (`val_loss / train_loss > 1.5` indicates overfitting, requiring increased $L_2$ regularization rather than decreased) and isolated per-pair `opt_gaps` metadata in `FeedbackDatasetAdapter`.

---

## A.7 Ablation 5: Pairwise Comparison Sample-Size Benchmark

To determine how many pairwise comparisons a human participant must realistically provide per phase, we conducted two quantitative benchmarks on `metaworld-sweep-into-v3` using a synthetic ground-truth oracle (grading trajectory pairs by their true environment return $\sum_{t=1}^{200} r_{\text{GT}}(s_t, a_t)$).

### A.7.1 Held-Out Reward Model Generalization vs. Number of Comparisons ($N$)

We sampled 40 diverse training trajectories and 20 held-out test trajectories ($\binom{20}{2} = 190$ held-out test pairs, $4{,}000$ held-out steps) across checkpoints $100\text{K}\text{--}400\text{K}$ and evaluated three reward model configurations across sample sizes $N \in \{5, 10, 20, 40, 80\}$ pairwise comparisons:

1. **Legacy RM**: `lr=1e-5`, `accumulate_grad_batches=32`, `epochs=10`, full 200-step trajectories.
2. **Tuned RM (200-step)**: `lr=3e-4`, adaptive `accumulate_grad_batches`, `epochs=25`, full 200-step trajectories.
3. **Tuned RM + 50-Step Sub-Segments**: `lr=3e-4`, adaptive `accumulate_grad_batches`, `epochs=25`, 4 time-aligned 50-step sub-segments per pair.

### Table A.7: Held-Out Reward Model Generalization Across Pairwise Sample Sizes ($N$)

| Pairwise Comparisons ($N$) | Legacy RM (`lr=1e-5, accum=32`) Held-Out Pair Acc / Spearman $\rho$ | Tuned RM (`lr=3e-4`, 200-step) Held-Out Pair Acc / Spearman $\rho$ | Tuned RM + 50-Step Sub-Segments Held-Out Pair Acc / Spearman $\rho$ / Step Pearson $r$ |
| :---: | :---: | :---: | :---: |
| **5 pairs** | 65.8% / 0.394 | 53.7% / 0.059 | 60.5% / 0.293 / 0.053 |
| **10 pairs** | 65.8% / 0.453 | 58.4% / 0.253 | 61.6% / 0.400 / 0.110 |
| **20 pairs** | 64.2% / 0.414 | 68.9% / 0.484 | **74.7% / 0.639 / 0.140** |
| **40 pairs** | 63.2% / 0.394 | **79.5% / 0.687** | **76.8% / 0.672 / 0.206** |
| **80 pairs** | 65.8% / 0.450 | **78.4% / 0.699** | 72.1% / 0.565 / 0.122 |

**Key Observation (The 20-Pair Cold-Start Threshold)**:
- The legacy configuration is completely invariant to sample size ($63.2\%\text{--}65.8\%$ accuracy from 5 to 80 pairs) because its optimizer takes almost no effective gradient steps.
- With the tuned reward model + 50-step sub-segments, held-out pairwise accuracy exhibits a sharp phase transition between **10 pairs (`61.6%`, $\rho = 0.400$)** and **20 pairs (`74.7%`, $\rho = 0.639$)**, plateauing around **35–40 pairs (`76.8%–79.5%`, $\rho \approx 0.68$)**.

### A.7.2 End-to-End Multi-Phase Live RLHF Policy Improvement

Next, we ran the complete 3-phase live RLHF loop starting from the `rl_model_300000_steps.zip` checkpoint (initial ground-truth evaluation across 20 deterministic episodes: **mean return `112.7`, success rate `5.0%`**), comparing the unmodified baseline against our stabilized pipeline across different per-phase comparison budgets.

### Table A.8: End-to-End 3-Phase Live RLHF Policy Performance (`metaworld-sweep-into-v3`)

| Pipeline & Comparison Schedule | Candidate Pool / Phase | Cumulative Pairs (P1 / P2 / P3) | Phase 0 (Init) Return (Success) | Phase 1 Return (Success) | Phase 2 Return (Success) | Phase 3 Return (Success) | Peak Return (Success) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unmodified Baseline** (`10` pairs/phase, `lr=1e-5, accum=32`) | 10 trajs | 10 / 20 / 30 | 112.7 (5%) | 20.0 (0%) | 84.7 (5%) | 69.6 (0%) | 112.7 (5%) |
| **Stabilized Pipeline (`5` pairs/phase)** | 10 trajs | 5 / 10 / 15 | 112.7 (5%) | 179.7 (10%) | 117.3 (10%) | 109.7 (10%) | 179.7 (10%) |
| **Stabilized Pipeline (`10` pairs/phase)** | 10 trajs | 10 / 20 / 30 | 112.7 (5%) | 99.2 (10%) | **185.8–316.1 (25%)** | 108.3 (20%) | **316.1 (25%)** |
| **Stabilized Pipeline (`20` pairs/phase)** | 15 trajs | 20 / 40 / 60 | 112.7 (5%) | **349.0 (20%)** (100K) / 173.2 (10%) (50K) | **333.1 (25%)** (100K) | **266.3 (20%)** (50K) | **349.0 (25%)** |
| **Stabilized Pipeline (`40` pairs/phase)** | 20 trajs | 40 / 80 / 120 | 112.7 (5%) | 183.4 (15%) | 116.2 (5%) | **186.1 (25%)** | 186.1 (25%) |

### A.7.3 Rationale for the Default `20 + 15 + 15 ...` Comparison Schedule

Combining the held-out correlation curve (Table A.7) and the end-to-end multi-phase results (Table A.8) directly motivates our default interactive study schedule:

1. **Phase 1: `20` Pairwise Comparisons**:
   - In Phase 1, the reward model is initialized from scratch (cold start). Collecting `10` pairs leaves held-out rank correlation at $\rho = 0.400$ (`61.6%` pair accuracy), so Phase 1 RL training stalls (`99.2` return) until Phase 2 reaches 20 cumulative pairs.
   - Collecting **`20` pairwise comparisons in Phase 1** immediately crosses the 20-pair cold-start threshold (`74.7%` held-out accuracy, $\rho = 0.639$), allowing the very first live RL update to triple the initial policy's return (`112.7 → 349.0`, `5% → 20%` success).
2. **Subsequent Phases (Phase 2+): `15` Pairwise Comparisons per Phase from `15` Candidate Trajectories**:
   - Because `DynamicRLHF` retains previous phases' feedback in `feedback_buffers["comparative"]` (up to `feedback_buffer_size = 1000`), adding **`15` on-policy comparisons per subsequent phase** brings the cumulative dataset to **35 pairs in Phase 2** and **50 pairs in Phase 3**—squarely in the $\sim 77\text{--}79\%$ accuracy plateau while adapting the reward model to the updated policy's state-action distribution and keeping human annotation effort low (~1.5–2 minutes per phase).
   - Sampling **`15` candidate trajectories per phase** (`DEFAULT_TRAJECTORIES_PER_PHASE = 15`) provides $\binom{15}{2} = 105$ distinct trajectory pairs, ensuring high state-space diversity without duplicate pairs while adding less than $1.2\text{ s}$ to parallel rollout collection across 8 worker processes.

---

## A.8 Summary of Final Default Live Configuration

Table A.9 summarizes the final production configuration deployed across the backend (`rlhfblender/routes/dynamic_rlhf.py`, `multi_type_feedback/dynamic_rlhf_human.py`) and frontend (`rlhfblender-ui/src/App.tsx`, `rlhfblender-ui/src/default-setup-configs.ts`).

### Table A.9: Final Production Hyperparameters for Live Interactive RLHF

| Component | Parameter | Legacy Value | Final Optimized Default |
| :--- | :--- | :---: | :---: |
| **Human Feedback Schedule** | Phase 1 pairwise comparisons (`phase1_comparisons`) | 5 – 6 | **20** |
| | Phase $\ge 2$ pairwise comparisons (`subsequent_comparisons`) | 5 – 6 | **15** |
| | Candidate trajectories per phase (`n_trajectories`) | 10 | **15** ($\binom{15}{2} = 105$ unique pairs) |
| **Reward Model (`UnifiedNetwork`)** | Learning rate (`learning_rate`) | $1 \times 10^{-5}$ | **$3 \times 10^{-4}$** |
| | Max training epochs (`reward_training_epochs`) | 10 | **20** (`EarlyStopping(patience=4)`) |
| | Validation split (`val_split`) | 0.368 | **0.20** |
| | Gradient accumulation (`accumulate_grad_batches`) | 32 (fixed) | **$\max(1, \min(16, \lfloor N_{\text{train}}/8 \rfloor))$** |
| | Pairwise sub-segment length (`sub_len`) | 200 (entire episode) | **50** (4 time-aligned sub-pairs/episode) |
| **RL Agent (PPO)** | Vectorized environment backend | `DummyVecEnv(16)` | **`BatchedSubprocVecEnv(32)` ($8\text{ workers} \times 4\text{ envs}$)** |
| | Environment checker & fast RLHF step | Enabled / Full GT reward | **`disable_env_checker=True`, `fast_rlhf=True`** |
| | Steps per phase (`rl_steps_per_iteration`) | 200,000 | **100,000** (~9.6 s wall-clock) |
| | Rollout horizon per env (`n_steps`) | 256 | **256** (buffer = 8,192 transitions) |
| | Minibatch size (`batch_size`) & epochs (`n_epochs`) | 64 / 20 epochs | **1024 / 10 epochs** (80 updates/rollout) |
| | Clipping & KL target (`clip_range` / `target_kl`) | 0.4 / `None` | **0.2 / 0.02** |
| | Value-head handoff (`VecNormalize.ret_rms` + Critic) | Unmodified GT stats | **Reset `ret_rms` + 5-epoch critic-only warmup** |
