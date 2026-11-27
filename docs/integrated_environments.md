# Newly Integrated RLHF-Blender Environments

This guide documents the three newly integrated environments wired into the offline data generation, 2D state-sequence + VSUP uncertainty projection, and live `DynamicRLHF` workflows:

| Environment ID | Domain | Observation Space | Action Space | Registered Experiment |
| --- | --- | --- | --- | --- |
| `llm-chunk-traj-v0` | Chunked LLM Response & Reasoning MDP | `Box(40,)` (`16D` chunk emb + `16D` prefix emb + `8D` discourse metrics) | `Discrete(4)` (`verify_analytical`, `concise_direct`, `elaborate_hedge`, `confident_shortcut`) | `LLM-Chunk-Trajectory-PPO` |
| `highway-intersection-v1` | Tactical Multi-Agent Traffic Negotiation | `Box(40,)` (5 vehicles $\times$ 8 flattened relative kinematics/lane offsets) | `Box(2,)` (`acceleration`, `steering`) | `Tactical-Intersection-PPO` |
| `LunarLanderContinuous-v3` | Box2D Thruster Control Trade-offs | `Box(8,)` (`x, y, vx, vy, angle, angular_vel, left_leg, right_leg`) | `Box(2,)` (`main_engine`, `lateral_thruster`) | `LunarLander-Continuous-PPO` |

*(An additional discrete tactical ramp-merge variant, `highway-merge-v0`, is also registered and ready to use.)*

---

## 1. Chunked LLM Response / Reasoning Trajectory (`llm-chunk-traj-v0`)

Implemented in [`rlhfblender/data_collection/llm_text_trajectory_env.py`](../rlhfblender/data_collection/llm_text_trajectory_env.py).

* **Sequential chunk MDP**: Each episode samples a multi-step reasoning, security review, clinical triage, scientific verification, systems architecture, or incident response prompt and steps through 5 discourse stages.
* **Pluggable `ChunkTextEmbedder`**:
  * `embedder_backend="semantic_hash"` (default): deterministic word/bigram/character n-gram + epistemic anchor projection (`~50 µs`/step, zero network dependency, reproducible across worker processes).
  * `embedder_backend="sentence_transformers"` or `"huggingface"`: encodes chunks with a local pretrained transformer (e.g., `all-MiniLM-L6-v2`) and projects to `chunk_embed_dim`.
  * Custom JSON prompt/chunk banks can be passed via `--env-config '{"env_kwargs":{"trajectory_bank_path":"path/to/bank.json"}}'`.
* **Visual playback & cluster inspection**: `render()` draws a `640×480` typographic trajectory card with live discourse bars (`Rigor`, `Concise`, `Hedge`, `Shortcut`) and highlights the newly emitted text chunk at each step (`1 frame = 1 step` at `1 FPS` so videos play at readable speed while preserving exact frame-to-step indexing for cluster thumbnails).

---

## 2. Tactical Multi-Agent Traffic Negotiation (`highway-intersection-v1`)

Implemented in [`rlhfblender/data_collection/highway_traffic_env.py`](../rlhfblender/data_collection/highway_traffic_env.py).

* Wraps `highway-env`'s `ContinuousIntersectionEnv` (and `MergeEnv` via `highway-merge-v0`) with:
  * **Flattened 1D `Box` kinematics** so `MLPInverseModel`, `SingleNetwork`, `UnifiedNetwork`, and `ProjectionHandler` operate on consistent 1D vectors without 3D/4D CNN shape collisions.
  * **Picklable `get_state()` / `set_state()`** that snapshot road/vehicle state without touching Pygame `Surface` viewers.
  * **Headless offscreen rendering** with a compact telemetry HUD showing ego speed, minimum gap distance, and negotiation status (`NEGOTIATING` / `CLOSE GAP` / `ARRIVED` / `COLLISION`).

---

## 3. Box2D Continuous Control (`LunarLanderContinuous-v3`)

* Uses Gymnasium's `LunarLanderContinuous-v3` with updated `LunarLanderSaveLoadWrapper` in [`custom_save_reset_envs.py`](../multi-type-feedback/multi_type_feedback/custom_save_reset_envs.py) and tuned `PPO` / `SAC` hyperparameters in `ppo.yml` and `sac.yml`.
* Enables rich subjective human preference trade-offs between fuel-conserving direct descent, cautious hovering, upright attitude control, and soft pad centering.

---

## Multi-Start Benchmark Scheme (`Experiment > N Checkpoints > K Starts > L Rollouts`)

All benchmark datasets follow a nested starting-position hierarchy:

```text
data/<category>/<env_id>/<env_id>_<exp_id>_<checkpoint>/start_<start_id>/
data/initial_states/<env_id>_<exp_id>/start_<start_id>.pkl
data/initial_states/<env_id>_<exp_id>/start_states_metadata.json
```

* Each starting position `start_<k>` fixes an identical initial environment state, scenario, or prompt across all `L = 8` rollouts and across all `N` checkpoints of the experiment, so all rollouts for `start_<k>` fan out from the **exact same 2D coordinate** $(x_0^{(k)}, y_0^{(k)})$.
* Joint 2D projections (`PCA` and `UMAP`) and shared inverse-state grids are fitted **experiment-wide** across all `N checkpoints × K starts × L rollouts` so all starting positions and checkpoints share one consistent 2D coordinate system and viewport bounds, while per-start VSUP surfaces and cross-checkpoint uncertainty change maps (`*_s<k>_<method>_uncertainty_diff.json`) are precomputed for every starting position `k = 0 .. K-1`.
* Existing single-start datasets can be migrated idempotently into `start_0/` via `.venv/bin/python scripts/migrate_benchmark_start_dirs.py`.

## End-to-End Regeneration Command

To generate `K = 3` starting positions $\times$ `L = 8` rollouts per checkpoint, `PCA` + `UMAP` joint & inverse grid projections, and uncertainty change maps across all four benchmark environments (`dash-driving-v0`, `llm-chunk-traj-v0`, `highway-intersection-v1`, `LunarLanderContinuous-v3`):

```bash
.venv/bin/python scripts/integrate_new_environments.py
# Or a subset of environments:
.venv/bin/python scripts/integrate_new_environments.py --envs llm-chunk-traj-v0 highway-intersection-v1 LunarLanderContinuous-v3
```

---

## Generalizable DB-Backed Observation & Projection Normalization

Implemented in [`rlhfblender/utils/obs_normalization.py`](../rlhfblender/utils/obs_normalization.py) (`StructuredObsNormWrapper` & `StructuredObsNormalizer`).

Any experiment can persist declarative normalization, slot-masking, distance-tapering, and per-feature weighting settings inside **`Experiment.environment_config`** in `rlhfblender.db`:

* **`environment_config.observation_normalization`**: Wraps the Gymnasium environment everywhere (`environment_handler.get_environment`, `TrainingUtils.setup_environment`, `ExperimentManager` `SubprocVecEnv` workers, and `SaveResetEnvWrapper`), so policies, reward models, recorded `.npz` trajectories, and 2D projections share one consistent normalized state space.
* **`environment_config.projection_normalization`**: Optional post-hoc normalizer applied at projection time (`generate_projections.py`, `compute_joint_obs_state_projection.py`, and `/projection/generate_projection`) to re-scale or re-weight already-recorded episodes without retraining policies or re-recording videos.

### Example CLI Configuration (Saved to `rlhfblender.db`)

```bash
.venv/bin/python -m rlhfblender.generate_data \
  --project RLHF-Blender \
  --exp Tactical-Intersection-PPO \
  --env highway-intersection-v1 \
  --env-config '{
    "observation_normalization": {
      "enabled": true,
      "flatten": true,
      "clip_range": [-1.5, 1.5],
      "slot_layout": {
        "num_slots": 5,
        "slot_dim": 8,
        "presence_index": 0,
        "ego_slot": 0,
        "slot_feature_bounds": {"5": [0.0, 80.0], "6": [-4.0, 4.0], "7": [-3.1416, 3.1416]},
        "ego_feature_bounds": {"5": [-1.0, 1.0], "6": [-1.0, 1.0], "7": [-4.0, 4.0]},
        "distance_indices": [1, 2],
        "max_distance": 0.42,
        "distance_decay": true,
        "mask_absent_slots": true,
        "ego_weight": 1.0,
        "neighbor_weight": 0.30
      }
    }
  }' \
  --register-only
```
