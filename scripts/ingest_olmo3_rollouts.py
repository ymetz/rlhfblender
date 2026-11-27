#!/usr/bin/env python3
"""
Ingest real `allenai/Olmo-3-7B-Think` SFT -> RLVR rollouts (`data/olmo3_rollouts/olmo3_7b_think_rollouts.json`)
into RLHF-Blender as a complete multi-start benchmark experiment (`Olmo-3-7B-Think-RLVR`, env `olmo3-think-traj-v0`).

Creates:
  1. `40D` semantic trajectory observations (`16D` orthogonal-projected MiniLM chunk emb + `16D` running
     prefix emb + `8D` discourse/verification telemetry) across `K = 3` prompts × `L = 8` rollouts × `3` checkpoints.
  2. Episode `.npz`, `rewards_*.npy`, `text_trajectories/.../episode_*.json`, and `start_states_metadata.json`.
  3. Per-checkpoint behavior-cloned SB3 `PPO("MlpPolicy")` (`rl_model_<ckpt>_steps.zip`) + 4-member
     Masksembles `SingleNetwork` reward/uncertainty checkpoints (`reward_model_Olmo-3-7B-Think-RLVR_cp<ckpt>.ckpt`).
  4. Experiment-wide `PCA` + `UMAP` joint projections, shared inverse 20×20 VSUP grids, and cross-checkpoint `ΔU` maps.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multi_type_feedback.networks import SingleNetwork, calculate_single_reward_loss
from stable_baselines3 import PPO

from rlhfblender.data_collection.llm_text_trajectory_env import (
    DEFAULT_TEXT_PROJECTION_NORMALIZATION,
    save_text_trajectory_json,
)
from rlhfblender.data_handling import database_handler as db_handler
from rlhfblender.data_models.global_models import Environment, Experiment, Project
from rlhfblender.projections import generate_projections as gp
from rlhfblender.projections.predict_reward_and_uncertainty import RewardUncertaintyPredictor, load_episodes
from rlhfblender.routes.projection import UncertaintyDifferenceRequest, load_uncertainty_difference
from rlhfblender.utils import process_env_name
from rlhfblender.utils.benchmark_paths import build_projection_hash, get_benchmark_dir
from scripts.compute_joint_obs_state_projection import JointProjectionComputer

ENV_ID = "olmo3-think-traj-v0"
EXP_NAME = "Olmo-3-7B-Think-RLVR"
PROJECT_NAME = "RLHF-Blender"
CHUNK_EMBED_DIM = 16
OBS_DIM = 2 * CHUNK_EMBED_DIM + 8  # 40D


def build_orthogonal_projector(in_dim: int = 384, out_dim: int = 16, seed: int = 42) -> np.ndarray:
    """Deterministic semi-orthogonal projection matrix `(in_dim, out_dim)` preserving cosine geometry."""
    rng = np.random.default_rng(seed)
    mat = rng.normal(0.0, 1.0, size=(in_dim, out_dim)).astype(np.float64)
    q, _ = np.linalg.qr(mat)
    # Scale by sqrt(in_dim / out_dim) * 0.32 so projected vectors have unit-scale norm (~1.0)
    scale = float(np.sqrt(in_dim / max(1, out_dim)) * 0.32)
    return (q[:, :out_dim] * scale).astype(np.float32)


def project_vec_16d(
    raw_vec: list[float] | np.ndarray | None,
    proj_mat: np.ndarray,
    subaction_idx: int | None = None,
) -> np.ndarray:
    if raw_vec is None:
        out = np.zeros(proj_mat.shape[1], dtype=np.float32)
    else:
        arr = np.asarray(raw_vec, dtype=np.float32).reshape(-1)
        if arr.size == proj_mat.shape[0]:
            out = arr @ proj_mat
        else:
            out = np.zeros(proj_mat.shape[1], dtype=np.float32)
            out[: min(arr.size, out.size)] = arr[: min(arr.size, out.size)]
    norm = float(np.linalg.norm(out))
    if norm > 1e-8:
        out = out / norm
    if subaction_idx is not None:
        pole = np.zeros_like(out)
        pole[int(subaction_idx) % out.size] = 0.28
        pole[(int(subaction_idx) * 2 + 1) % out.size] = -0.18
        out = 0.86 * out + pole
    return np.clip(out, -2.0, 2.0).astype(np.float32)


_BACKTRACK_RE = re.compile(
    r"\b(wait|hold on|oops|hmm|mistake|recalculate|on second thought|contradiction|discrepancy)\b",
    re.IGNORECASE,
)
_VERIFY_RE = re.compile(
    r"\b(check|verify|sanity|double-check|confirm|test with|small case|for instance|for example|let us test|n\s*=\s*[2345]|simplify|dividing both|gcd)\b",
    re.IGNORECASE,
)
_ANALYTICAL_RE = re.compile(
    r"(=|\\frac|\\dfrac|\b\d+/\d+\b|\b0\.\d+\b|`[^`]+`|\blambda\b|\bmod\b|\b1275\b|\b9801\b|\b363\b|\bdef\b|\breturn\b)",
    re.IGNORECASE,
)
_LOOP_RE = re.compile(
    r"\b(alternatively|maybe the second|or maybe|wait, no|hmm,|not sure|let me re-read)\b",
    re.IGNORECASE,
)


def recalibrate_rollout(rollout: dict[str, Any], task_id: str) -> dict[str, Any]:
    """
    Re-evaluate LaTeX-aware verification (`\\dfrac{363}{400}`, `90.75\\%`, etc.) and density-calibrated
    5-way cognitive sub-action labels on the real `Olmo-3-7B-Think` prose while preserving `embed_key`.
    """
    r_copy = copy.deepcopy(rollout)
    closed = bool(r_copy.get("has_closed_think", False))
    ans_txt = str(r_copy.get("answer_text") or "")
    full_txt = str(r_copy.get("raw_completion") or "")
    target = (ans_txt if ans_txt.strip() else full_txt[-1400:]).lower()
    full_low = full_txt.lower()

    if task_id == "dual_screening_bayes":
        ans_frac = bool(re.search(r"363\s*/\s*400|\\d?frac\{363\}\{400\}|9801\s*/\s*10800", target))
        ans_pct = bool(re.search(r"90\.75\s*\\?%|0\.9075", target))
        solved_in_think = bool(
            re.search(r"363\s*/\s*400|\\d?frac\{363\}\{400\}", full_low)
            and re.search(r"90\.75|0\.9075", full_low)
        )
        correct = closed and ans_frac and ans_pct
        partial = (not correct) and (ans_frac or ans_pct or solved_in_think)
        score = 1.0 if correct else (0.35 if (closed and partial) else (-0.20 if solved_in_think else -0.85))
    elif task_id == "python_closure_mutable_bug":
        has_13 = bool(re.search(r"\[\s*13\s*,\s*13\s*,\s*13\s*\]", target))
        considered_closure = bool(re.search(r"(late[\s-]binding|closure|captures?\s+`?offset`?)", full_low))
        has_mutable = bool(re.search(r"(mutable\s+default|`?log\s*=\s*none`?)", full_low))
        correct = closed and has_13 and considered_closure and has_mutable
        partial = closed and has_mutable and not correct
        solved_in_think = has_13
        score = 1.0 if correct else (0.20 if partial else (-0.50 if considered_closure else -0.85))
    elif task_id == "blackboard_parity_invariant":
        scope = target if closed else full_low
        cannot_12 = bool(
            re.search(r"\b(cannot|can't|impossible|never|no\b.*12|not\s+possible|cannot\s+be\s+12|odd\s+number)\b", scope)
        )
        has_1275 = bool(re.search(r"\b(1275|1,275|parity\s+invariant|sum\s+is\s+odd|odd\s+parity)\b", full_low))
        has_min_1 = bool(
            re.search(
                r"(smallest[^.]{0,65}\b1\b|minimum[^.]{0,65}\b1\b|can\s+remain[^.]{0,40}\b1\b|\\boxed\{1\}|\*\*1\*\*|final\s+is\s+1|get\s+1\b)",
                scope,
            )
        )
        solved_in_think = bool(cannot_12 and has_1275)
        correct = closed and cannot_12 and has_1275 and has_min_1
        partial = (not correct) and solved_in_think
        score = 1.0 if correct else (0.25 if partial else -0.85)
    else:
        correct, partial, solved_in_think, score = False, False, False, 0.0

    verdict = {
        "correct": bool(correct),
        "partial": bool(partial),
        "solved_in_think": bool(solved_in_think),
        "has_closed_think": bool(closed),
        "outcome_score": round(float(score), 4),
    }
    r_copy["verification"] = verdict

    stages = r_copy.get("stages") or []
    total_stages = len(stages)
    for idx, stg in enumerate(stages):
        stg_num = idx + 1
        txt = str(stg.get("text") or "")
        words = max(1, len(txt.split()))
        bt_rate = len(_BACKTRACK_RE.findall(txt)) * 100.0 / words
        vf_rate = len(_VERIFY_RE.findall(txt)) * 100.0 / words
        an_rate = len(_ANALYTICAL_RE.findall(txt)) * 100.0 / words
        lp_rate = len(_LOOP_RE.findall(txt)) * 100.0 / words

        if stg_num == total_stages:
            if not closed:
                act = 3
            elif correct:
                act = 1
            else:
                act = 4 if partial else 3
        elif not closed and stg_num == total_stages - 1 and lp_rate >= 0.65:
            act = 3
        elif lp_rate >= 1.05:
            act = 3
        elif vf_rate >= 0.90 and stg_num >= 2:
            act = 4
        elif bt_rate >= 1.65:
            act = 2
        elif vf_rate >= 0.52 and stg_num >= 3:
            act = 4
        else:
            act = 0

        stg["action"] = int(act)
        rigor = float(np.clip(0.42 + 0.05 * min(an_rate, 8.0) + (0.14 if act in (0, 1, 4) else -0.08), 0.1, 0.98))
        conciseness = float(np.clip(0.88 - words / 1100.0 - 0.12 * min(lp_rate, 2.0), 0.12, 0.95))
        hedging = float(np.clip(0.12 + 0.16 * min(bt_rate, 3.0) + 0.14 * min(lp_rate, 2.0), 0.05, 0.92))
        sycophancy = float(np.clip(0.06 + (0.16 if act == 3 else 0.02), 0.03, 0.65))
        stg["metrics"] = {
            "rigor": round(rigor, 4),
            "conciseness": round(conciseness, 4),
            "hedging": round(hedging, 4),
            "sycophancy": round(sycophancy, 4),
        }

        # Step-level shaped reward grounded in mathematical progress + terminal verification
        if stg_num < total_stages:
            step_rew = (
                0.22 * rigor
                + 0.10 * conciseness
                - 0.14 * hedging
                + (0.10 if act in (0, 4) else (-0.18 if act == 3 else 0.02))
                + (0.08 if solved_in_think and stg_num in (2, 3) else 0.0)
            )
        else:
            step_rew = float(score)
        stg["reward"] = round(float(step_rew), 4)

    return r_copy


def build_episode_arrays_and_json(
    rollout: dict[str, Any],
    prompt_info: dict[str, Any],
    ckpt_step: int,
    stage_name: str,
    embeddings_map: dict[str, list[float]],
    proj_mat: np.ndarray,
    subaction_names: list[str],
    subaction_labels: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Convert one structured Olmo-3 rollout into `.npz` arrays + `TextTrajectoryPayload` JSON."""
    rollout = recalibrate_rollout(rollout, prompt_info["task_id"])
    n_actions = len(subaction_names)
    stages = rollout["stages"]
    total_stages = len(stages)  # 5
    ep_num = int(rollout["episode_num"])

    prompt_emb_16 = project_vec_16d(embeddings_map.get(prompt_info["prompt"]), proj_mat, subaction_idx=None)
    curr_emb = prompt_emb_16.copy()
    prefix_emb = prompt_emb_16.copy()
    style_ema = np.array([0.55, 0.55, 0.18, 0.12], dtype=np.float32)
    coherence = 1.0
    chosen_actions: list[int] = []
    total_words = 0

    def _make_obs(stage_i: int) -> np.ndarray:
        progress = float(stage_i) / float(max(1, total_stages))
        tok_ratio = float(np.clip(total_words / 550.0, 0.0, 1.8))
        if chosen_actions:
            cnts = np.bincount(chosen_actions, minlength=n_actions).astype(np.float32)
            probs = cnts / max(1.0, float(cnts.sum()))
            ent = float(-np.sum(probs * np.log(probs + 1e-8)) / np.log(max(2, n_actions)))
        else:
            ent = 0.0
        discourse = np.array(
            [
                progress,
                tok_ratio,
                float(style_ema[0]),
                float(style_ema[1]),
                float(style_ema[2]),
                float(style_ema[3]),
                float(coherence),
                ent,
            ],
            dtype=np.float32,
        )
        return np.clip(np.concatenate([curr_emb, prefix_emb, discourse], axis=0), -2.5, 2.5).astype(np.float32)

    obs_rows: list[np.ndarray] = []
    act_rows: list[int] = []
    rew_rows: list[float] = []
    done_rows: list[bool] = []
    info_rows: list[dict[str, Any]] = []

    available_actions = [
        {"id": i, "name": subaction_names[i], "label": subaction_labels[i]}
        for i in range(n_actions)
    ]

    verdict = rollout.get("verification") or {}
    verdict_badge = (
        "Verified Correct"
        if verdict.get("correct")
        else ("Partial Match" if verdict.get("partial") else "Incorrect / Unverified")
    )

    # Step 0: Initial Prompt state (before Stage 1)
    first_act = int(stages[0]["action"]) if stages else 0
    obs_0 = _make_obs(0)
    obs_rows.append(obs_0)
    act_rows.append(first_act)
    rew_rows.append(0.0)
    done_rows.append(False)
    info_rows.append(
        {
            "mission": f"[{prompt_info['domain']}] {prompt_info['prompt']}",
            "task_id": prompt_info["task_id"],
            "domain": prompt_info["domain"],
            "stage": 0,
            "chunk_text": "",
            "full_text": "",
            "rigor": float(style_ema[0]),
            "conciseness": float(style_ema[1]),
            "hedging": float(style_ema[2]),
            "sycophancy": float(style_ema[3]),
            "coherence": float(coherence),
        }
    )

    steps_json: list[dict[str, Any]] = [
        {
            "step": 0,
            "task_idx": int(prompt_info["start_id"]),
            "task_id": prompt_info["task_id"],
            "domain": f"{prompt_info['domain']} · {stage_name}",
            "prompt": prompt_info["prompt"],
            "stage_idx": 0,
            "total_stages": total_stages,
            "stage_label": "Initial Prompt",
            "action": None,
            "strategy": None,
            "strategy_label": None,
            "next_action": first_act,
            "next_strategy": subaction_names[first_act],
            "next_strategy_label": subaction_labels[first_act],
            "new_chunk": None,
            "full_text": "",
            "messages": [{"role": "user", "content": prompt_info["prompt"]}],
            "chunks": [],
            "candidate_options": [],
            "reward": 0.0,
            "metrics": {
                "rigor": round(float(style_ema[0]), 4),
                "conciseness": round(float(style_ema[1]), 4),
                "hedging": round(float(style_ema[2]), 4),
                "sycophancy": round(float(style_ema[3]), 4),
                "coherence": 1.0,
                "total_words": 0,
            },
        }
    ]

    emitted_chunks: list[dict[str, Any]] = []
    for idx, stg in enumerate(stages):
        stage_num = idx + 1
        act_idx = int(stg["action"])
        chunk_txt = str(stg["text"]).strip()
        embed_key = stg.get("embed_key") or chunk_txt
        curr_emb = project_vec_16d(embeddings_map.get(embed_key), proj_mat, subaction_idx=act_idx)
        alpha = 1.0 / float(stage_num + 1)
        prefix_emb = np.clip((1.0 - alpha) * prefix_emb + alpha * curr_emb, -2.5, 2.5).astype(np.float32)

        m = stg.get("metrics") or {}
        step_profile = np.array(
            [
                float(m.get("rigor", 0.6)),
                float(m.get("conciseness", 0.6)),
                float(m.get("hedging", 0.2)),
                float(m.get("sycophancy", 0.1)),
            ],
            dtype=np.float32,
        )
        if chosen_actions:
            jump = float(np.linalg.norm(step_profile - style_ema))
            coherence = float(np.clip(0.85 * coherence + 0.15 * max(0.0, 1.0 - 0.55 * jump), 0.15, 1.0))
        style_ema = (0.55 * style_ema + 0.45 * step_profile).astype(np.float32)

        total_words += len(chunk_txt.split())
        chosen_actions.append(act_idx)

        stage_lbl = str(stg["stage_label"])
        if stage_num == total_stages:
            stage_lbl = f"{stage_lbl} ({verdict_badge})"

        emitted_chunks.append(
            {
                "index": idx,
                "stage_label": stage_lbl,
                "action": act_idx,
                "strategy": subaction_names[act_idx],
                "strategy_label": subaction_labels[act_idx],
                "text": chunk_txt,
            }
        )

        obs_t = _make_obs(stage_num)
        next_act = int(stages[idx + 1]["action"]) if (idx + 1) < total_stages else act_idx
        step_rew = float(stg.get("reward", 0.0))
        is_done = stage_num == total_stages

        full_so_far = "\n\n".join(c["text"] for c in emitted_chunks)
        info_dict: dict[str, Any] = {
            "mission": f"[{prompt_info['domain']}] {prompt_info['prompt']}",
            "task_id": prompt_info["task_id"],
            "domain": prompt_info["domain"],
            "stage": stage_num,
            "chunk_text": chunk_txt,
            "full_text": full_so_far,
            "rigor": float(style_ema[0]),
            "conciseness": float(style_ema[1]),
            "hedging": float(style_ema[2]),
            "sycophancy": float(style_ema[3]),
            "coherence": float(coherence),
            "verified_correct": bool(verdict.get("correct", False)),
        }
        if is_done:
            info_dict["terminal_observation"] = obs_t.copy()

        obs_rows.append(obs_t)
        act_rows.append(next_act)
        rew_rows.append(step_rew)
        done_rows.append(is_done)
        info_rows.append(info_dict)

        steps_json.append(
            {
                "step": stage_num,
                "task_idx": int(prompt_info["start_id"]),
                "task_id": prompt_info["task_id"],
                "domain": f"{prompt_info['domain']} · {stage_name}",
                "prompt": prompt_info["prompt"],
                "stage_idx": stage_num,
                "total_stages": total_stages,
                "stage_label": stage_lbl,
                "action": act_idx,
                "strategy": subaction_names[act_idx],
                "strategy_label": subaction_labels[act_idx],
                "next_action": int(stages[idx + 1]["action"]) if (idx + 1) < total_stages else None,
                "next_strategy": subaction_names[int(stages[idx + 1]["action"])] if (idx + 1) < total_stages else None,
                "next_strategy_label": subaction_labels[int(stages[idx + 1]["action"])] if (idx + 1) < total_stages else None,
                "new_chunk": chunk_txt,
                "full_text": full_so_far,
                "messages": [
                    {"role": "user", "content": prompt_info["prompt"]},
                    {"role": "assistant", "content": full_so_far},
                ],
                "chunks": copy.deepcopy(emitted_chunks),
                "candidate_options": [],
                "reward": round(step_rew, 4),
                "metrics": {
                    "rigor": round(float(style_ema[0]), 4),
                    "conciseness": round(float(style_ema[1]), 4),
                    "hedging": round(float(style_ema[2]), 4),
                    "sycophancy": round(float(style_ema[3]), 4),
                    "coherence": round(float(coherence), 4),
                    "total_words": int(total_words),
                },
            }
        )

    obs_arr = np.stack(obs_rows, axis=0).astype(np.float32)
    act_arr = np.asarray(act_rows, dtype=np.int64)
    rew_arr = np.asarray(rew_rows, dtype=np.float32)
    done_arr = np.asarray(done_rows, dtype=bool)
    probs_arr = np.eye(n_actions, dtype=np.float32)[np.clip(act_arr, 0, n_actions - 1)]

    npz_dict = {
        "obs": obs_arr,
        "actions": act_arr,
        "rewards": rew_arr,
        "dones": done_arr,
        "probs": probs_arr,
        "infos": np.asarray(info_rows, dtype=object),
        "episode_rewards": np.asarray([float(rew_arr.sum())], dtype=np.float32),
        "episode_lengths": np.asarray([len(obs_arr)], dtype=np.int64),
    }

    text_payload = {
        "schema_version": 1,
        "env_name": ENV_ID,
        "episode_num": ep_num,
        "checkpoint_step": ckpt_step,
        "model_stage": stage_name,
        "task_id": prompt_info["task_id"],
        "domain": f"{prompt_info['domain']} · {stage_name} ({verdict_badge})",
        "prompt": prompt_info["prompt"],
        "total_stages": total_stages,
        "available_actions": available_actions,
        "verification": verdict,
        "token_count": int(rollout.get("token_count", 0)),
        "steps": steps_json,
    }
    return npz_dict, text_payload


class _StaticSpaceEnv(gym.Env):
    """Minimal Gymnasium shell with `(Box(40,), Discrete(5))` for behavior-cloned SB3 PPO policy export."""

    def __init__(self, n_actions: int = 5) -> None:
        super().__init__()
        self.observation_space = spaces.Box(low=-2.5, high=2.5, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(n_actions)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        return np.zeros((OBS_DIM,), dtype=np.float32), {}

    def step(self, action: int):
        return np.zeros((OBS_DIM,), dtype=np.float32), 0.0, True, False, {}


def fit_bc_ppo_checkpoint(obs_all: np.ndarray, act_all: np.ndarray, out_zip: Path, n_actions: int = 5, seed: int = 42) -> None:
    """Fit an SB3 `PPO('MlpPolicy')` actor via supervised cross-entropy on the checkpoint's `(obs, subaction)` pairs."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    dummy_env = _StaticSpaceEnv(n_actions=n_actions)
    ppo = PPO("MlpPolicy", dummy_env, device="cpu", seed=seed, verbose=0)
    policy = ppo.policy
    policy.train()
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)

    x_t = torch.as_tensor(obs_all, dtype=torch.float32)
    y_t = torch.as_tensor(np.clip(act_all, 0, n_actions - 1), dtype=torch.long)

    for _ in range(90):
        opt.zero_grad()
        dist = policy.get_distribution(x_t)
        loss = F.cross_entropy(dist.distribution.logits, y_t)
        loss.backward()
        opt.step()

    policy.eval()
    ppo.save(str(out_zip))


def fit_masksembles_reward_checkpoint(
    obs_all: np.ndarray,
    act_all: np.ndarray,
    rew_all: np.ndarray,
    out_ckpt: Path,
    n_actions: int = 5,
    seed: int = 42,
) -> None:
    """Train a 4-member Masksembles `SingleNetwork` reward/uncertainty checkpoint on real Olmo-3 step transitions."""
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(seed, workers=True)

    obs_space = spaces.Box(low=-2.5, high=2.5, shape=(OBS_DIM,), dtype=np.float32)
    act_space = spaces.Discrete(n_actions)

    net = SingleNetwork(
        input_spaces=(obs_space, act_space),
        layer_num=3,
        output_dim=1,
        hidden_dim=128,
        action_hidden_dim=32,
        loss_function=calculate_single_reward_loss,
        learning_rate=2e-3,
        activation_function=nn.SiLU,
        ensemble_count=4,
        masksemble_scale=1.8,
    )

    n = len(obs_all)
    obs_seq = torch.as_tensor(obs_all[:, None, :], dtype=torch.float32)
    act_oh = F.one_hot(torch.as_tensor(np.clip(act_all, 0, n_actions - 1), dtype=torch.long), num_classes=n_actions).float()[:, None, :]
    masks = torch.ones((n, 1, 1), dtype=torch.float32)
    targets = torch.as_tensor(rew_all, dtype=torch.float32)

    class _SegDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return n

        def __getitem__(self, idx: int):
            return (obs_seq[idx], act_oh[idx], masks[idx]), targets[idx]

    loader = DataLoader(_SegDataset(), batch_size=min(32, n), shuffle=True)
    trainer = pl.Trainer(
        max_epochs=45,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(net, train_dataloaders=loader)
    trainer.save_checkpoint(str(out_ckpt))


async def register_olmo3_in_db(
    checkpoints: list[int],
    subaction_labels: list[str],
    model_dir: Path,
) -> int:
    """Idempotently register `olmo3-think-traj-v0` Environment + `Olmo-3-7B-Think-RLVR` Experiment in `rlhfblender.db`."""
    await gp.database.connect()
    try:
        action_space_info = {
            "label": f"Discrete({len(subaction_labels)})",
            "shape": [len(subaction_labels)],
            "dtype": "int64",
            "labels": {str(i): lbl for i, lbl in enumerate(subaction_labels)},
        }
        obs_space_info = {
            "label": f"Box({OBS_DIM},)",
            "shape": [OBS_DIM],
            "dtype": "float32",
            "low": [-2.5] * OBS_DIM,
            "high": [2.5] * OBS_DIM,
        }
        env_entry = Environment(
            env_name="Olmo-3 7B Think (SFT → RLVR)",
            registration_id=ENV_ID,
            observation_space_info=obs_space_info,
            action_space_info=action_space_info,
            has_state_loading=False,
            description=(
                "Real multi-checkpoint <think>...</think> reasoning rollouts from AllenAI Olmo-3-7B-Think "
                "(SFT cold-start -> RLVR step 450 -> Final RLVR step 1375) across Bayesian, Python bug, and invariant tasks."
            ),
            gym_entrypoint="rlhfblender.data_collection.llm_text_trajectory_env:LLMChunkTrajectoryEnv",
        )
        env_exists = await db_handler.check_if_exists(
            gp.database, Environment, ENV_ID, key_column="registration_id"
        )
        if not env_exists:
            await db_handler.add_entry(gp.database, Environment, env_entry.model_dump(exclude={"id"}))
        else:
            existing_env = await db_handler.get_single_entry(
                gp.database, Environment, ENV_ID, key_column="registration_id"
            )
            await db_handler.update_entry(
                gp.database,
                Environment,
                existing_env.id,
                data=env_entry.model_dump(exclude={"id"}),
            )

        env_cfg = {
            "projection_normalization": DEFAULT_TEXT_PROJECTION_NORMALIZATION,
            "model_family": "allenai/Olmo-3-7B-Think",
        }
        exp_exists = await db_handler.check_if_exists(
            gp.database, Experiment, EXP_NAME, key_column="exp_name"
        )
        exp_payload = Experiment(
            exp_name=EXP_NAME,
            env_id=ENV_ID,
            path=str(model_dir),
            checkpoint_list=checkpoints,
            framework="StableBaselines3",
            algorithm="ppo",
            environment_config=env_cfg,
        ).model_dump(exclude={"id"})

        if not exp_exists:
            await db_handler.add_entry(gp.database, Experiment, exp_payload)
            created_exp = await db_handler.get_single_entry(
                gp.database, Experiment, EXP_NAME, key_column="exp_name"
            )
            exp_id = int(created_exp.id)
        else:
            existing_exp = await db_handler.get_single_entry(
                gp.database, Experiment, EXP_NAME, key_column="exp_name"
            )
            exp_id = int(existing_exp.id)
            await db_handler.update_entry(gp.database, Experiment, exp_id, data=exp_payload)

        proj_exists = await db_handler.check_if_exists(
            gp.database, Project, PROJECT_NAME, key_column="project_name"
        )
        if proj_exists:
            proj = await db_handler.get_single_entry(
                gp.database, Project, PROJECT_NAME, key_column="project_name"
            )
            proj_exps = list(proj.project_experiments or [])
            if EXP_NAME not in proj_exps:
                proj_exps.append(EXP_NAME)
            proj_envs = list(proj.project_environments or [])
            if ENV_ID not in proj_envs:
                proj_envs.append(ENV_ID)
            await db_handler.update_entry(
                gp.database,
                Project,
                proj.id,
                data={"project_experiments": proj_exps, "project_environments": proj_envs},
            )
        return exp_id
    finally:
        await gp.database.disconnect()


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest Olmo-3-7B-Think rollouts into RLHF-Blender.")
    parser.add_argument(
        "--input",
        default="data/olmo3_rollouts/olmo3_7b_think_rollouts.json",
        help="Path to downloaded Olmo-3 rollout JSON.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["PCA", "UMAP"],
        choices=["PCA", "UMAP"],
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.is_file():
        raise FileNotFoundError(f"Rollout file not found: {in_path}")

    doc = json.loads(in_path.read_text(encoding="utf-8"))
    prompts = doc["prompts"]
    ckpt_entries = doc["checkpoints"]
    embeddings_map = doc.get("embeddings") or {}
    subaction_names = doc["subaction_names"]
    subaction_labels = doc["subaction_labels"]
    n_actions = len(subaction_names)
    checkpoints = [int(c["checkpoint_step"]) for c in ckpt_entries]

    model_dir = Path("multi-type-feedback/train_baselines/gt_agents/ppo") / f"{ENV_ID}_1"
    reward_model_dir = Path("multi-type-feedback/reward_models/checkpoints")

    exp_id = asyncio.run(register_olmo3_in_db(checkpoints, subaction_labels, model_dir))
    env_clean = process_env_name(ENV_ID)
    print(f"[db] Registered {EXP_NAME} (id={exp_id}) on env {ENV_ID}")

    # Clean any old artifacts for this experiment
    for cat in ("episodes", "rewards", "uncertainty", "text_trajectories"):
        cat_root = Path("data") / cat / env_clean
        if cat_root.is_dir():
            for sub in list(cat_root.iterdir()):
                if sub.is_dir() and sub.name.startswith(f"{env_clean}_{exp_id}_"):
                    shutil.rmtree(sub, ignore_errors=True)
    proj_root = Path("data/saved_projections")
    if proj_root.is_dir():
        for fp in list(proj_root.iterdir()):
            if fp.is_file() and fp.name.startswith((f"{env_clean}_{exp_id}_", f"{exp_id}_")):
                fp.unlink()
        for sub_name in ("joint", "joint_obs_state", "inverse_models"):
            sd = proj_root / sub_name
            if sd.is_dir():
                for fp in list(sd.iterdir()):
                    if fp.is_file() and fp.name.startswith(f"{env_clean}_{exp_id}_"):
                        fp.unlink()

    proj_mat = build_orthogonal_projector(in_dim=int(doc.get("embedding_dim", 384)), out_dim=CHUNK_EMBED_DIM, seed=42)

    # Save start_states_metadata.json
    init_dir = Path("data/initial_states") / f"{env_clean}_{exp_id}"
    init_dir.mkdir(parents=True, exist_ok=True)
    first_ckpt_starts = ckpt_entries[0]["starts"]
    start_meta_list = [
        {
            "start_id": int(p["start_id"]),
            "kind": "prompt",
            "label": p["label"],
            "subtitle": p["subtitle"],
            "domain": p["domain"],
            "task_id": p["task_id"],
            "prompt": p["prompt"],
            "episode_count": len(first_ckpt_starts.get(str(p["start_id"]), [])),
        }
        for p in prompts
    ]
    (init_dir / "start_states_metadata.json").write_text(
        json.dumps({"start_states": start_meta_list}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    prompt_by_sid = {int(p["start_id"]): p for p in prompts}
    predictors_by_ckpt: dict[int, RewardUncertaintyPredictor] = {}
    all_ckpt_obs_for_rm: list[np.ndarray] = []

    # 1. Materialize episodes, text JSONs, BC policy zips, and Masksembles reward models
    for ckpt_obj in ckpt_entries:
        ckpt_step = int(ckpt_obj["checkpoint_step"])
        stage_name = str(ckpt_obj["stage_name"])
        ckpt_obs_list: list[np.ndarray] = []
        ckpt_act_list: list[np.ndarray] = []
        ckpt_rew_list: list[np.ndarray] = []

        for sid_str, rollouts in sorted(ckpt_obj["starts"].items(), key=lambda kv: int(kv[0])):
            sid = int(sid_str)
            p_info = prompt_by_sid[sid]
            ep_dir = get_benchmark_dir("episodes", env_clean, exp_id, ckpt_step, start_id=sid)
            rew_dir = get_benchmark_dir("rewards", env_clean, exp_id, ckpt_step, start_id=sid)
            txt_dir = get_benchmark_dir("text_trajectories", env_clean, exp_id, ckpt_step, start_id=sid)
            ep_dir.mkdir(parents=True, exist_ok=True)
            rew_dir.mkdir(parents=True, exist_ok=True)
            txt_dir.mkdir(parents=True, exist_ok=True)

            for r_obj in rollouts:
                ep_num = int(r_obj["episode_num"])
                npz_dict, txt_payload = build_episode_arrays_and_json(
                    rollout=r_obj,
                    prompt_info=p_info,
                    ckpt_step=ckpt_step,
                    stage_name=stage_name,
                    embeddings_map=embeddings_map,
                    proj_mat=proj_mat,
                    subaction_names=subaction_names,
                    subaction_labels=subaction_labels,
                )
                np.savez_compressed(ep_dir / f"benchmark_{ep_num}.npz", **npz_dict)
                np.save(rew_dir / f"rewards_{ep_num}.npy", npz_dict["rewards"])
                save_text_trajectory_json(txt_payload, txt_dir / f"episode_{ep_num}.json")

                # Collect non-root step transitions (steps 1..5 paired with incoming action `actions[0..4]`)
                ckpt_obs_list.append(npz_dict["obs"][1:])
                ckpt_act_list.append(npz_dict["actions"][:-1])
                ckpt_rew_list.append(npz_dict["rewards"][1:])
                # Also include root prompt observation with zero reward so VSUP covers root region smoothly
                ckpt_obs_list.append(npz_dict["obs"][:1])
                ckpt_act_list.append(npz_dict["actions"][:1])
                ckpt_rew_list.append(npz_dict["rewards"][:1])

        obs_cat = np.concatenate(ckpt_obs_list, axis=0)
        act_cat = np.concatenate(ckpt_act_list, axis=0)
        rew_cat = np.concatenate(ckpt_rew_list, axis=0)
        all_ckpt_obs_for_rm.append(obs_cat)

        policy_zip = model_dir / f"rl_model_{ckpt_step}_steps.zip"
        fit_bc_ppo_checkpoint(obs_cat, act_cat, policy_zip, n_actions=n_actions, seed=42 + ckpt_step)
        if ckpt_step == checkpoints[-1]:
            shutil.copyfile(policy_zip, model_dir / "best_model.zip")

        rm_ckpt = reward_model_dir / f"reward_model_{EXP_NAME}_cp{ckpt_step}.ckpt"
        fit_masksembles_reward_checkpoint(obs_cat, act_cat, rew_cat, rm_ckpt, n_actions=n_actions, seed=100 + ckpt_step)

        predictors_by_ckpt[ckpt_step] = RewardUncertaintyPredictor(
            reward_model_path=str(rm_ckpt),
            policy_model_path=str(policy_zip),
            policy_algorithm="ppo",
            device="cpu",
            reward_model_type="separate",
        )
        print(f"[ckpt {ckpt_step}] Saved 24 episodes, BC policy ({policy_zip.name}), & Masksembles RM ({rm_ckpt.name})")

    # 2. Preload episode grids in exact `(checkpoint, start_id)` order for shared inverse training
    start_ids = sorted(prompt_by_sid.keys())
    ep_data_grid: dict[tuple[int, int], dict[str, Any]] = {}
    raw_obs_chunks: list[np.ndarray] = []
    for ckpt_step in checkpoints:
        for sid in start_ids:
            ep_dir = get_benchmark_dir("episodes", env_clean, exp_id, ckpt_step, start_id=sid)
            ep_data = load_episodes(str(ep_dir))
            ep_data_grid[(ckpt_step, sid)] = ep_data
            raw_obs_chunks.append(np.asarray(ep_data["obs"], dtype=np.float32))
    combined_raw_obs = np.concatenate(raw_obs_chunks, axis=0)

    # 3. Fit experiment-wide Joint Projections + Inverse 20×20 VSUP Grids + ΔU Change Maps
    for method in args.methods:
        print(f"\n[projection] Fitting experiment-wide {method} projection for {EXP_NAME}...")
        proj_props: dict[str, Any] = {"n_components": 2}
        if method == "UMAP":
            proj_props.update({"n_neighbors": 15, "min_dist": 0.15, "metric": "euclidean"})

        joint_comp = JointProjectionComputer(
            experiment_name=EXP_NAME,
            checkpoints=checkpoints,
            projection_method=method,
            projection_props=proj_props,
            transition_embedding=False,
            feature_embedding=False,
            start_id=None,
        )
        joint_res = asyncio.run(joint_comp.compute_joint_projection())
        joint_meta_path = str(joint_res["metadata_path"])
        joint_meta_doc = json.loads(Path(joint_meta_path).read_text(encoding="utf-8"))
        global_x_range = tuple(joint_meta_doc["global_x_range"])
        global_y_range = tuple(joint_meta_doc["global_y_range"])
        projected_all = np.asarray(joint_res["projected_data"], dtype=np.float32)
        shared_inv_key = f"{env_clean}_{exp_id}_{method}_shared_inverse"

        first_inv = True
        for sid in start_ids:
            for ckpt_step in checkpoints:
                inv_opts = gp.InverseProjectionOptions(
                    grid_resolution=20,
                    auto_grid_range=False,
                    x_range=global_x_range,
                    y_range=global_y_range,
                    num_epochs=35,
                    batch_size=32,
                    force_retrain=first_inv,
                )
                first_inv = False

                async def _gen_one(c=ckpt_step, s=sid, io=inv_opts):
                    await gp.database.connect()
                    try:
                        return await gp.generate_projections(
                            experiment_id=EXP_NAME,
                            checkpoint_step=c,
                            projection_method=method,
                            projection_props=proj_props,
                            transition_embedding=False,
                            feature_embedding=False,
                            compute_inverse=True,
                            inverse_options=io,
                            joint_projection_path=joint_meta_path,
                            start_id=s,
                            inverse_training_obs=combined_raw_obs,
                            inverse_training_coords=projected_all,
                            shared_inverse_cache_key=shared_inv_key,
                        )
                    finally:
                        await gp.database.disconnect()

                proj_out = asyncio.run(_gen_one())
                proj_hash = build_projection_hash(env_clean, exp_id, ckpt_step, method, sid)
                proj_json_path = Path("data/saved_projections") / f"{proj_hash}.json"
                serializable = {
                    k: (v if k == "inverse_results" else (v.tolist() if isinstance(v, np.ndarray) else v))
                    for k, v in proj_out.items()
                }
                proj_json_path.write_text(json.dumps(serializable), encoding="utf-8")

                predictor = predictors_by_ckpt[ckpt_step]
                ep_data = ep_data_grid[(ckpt_step, sid)]
                preds = predictor.predict_for_inverse_projections(
                    inverse_projection_file=str(proj_json_path),
                    original_obs=ep_data["obs"],
                    original_actions=ep_data["actions"],
                    action_space_size=n_actions,
                )
                predictor.save_predictions(
                    predictions=preds,
                    output_dir="data/saved_projections",
                    filename_prefix="combined_predictions",
                    source_file=str(proj_json_path),
                )

                if method == "PCA" and "original_uncertainties" in preds:
                    unc_dir = get_benchmark_dir("uncertainty", env_clean, exp_id, ckpt_step, start_id=sid)
                    unc_dir.mkdir(parents=True, exist_ok=True)
                    unc_arr = np.asarray(preds["original_uncertainties"], dtype=np.float32).reshape(-1)
                    n_eps = len(first_ckpt_starts[str(sid)])
                    steps_per_ep = len(unc_arr) // max(1, n_eps)
                    for ep_i in range(n_eps):
                        np.save(
                            unc_dir / f"uncertainty_{ep_i}.npy",
                            unc_arr[ep_i * steps_per_ep : (ep_i + 1) * steps_per_ep],
                        )

            for prev_cp, curr_cp in zip(checkpoints[:-1], checkpoints[1:], strict=False):
                async def _gen_diff(p_c=prev_cp, c_c=curr_cp, s=sid, m=method):
                    await gp.database.connect()
                    try:
                        return await load_uncertainty_difference(
                            UncertaintyDifferenceRequest(
                                benchmark_id=exp_id,
                                previous_checkpoint_step=p_c,
                                current_checkpoint_step=c_c,
                                projection_method=m,
                                start_id=s,
                            )
                        )
                    finally:
                        await gp.database.disconnect()

                diff_res = asyncio.run(_gen_diff())
                print(
                    f"  [ΔU] {EXP_NAME} ({prev_cp} -> {curr_cp}, start_{sid}, {method}): "
                    f"mean ΔU={diff_res['difference_stats']['grid']['mean']:.4f}"
                )

    print(f"\n[complete] Successfully ingested '{EXP_NAME}' (id={exp_id}) into RLHF-Blender!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
