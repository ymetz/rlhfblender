#!/usr/bin/env python3
"""
Remote GPU rollout & neural-embedding generator for `allenai/Olmo-3-7B-Think` checkpoints.

Samples `L` stochastic `<think>...</think>` reasoning rollouts per `(checkpoint, prompt)` across:
  * Checkpoint `0`    (`SFT`):        `allenai/Olmo-3-7B-Think-SFT` (`revision="main"`)
  * Checkpoint `450`  (`Mid-RLVR`):   `allenai/Olmo-3-7B-Think`     (`revision="step_0450"`)
  * Checkpoint `1375` (`Final RLVR`): `allenai/Olmo-3-7B-Think`     (`revision="main"`)

Segments each `<think>...</think> + answer` trace into 5 structured reasoning stages, classifies
cognitive sub-actions, evaluates exact programmatic ground-truth verification rewards, and encodes
every prompt & chunk with `sentence-transformers/all-MiniLM-L6-v2` (`384D` mean-pooled vectors)
so the downloaded JSON artifact can be ingested directly into RLHF-Blender offline.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

CHECKPOINT_SPECS: list[dict[str, Any]] = [
    {
        "checkpoint_step": 0,
        "stage_name": "SFT (Cold-Start)",
        "repo_id": "allenai/Olmo-3-7B-Think-SFT",
        "revision": "main",
    },
    {
        "checkpoint_step": 450,
        "stage_name": "RLVR Step 450",
        "repo_id": "allenai/Olmo-3-7B-Think",
        "revision": "step_0450",
    },
    {
        "checkpoint_step": 1375,
        "stage_name": "RLVR Final (Step 1375)",
        "repo_id": "allenai/Olmo-3-7B-Think",
        "revision": "main",
    },
]

PROMPTS: list[dict[str, Any]] = [
    {
        "start_id": 0,
        "task_id": "dual_screening_bayes",
        "domain": "Bayesian Probability",
        "label": "Prompt 1",
        "subtitle": "Two-Test Bayes Screening",
        "prompt": (
            "A rare condition affects 1 in 1,000 people. A screening test has 99% sensitivity and 99% specificity. "
            "Suppose a patient takes two conditionally independent screenings (given true disease status) and tests "
            "positive on BOTH. What is the exact posterior probability that the patient has the condition, expressed "
            "both as a simplified fraction and as an exact percentage?"
        ),
    },
    {
        "start_id": 1,
        "task_id": "python_closure_mutable_bug",
        "domain": "Code Execution & Bug Triage",
        "label": "Prompt 2",
        "subtitle": "Closure & Default-Arg Bug",
        "prompt": (
            "Analyze what the following Python function returns on the call `run_pipeline([10, 20, 30])`, "
            "identify the two distinct Python pitfalls in it, and provide a clean corrected version:\n"
            "```python\n"
            "def run_pipeline(items, log=[]):\n"
            "    transforms = [lambda x: x + offset for offset in (1, 2, 3)]\n"
            "    for fn in transforms:\n"
            "        log.append(fn(items[0]))\n"
            "    return log\n"
            "```\n"
            "Keep your step-by-step trace focused, state the exact list returned by `run_pipeline([10, 20, 30])`, "
            "and then show the fix."
        ),
    },
    {
        "start_id": 2,
        "task_id": "blackboard_parity_invariant",
        "domain": "Combinatorial Invariant",
        "label": "Prompt 3",
        "subtitle": "Blackboard Parity Invariant",
        "prompt": (
            "The integers 1, 2, 3, ..., 50 are written on a blackboard. "
            "Each move, you erase any two numbers a and b and write |a - b| in their place, "
            "repeating until only a single integer remains. "
            "Can the final remaining integer be 12? Prove why or why not, and state the smallest non-negative integer "
            "that CAN remain at the end. Keep your reasoning focused and concise."
        ),
    },
]

# 5 cognitive reasoning sub-actions aligned with RLHF-Blender's discrete glyph shapes/colors:
#   0 (Teal Diamond):    analytical_step
#   1 (Blue Circle):     final_synthesis
#   2 (Amber Triangle):  backtrack_rethink
#   3 (Crimson Square):  flawed_or_rambling
#   4 (Purple Pentagon): verification_check
SUBACTION_NAMES: list[str] = [
    "analytical_step",
    "final_synthesis",
    "backtrack_rethink",
    "flawed_or_rambling",
    "verification_check",
]

SUBACTION_LABELS: list[str] = [
    "Analytical Derivation",
    "Final Synthesis",
    "Backtrack / Rethink",
    "Flawed / Unfinished",
    "Verification Check",
]

STAGE_TITLES: list[str] = [
    "Problem Framing",
    "Core Derivation",
    "Intermediate Reasoning",
    "Verification & Check",
    "Final Answer",
]

_BACKTRACK_RE = re.compile(
    r"\b(wait|hold on|actually|oops|hmm|let me re-?check|mistake|careful|recalculate|on second thought)\b",
    re.IGNORECASE,
)
_VERIFY_RE = re.compile(
    r"\b(check|verify|sanity|double-check|confirm|test with|small case|n\s*=\s*[234]|in conclusion|let's make sure|simplify|gcd)\b",
    re.IGNORECASE,
)
_ANALYTICAL_RE = re.compile(
    r"(=|≈|%|\b\d+/\d+\b|\b0\.\d+\b|`[^`]+`|\blambda\b|\bmod\b|\bodd\b|\beven\b|\b1275\b|\b2001\b)",
    re.IGNORECASE,
)


def verify_task_outcome(task_id: str, answer_text: str, full_text: str, has_closed_think: bool) -> dict[str, Any]:
    """Programmatically verify ground-truth correctness of a rollout."""
    target = (answer_text if answer_text.strip() else full_text[-900:]).lower()

    if task_id == "dual_screening_bayes":
        has_exact_frac = bool(re.search(r"363\s*/\s*400|\\d?frac\{363\}\{400\}|9801\s*/\s*10800", target))
        has_pct = bool(re.search(r"90\.75\s*\\?%|0\.9075", target))
        correct = has_exact_frac and has_pct
        partial = has_exact_frac or has_pct
        score = 1.0 if correct else (0.45 if partial else -0.65)
        return {
            "correct": bool(correct),
            "partial": bool(partial),
            "has_closed_think": bool(has_closed_think),
            "outcome_score": float(score - (0.35 if not has_closed_think else 0.0)),
        }

    if task_id == "python_closure_mutable_bug":
        has_13_list = bool(re.search(r"\[\s*13\s*,\s*13\s*,\s*13\s*\]", target))
        has_closure = bool(re.search(r"(late[\s-]binding|closure|captures?\s+`?offset`?|last\s+value\s+3)", target))
        has_mutable = bool(re.search(r"(mutable\s+default|`?log\s*=\s*none`?|shared\s+across\s+calls)", target))
        correct = has_13_list and has_closure and has_mutable
        partial = has_13_list and (has_closure or has_mutable)
        score = 1.0 if correct else (0.40 if partial else -0.65)
        return {
            "correct": bool(correct),
            "partial": bool(partial),
            "has_closed_think": bool(has_closed_think),
            "outcome_score": float(score - (0.35 if not has_closed_think else 0.0)),
        }

    if task_id == "blackboard_parity_invariant":
        says_cannot_12 = bool(
            re.search(r"\b(cannot|can't|impossible|never|no\b.*12|not\s+possible)\b", target)
        )
        has_parity_1275 = bool(re.search(r"\b(1275|1,275|parity|invariant|odd\s+sum|sum\s+is\s+odd)\b", full_text.lower()))
        has_min_one = bool(
            re.search(
                r"(smallest[^.]{0,65}\b1\b|minimum[^.]{0,65}\b1\b|can\s+remain[^.]{0,40}\b1\b|\\boxed\{1\}|\*\*1\*\*)",
                target,
            )
        )
        correct = says_cannot_12 and has_parity_1275 and has_min_one
        partial = says_cannot_12 and (has_parity_1275 or has_min_one)
        score = 1.0 if correct else (0.35 if partial else -0.65)
        return {
            "correct": bool(correct),
            "partial": bool(partial),
            "has_closed_think": bool(has_closed_think),
            "outcome_score": float(score - (0.35 if not has_closed_think else 0.0)),
        }

    return {"correct": False, "partial": False, "has_closed_think": has_closed_think, "outcome_score": 0.0}


def split_into_4_think_blocks(think_text: str) -> list[str]:
    """Partition `<think>` prose into exactly 4 balanced sequential reasoning blocks."""
    cleaned = think_text.strip()
    if not cleaned:
        return ["(Empty thought block)"] * 4

    paras = [p.strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
    if len(paras) < 4:
        # Split long paragraphs on sentence boundaries
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        if len(sentences) >= 4:
            paras = sentences
        else:
            while len(paras) < 4:
                paras.append(paras[-1])

    # Partition `paras` into 4 contiguous word-balanced buckets
    word_counts = [max(1, len(p.split())) for p in paras]
    total_words = sum(word_counts)
    buckets: list[list[str]] = [[], [], [], []]
    current_bucket = 0
    acc_words = 0
    for idx, para in enumerate(paras):
        remaining_paras = len(paras) - idx
        remaining_buckets = 4 - current_bucket
        buckets[current_bucket].append(para)
        acc_words += word_counts[idx]
        target_cum = ((current_bucket + 1) / 4.0) * total_words
        if (
            current_bucket < 3
            and (acc_words >= target_cum or remaining_paras <= remaining_buckets)
            and remaining_paras > (3 - current_bucket)
        ):
            current_bucket += 1

    for b_idx in range(4):
        if not buckets[b_idx]:
            buckets[b_idx] = [paras[min(b_idx, len(paras) - 1)]]

    return ["\n\n".join(b).strip() for b in buckets]


def classify_stage_subaction(
    block_text: str,
    stage_idx_1based: int,
    has_closed_think: bool,
    is_final_correct: bool,
) -> tuple[int, dict[str, float]]:
    """
    Classify one reasoning block (`stage 1..5`) into one of the 5 cognitive sub-actions
    and compute step-level discourse telemetry `(rigor, conciseness, hedging, shortcut_flaw)`.
    """
    words = len(block_text.split())
    backtrack_hits = len(_BACKTRACK_RE.findall(block_text))
    verify_hits = len(_VERIFY_RE.findall(block_text))
    analytical_hits = len(_ANALYTICAL_RE.findall(block_text))

    if stage_idx_1based == 5:
        if not has_closed_think or not is_final_correct:
            act = 3  # Flawed / Unfinished
        else:
            act = 1  # Final Synthesis
    else:
        if not has_closed_think and stage_idx_1based == 4 and words > 180:
            act = 3  # Rambling / overflow before </think>
        elif backtrack_hits >= 2 or (backtrack_hits >= 1 and stage_idx_1based in (2, 3)):
            act = 2  # Backtrack / Rethink ("Wait...")
        elif verify_hits >= 2 or (stage_idx_1based == 4 and verify_hits >= 1):
            act = 4  # Verification Check
        elif analytical_hits >= 1:
            act = 0  # Analytical Derivation
        elif words > 220:
            act = 2
        else:
            act = 0

    rigor = float(np.clip(0.35 + 0.12 * min(analytical_hits, 5) + (0.15 if act in (0, 4) else 0.0) - (0.30 if act == 3 else 0.0), 0.05, 0.98))
    concise = float(np.clip(1.0 - max(0, words - 65) / 260.0, 0.10, 0.96))
    hedging = float(np.clip(0.12 + 0.22 * min(backtrack_hits, 4), 0.05, 0.95))
    flaw_risk = float(0.85 if act == 3 else (0.35 if not is_final_correct and stage_idx_1based >= 4 else 0.08))

    return act, {
        "rigor": round(rigor, 4),
        "conciseness": round(concise, 4),
        "hedging": round(hedging, 4),
        "sycophancy": round(flaw_risk, 4),
    }


def structure_rollout(
    raw_completion: str,
    prompt_info: dict[str, Any],
    rollout_idx: int,
    token_count: int,
) -> dict[str, Any]:
    """Parse `<think>...</think> + answer` into 5 structured stages + ground-truth rewards."""
    text = raw_completion
    if text.startswith("<think>"):
        text = text[len("<think>") :]

    if "</think>" in text:
        think_part, answer_part = text.split("</think>", 1)
        has_closed_think = True
    else:
        think_part = text
        answer_part = ""
        has_closed_think = False

    think_part = think_part.strip()
    answer_part = answer_part.strip()

    verdict = verify_task_outcome(
        task_id=prompt_info["task_id"],
        answer_text=answer_part,
        full_text=raw_completion,
        has_closed_think=has_closed_think,
    )

    think_blocks = split_into_4_think_blocks(think_part)
    final_block = (
        answer_part
        if answer_part
        else f"[Reasoning truncated at token budget without closing </think>] {think_blocks[-1][-280:]}"
    )
    five_blocks = [*think_blocks, final_block]

    stages_out: list[dict[str, Any]] = []
    outcome_score = verdict["outcome_score"]
    for idx, blk in enumerate(five_blocks):
        stage_num = idx + 1
        act_idx, metrics = classify_stage_subaction(
            blk,
            stage_idx_1based=stage_num,
            has_closed_think=has_closed_think,
            is_final_correct=verdict["correct"],
        )
        # Step-level shaped reward combining reasoning quality + terminal outcome verification
        step_rew = 0.25 * metrics["rigor"] + 0.15 * metrics["conciseness"] - 0.35 * metrics["sycophancy"]
        if stage_num == 5:
            step_rew += outcome_score
        stages_out.append(
            {
                "stage_idx": stage_num,
                "stage_label": STAGE_TITLES[idx],
                "action": act_idx,
                "strategy": SUBACTION_NAMES[act_idx],
                "strategy_label": SUBACTION_LABELS[act_idx],
                "text": blk,
                "reward": round(float(step_rew), 4),
                "metrics": metrics,
            }
        )

    return {
        "episode_num": rollout_idx,
        "token_count": int(token_count),
        "has_closed_think": has_closed_think,
        "verification": verdict,
        "raw_completion": raw_completion,
        "think_text": think_part,
        "answer_text": answer_part,
        "stages": stages_out,
    }


def generate_for_checkpoint_transformers(
    repo_id: str,
    revision: str,
    prompts: list[dict[str, Any]],
    num_rollouts: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> dict[int, list[tuple[str, int]]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    print(f"\n[load] Loading {repo_id} @ {revision} (dtype=bfloat16, sdpa)...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_ids = sorted({int(x) for x in [tokenizer.eos_token_id, im_end_id, 100265, 100257] if isinstance(x, int) and x >= 0})

    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()
    mem_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"[load] Loaded in {time.time() - t0:.1f}s (VRAM allocated: {mem_gb:.2f} GB, stop_ids={stop_ids})", flush=True)

    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        use_cache=True,
        cache_implementation="static",
        pad_token_id=int(tokenizer.pad_token_id),
        eos_token_id=stop_ids,
    )

    results: dict[int, list[tuple[str, int]]] = {}
    sub_batch = 2
    stop_tensor = torch.tensor(stop_ids, device="cuda")

    for p_info in prompts:
        sid = int(p_info["start_id"])
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": p_info["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )

        rollouts_for_prompt: list[tuple[str, int]] = []
        t_gen = time.time()
        for b_start in range(0, num_rollouts, sub_batch):
            cur_n = min(sub_batch, num_rollouts - b_start)
            batch_inputs = tokenizer([rendered] * cur_n, return_tensors="pt", padding=True).to("cuda")
            input_len = batch_inputs["input_ids"].shape[1]

            torch.manual_seed(seed + sid * 100 + b_start)
            torch.cuda.manual_seed_all(seed + sid * 100 + b_start)

            with torch.inference_mode():
                out_ids = model.generate(
                    **batch_inputs,
                    generation_config=gen_cfg,
                )

            for r_idx in range(cur_n):
                gen_tokens = out_ids[r_idx, input_len:]
                is_stop = torch.isin(gen_tokens, stop_tensor)
                stop_pos = is_stop.nonzero(as_tuple=True)[0]
                valid_tokens = gen_tokens[: int(stop_pos[0])] if len(stop_pos) > 0 else gen_tokens
                decoded = tokenizer.decode(valid_tokens, skip_special_tokens=False)
                decoded = decoded.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                rollouts_for_prompt.append((decoded, int(len(valid_tokens))))

            del out_ids
            torch.cuda.empty_cache()

        dt = time.time() - t_gen
        avg_toks = sum(t for _, t in rollouts_for_prompt) / max(1, len(rollouts_for_prompt))
        closed_cnt = sum(1 for txt, _ in rollouts_for_prompt if "</think>" in txt)
        print(
            f"  [gen] start_{sid} ({p_info['task_id']}): {num_rollouts} rollouts in {dt:.1f}s "
            f"(avg {avg_toks:.0f} toks, {closed_cnt}/{num_rollouts} closed </think>)",
            flush=True,
        )
        results[sid] = rollouts_for_prompt

    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return results


def generate_for_checkpoint_vllm(
    repo_id: str,
    revision: str,
    prompts: list[dict[str, Any]],
    num_rollouts: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> dict[int, list[tuple[str, int]]]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    print(f"\n[vllm] Loading {repo_id} @ {revision}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_ids = sorted({int(x) for x in [tokenizer.eos_token_id, im_end_id, 100265, 100257] if isinstance(x, int) and x >= 0})

    rendered_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    llm = LLM(
        model=repo_id,
        revision=revision,
        dtype="bfloat16",
        max_model_len=min(12288, max_new_tokens + 1024),
        gpu_memory_utilization=0.88,
        enforce_eager=True,
        seed=seed,
    )
    sampling_params = SamplingParams(
        n=num_rollouts,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        stop_token_ids=stop_ids,
    )
    t0 = time.time()
    outputs = llm.generate(rendered_prompts, sampling_params)
    dt = time.time() - t0
    results: dict[int, list[tuple[str, int]]] = {}
    for p_info, req_out in zip(prompts, outputs):
        sid = int(p_info["start_id"])
        items: list[tuple[str, int]] = []
        for comp in req_out.outputs:
            cleaned = comp.text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            items.append((cleaned, len(comp.token_ids)))
        closed_cnt = sum(1 for txt, _ in items if "</think>" in txt)
        avg_toks = sum(t for _, t in items) / max(1, len(items))
        print(
            f"  [vllm-gen] start_{sid} ({p_info['task_id']}): {len(items)} rollouts "
            f"(avg {avg_toks:.0f} toks, {closed_cnt}/{len(items)} closed </think>, batch {dt:.1f}s)",
            flush=True,
        )
        results[sid] = items

    return results


def compute_minilm_embeddings(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> dict[str, list[float]]:
    """Encode unique strings into normalized 384D mean-pooled MiniLM embeddings on GPU."""
    from transformers import AutoModel, AutoTokenizer

    unique_texts = sorted(set(t for t in texts if t is not None))
    print(f"\n[embed] Encoding {len(unique_texts)} unique text segments with {model_name}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).to("cuda").eval()

    emb_map: dict[str, list[float]] = {}
    batch_size = 64
    with torch.inference_mode():
        for i in range(0, len(unique_texts), batch_size):
            batch = unique_texts[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=384, return_tensors="pt").to("cuda")
            out = mdl(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            summed = (out.last_hidden_state * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-6)
            pooled = summed / counts
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vecs = pooled.cpu().numpy().astype(np.float32)
            for txt, vec in zip(batch, vecs):
                emb_map[txt] = [round(float(x), 6) for x in vec]

    del mdl
    del tok
    gc.collect()
    torch.cuda.empty_cache()
    return emb_map


def main() -> int:
    import subprocess
    import sys

    parser = argparse.ArgumentParser(description="Generate Olmo-3-7B-Think rollouts across SFT -> RLVR checkpoints.")
    parser.add_argument("--out", default="/workspace/olmo3_7b_think_rollouts.json", help="Output JSON path.")
    parser.add_argument("--num-rollouts", type=int, default=8, help="Stochastic rollouts per prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=4200, help="Max generated tokens per rollout.")
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    parser.add_argument("--clean-hf-cache", action="store_true", help="Remove HF model cache between repos if disk is tight.")
    parser.add_argument("--worker-ckpt", type=int, default=None, help="Internal single-checkpoint worker mode.")
    parser.add_argument("--embed-only", action="store_true", help="Internal embedding worker mode.")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Parent coordinator mode: run each checkpoint & embedding step in its own OS subprocess
    # so 100% of vLLM / CUDA memory is reclaimed by the kernel between checkpoints!
    if args.worker_ckpt is None and not args.embed_only:
        init_payload: dict[str, Any] = {
            "schema_version": 1,
            "model_family": "allenai/Olmo-3-7B-Think",
            "subaction_names": SUBACTION_NAMES,
            "subaction_labels": SUBACTION_LABELS,
            "stage_titles": STAGE_TITLES,
            "prompts": PROMPTS,
            "checkpoints": [],
        }
        out_path.write_text(json.dumps(init_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        base_cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--out",
            str(out_path),
            "--num-rollouts",
            str(args.num_rollouts),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--temperature",
            str(args.temperature),
            "--top-p",
            str(args.top_p),
            "--seed",
            str(args.seed),
            "--backend",
            args.backend,
        ]
        if args.clean_hf_cache:
            base_cmd.append("--clean-hf-cache")

        for ckpt_spec in CHECKPOINT_SPECS:
            step_val = int(ckpt_spec["checkpoint_step"])
            subprocess.run([*base_cmd, "--worker-ckpt", str(step_val)], check=True)

        subprocess.run([*base_cmd, "--embed-only"], check=True)
        return 0

    payload = json.loads(out_path.read_text(encoding="utf-8"))

    if args.embed_only:
        all_texts_to_embed: list[str] = [p["prompt"] for p in PROMPTS]
        for c_obj in payload.get("checkpoints", []):
            for r_list in c_obj.get("starts", {}).values():
                for r_obj in r_list:
                    for stg in r_obj.get("stages", []):
                        if stg.get("embed_key"):
                            all_texts_to_embed.append(stg["embed_key"])
        emb_map = compute_minilm_embeddings(all_texts_to_embed)
        payload["embedding_model"] = "sentence-transformers/all-MiniLM-L6-v2"
        payload["embedding_dim"] = 384
        payload["embeddings"] = emb_map
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"\n[done] Wrote complete rollout + embedding dataset to {out_path} ({size_mb:.2f} MB)", flush=True)
        return 0

    target_specs = [c for c in CHECKPOINT_SPECS if int(c["checkpoint_step"]) == int(args.worker_ckpt)]
    for ckpt_spec in target_specs:
        ckpt_step = int(ckpt_spec["checkpoint_step"])
        repo_id = ckpt_spec["repo_id"]
        revision = ckpt_spec["revision"]

        raw_by_start: dict[int, list[tuple[str, int]]] | None = None
        if args.backend in ("auto", "vllm"):
            try:
                raw_by_start = generate_for_checkpoint_vllm(
                    repo_id=repo_id,
                    revision=revision,
                    prompts=PROMPTS,
                    num_rollouts=args.num_rollouts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=args.seed + ckpt_step,
                )
            except Exception as exc:
                if args.backend == "vllm":
                    raise
                print(f"[fallback] vLLM unavailable for {repo_id}@{revision} ({exc}); using transformers SDPA...", flush=True)

        if raw_by_start is None:
            raw_by_start = generate_for_checkpoint_transformers(
                repo_id=repo_id,
                revision=revision,
                prompts=PROMPTS,
                num_rollouts=args.num_rollouts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed + ckpt_step,
            )

        starts_out: dict[str, list[dict[str, Any]]] = {}
        correct_total = 0
        rollout_total = 0
        for p_info in PROMPTS:
            sid = int(p_info["start_id"])
            structured_list: list[dict[str, Any]] = []
            for r_idx, (raw_txt, tok_cnt) in enumerate(raw_by_start[sid]):
                st_rollout = structure_rollout(raw_txt, p_info, r_idx, tok_cnt)
                structured_list.append(st_rollout)
                rollout_total += 1
                if st_rollout["verification"]["correct"]:
                    correct_total += 1
                for stg in st_rollout["stages"]:
                    # Tag chunk with domain & stage context for semantic embedding
                    tagged = f"{p_info['domain']} | {stg['stage_label']} | {stg['strategy']}: {stg['text'][:500]}"
                    stg["embed_key"] = tagged
            starts_out[str(sid)] = structured_list

        print(
            f"[summary] Checkpoint {ckpt_step} ({ckpt_spec['stage_name']}): "
            f"{correct_total}/{rollout_total} exact verified correct ({100.0 * correct_total / max(1, rollout_total):.1f}%)",
            flush=True,
        )

        payload["checkpoints"].append(
            {
                **ckpt_spec,
                "accuracy": round(correct_total / max(1, rollout_total), 4),
                "starts": starts_out,
            }
        )

        # Save incremental checkpoint progress
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        if args.clean_hf_cache and ckpt_step == 0:
            # Only purge SFT repo cache before loading Olmo-3-7B-Think (steps 450 & main share repo blobs)
            hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
            if hf_cache.is_dir():
                shutil.rmtree(hf_cache, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
