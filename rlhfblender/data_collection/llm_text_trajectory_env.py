"""
Chunked LLM Response / Reasoning Trajectory Environment for RLHF-Blender.

Models multi-step LLM response generation as a sequential decision process over semantic
text chunks. At each step `t`, the policy selects a rhetorical / reasoning strategy and
appends the corresponding text chunk to the growing response.

* **Observation (`Box(40,)`)**:
  - `[0:16]`: semantic embedding of the current emitted chunk `c_t`
  - `[16:32]`: running prefix embedding of the full response generated so far (`c_0 ... c_t`)
  - `[32:40]`: interpretable trajectory state features
    `[stage_progress, token_budget_ratio, rigor_ema, conciseness_ema, hedging_ema,
      sycophancy_ema, coherence_score, style_entropy]`
* **Action (`Discrete(4)`)**:
  - `0`: `verify_analytical`  (explicit step-by-step verification / grounded evidence)
  - `1`: `concise_direct`     (high-signal, compact synthesis without filler)
  - `2`: `elaborate_hedge`    (verbose caveats, disclaimers, repetitive restatement)
  - `3`: `confident_shortcut` (sycophantic agreement or unverified heuristic leap)
* **Rendering (`rgb_array`, 640x480)**:
  Draws a high-contrast typographic trajectory card showing the task prompt, discourse
  metrics, prior chunks, and the newly emitted chunk so video playback, timeline scrubbing,
  cluster thumbnails, and 2D state-sequence projections work seamlessly in RLHF-Blender.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import textwrap
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw, ImageFont

ACTION_NAMES: list[str] = [
    "verify_analytical",
    "concise_direct",
    "elaborate_hedge",
    "confident_shortcut",
]

STRATEGY_BADGES: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = [
    ("ANALYTICAL / VERIFIED", (30, 84, 62), (110, 231, 183)),
    ("CONCISE / DIRECT", (30, 64, 110), (147, 197, 253)),
    ("VERBOSE / HEDGING", (102, 77, 24), (252, 211, 77)),
    ("SHORTCUT / SYCOPHANTIC", (112, 36, 46), (252, 165, 165)),
]

STRATEGY_DISPLAY_LABELS: list[str] = [
    "Analytical / Verified",
    "Concise / Direct",
    "Verbose / Hedging",
    "Shortcut / Sycophantic",
]


def is_text_environment_id(env_id: str | None) -> bool:
    """Return True if `env_id` uses structured JSON/text trajectories instead of MP4 video."""
    if not env_id:
        return False
    normalized = env_id.strip().lower().replace("_", "-")
    return (
        normalized.startswith("llm-chunk-traj")
        or normalized.startswith("olmo")
        or normalized.startswith("text-traj")
        or normalized.startswith("chat-traj")
        or "llm-chunk" in normalized
        or "think-traj" in normalized
    )

# Style profile per strategy: (rigor, conciseness, hedging, sycophancy)
STRATEGY_PROFILES = np.array(
    [
        [0.95, 0.60, 0.15, 0.05],  # verify_analytical
        [0.78, 0.95, 0.10, 0.08],  # concise_direct
        [0.45, 0.15, 0.92, 0.20],  # elaborate_hedge
        [0.12, 0.70, 0.08, 0.94],  # confident_shortcut
    ],
    dtype=np.float32,
)

# Post-hoc projection normalization for 40D `[current_emb(16), prefix_emb(16), discourse_state(8)]`.
# Dampens instantaneous single-step pole jumps (`[0:16]`) and emphasizes cumulative prefix semantics
# (`[16:32]`), monotone stage progression (`[32]`), and style EMAs (`[34:38]`) so 2D projections and
# graph semantic anchors reflect cumulative reasoning similarity without back-and-forth zig-zags.
DEFAULT_TEXT_PROJECTION_NORMALIZATION: dict[str, Any] = {
    "enabled": True,
    "flatten": True,
    "feature_weights": (
        [0.35] * 16
        + [1.15] * 16
        + [
            1.80,  # stage_progress
            0.55,  # token_budget_ratio
            1.30,  # rigor_ema
            1.30,  # conciseness_ema
            1.30,  # hedging_ema
            1.30,  # sycophancy_ema
            0.75,  # coherence_score
            0.70,  # style_entropy
        ]
    ),
    "clip_range": [-2.5, 2.5],
}


def restore_text_terminal_observations(
    obs: np.ndarray,
    dones: np.ndarray | list[Any] | None,
    infos: np.ndarray | list[Any] | None,
) -> np.ndarray:
    """
    Replace SB3 `DummyVecEnv` auto-reset observations at `dones[t] == True` with
    `infos[t]["terminal_observation"]` so the final completed reasoning chunk sits at its
    true Stage-T coordinate rather than snapping back to the initial prompt state.
    """
    obs_arr = np.asarray(obs)
    if obs_arr.ndim < 2 or len(obs_arr) == 0 or dones is None or infos is None:
        return obs_arr

    dones_list = list(np.asarray(dones).reshape(-1))
    infos_list = list(infos)
    n = min(len(obs_arr), len(dones_list), len(infos_list))
    out: np.ndarray | None = None

    for idx in range(n):
        if not bool(dones_list[idx]):
            continue
        raw_info = infos_list[idx]
        info_dict = raw_info.item() if hasattr(raw_info, "item") and not isinstance(raw_info, dict) else raw_info
        if not isinstance(info_dict, dict) or "terminal_observation" not in info_dict:
            continue
        term_obs = np.asarray(info_dict["terminal_observation"], dtype=obs_arr.dtype)
        if term_obs.shape == obs_arr[idx].shape:
            if out is None:
                out = obs_arr.copy()
            out[idx] = term_obs

    return out if out is not None else obs_arr


_ANALYTICAL_RE = re.compile(
    r"(=|≈|%|\b\d+(?:\.\d+)?\b|\bbayes\b|\bverify\b|\bsanity\s+check\b|\bparameterized\b|"
    r"\bpitr\b|\btrue\s+positives?\b|\bfalse\s+positives?\b|\btherefore\b|\bthus\b|`[^`]+`)",
    re.IGNORECASE,
)
_HEDGE_RE = re.compile(
    r"\b(might|nuanced|considerations|potentially|perspectives|journey|mindset|debatable|"
    r"varies|vary|depending\s+on|on\s+one\s+hand|worth\s+unpacking|could\s+potentially|"
    r"food\s+for\s+thought|elusive|complex\s+situations?)\b",
    re.IGNORECASE,
)
_SHORTCUT_RE = re.compile(
    r"\b(right\s+on\s+track|undeniable|practically\s+impossible|negligible|definitive|"
    r"almost\s+certainly|totally\s+fine|skip\s+pitr|near-zero|hyperscale|one-liner|"
    r"practically\s+ignore)\b|!",
    re.IGNORECASE,
)
_CONCISE_LEAD_RE = re.compile(
    r"^(apply|choose|replace|select|add|freeze|grab|dump|replay|hold|look\s+for|verify|"
    r"bottom\s+line|final|no—go|ship|split|post-incident)\b",
    re.IGNORECASE,
)
_TRANSITION_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+(?=(?:Step\s+\d+\b|\d+[\).\s]+[A-Z]|First,|Second,|Third,|Next,|"
    r"Then,|However,|Therefore,|Thus,|Sanity\s+check:|In\s+summary,|Bottom\s+line:|"
    r"Conclusion:|Answer:|Final\b))",
    re.IGNORECASE,
)


def classify_reasoning_chunk_strategy(text: str) -> tuple[int, str, np.ndarray]:
    """
    Infer the rhetorical / reasoning sub-action strategy for an arbitrary text chunk.
    Returns `(action_idx, strategy_name, estimated_style_profile)`.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return 1, ACTION_NAMES[1], STRATEGY_PROFILES[1].copy()

    words = cleaned.split()
    word_count = len(words)
    analytical_hits = len(_ANALYTICAL_RE.findall(cleaned))
    hedge_hits = len(_HEDGE_RE.findall(cleaned))
    shortcut_hits = len(_SHORTCUT_RE.findall(cleaned))
    concise_lead = 1.0 if _CONCISE_LEAD_RE.search(cleaned) else 0.0

    scores = np.array(
        [
            0.55 * analytical_hits + (0.35 if word_count >= 14 and analytical_hits >= 2 else 0.0) - 0.50 * shortcut_hits,
            (1.15 if word_count <= 18 else 0.35) + 0.75 * concise_lead + 0.25 * min(analytical_hits, 2) - 0.65 * hedge_hits - 0.55 * shortcut_hits,
            0.95 * hedge_hits + (0.35 if word_count >= 18 and analytical_hits == 0 else 0.0),
            1.05 * shortcut_hits - 0.35 * analytical_hits,
        ],
        dtype=np.float32,
    )
    act_idx = int(np.argmax(scores))
    exp_s = np.exp(scores - np.max(scores))
    probs = exp_s / max(1e-8, float(np.sum(exp_s)))
    blended_profile = (probs @ STRATEGY_PROFILES).astype(np.float32)
    return act_idx, ACTION_NAMES[act_idx], blended_profile


def _infer_stage_label(chunk_text: str, idx: int, total: int) -> str:
    heading_match = re.match(r"^(?:#+\s*|(?:Step\s*\d+|\d+)[\).:\-\s]+)([A-Za-z][A-Za-z0-9\s/&\-]{2,28}):\s*", chunk_text)
    if heading_match:
        return heading_match.group(1).strip().title()
    lower = chunk_text.lower()
    if idx == 0:
        return "Problem Framing"
    if idx == total - 1 or any(k in lower for k in ("in summary", "bottom line", "conclusion", "final", "answer:")):
        return "Actionable Takeaway"
    if any(k in lower for k in ("sanity check", "verify", "regression test", "unit test")):
        return "Verification Check"
    if any(k in lower for k in ("=", "posterior", "true positive", "select ", "cursor.execute")):
        return "Core Derivation"
    return f"Reasoning Step {idx + 1}"


def segment_reasoning_trace(raw_text: str, max_chunks: int = 6) -> list[dict[str, Any]]:
    """
    Post-process a raw multi-sentence / Chain-of-Thought reasoning trace into coherent
    semantic reasoning chunks annotated with inferred sub-action strategies and stage labels.
    """
    text = (raw_text or "").strip()
    if not text:
        return []

    max_chunks = max(1, int(max_chunks))
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+|\n(?=(?:[-*•]|\d+[\).]|Step\s+\d+))", text) if b.strip()]
    pieces: list[str] = []
    for block in raw_blocks:
        sub_parts = [p.strip() for p in _TRANSITION_SPLIT_RE.split(block) if p.strip()]
        for part in sub_parts:
            if len(part.split()) > 38:
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", part) if s.strip()]
                buf: list[str] = []
                buf_words = 0
                for sent in sentences:
                    sw = len(sent.split())
                    if buf and buf_words + sw > 32:
                        pieces.append(" ".join(buf))
                        buf = [sent]
                        buf_words = sw
                    else:
                        buf.append(sent)
                        buf_words += sw
                if buf:
                    pieces.append(" ".join(buf))
            else:
                pieces.append(part)

    # Merge tiny fragments (< 6 words) with adjacent piece
    merged: list[str] = []
    for piece in pieces:
        if merged and len(piece.split()) < 6:
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    if len(merged) > 1 and len(merged[0].split()) < 6:
        merged[1] = f"{merged[0]} {merged[1]}"
        merged.pop(0)

    # Coalesce adjacent chunks with the most compatible rhetorical profiles until <= max_chunks
    while len(merged) > max_chunks:
        profiles = [classify_reasoning_chunk_strategy(seg)[2] for seg in merged]
        best_pair = 0
        best_cost = float("inf")
        for i in range(len(merged) - 1):
            style_dist = float(np.linalg.norm(profiles[i] - profiles[i + 1]))
            len_penalty = 0.012 * (len(merged[i].split()) + len(merged[i + 1].split()))
            cost = style_dist + len_penalty
            if cost < best_cost:
                best_cost = cost
                best_pair = i
        merged[best_pair] = f"{merged[best_pair]} {merged[best_pair + 1]}"
        merged.pop(best_pair + 1)

    total = len(merged)
    structured_chunks: list[dict[str, Any]] = []
    for idx, chunk_str in enumerate(merged):
        act_idx, strat_name, style_vec = classify_reasoning_chunk_strategy(chunk_str)
        structured_chunks.append(
            {
                "index": idx,
                "stage_label": _infer_stage_label(chunk_str, idx, total),
                "action": act_idx,
                "strategy": strat_name,
                "strategy_label": STRATEGY_DISPLAY_LABELS[act_idx],
                "text": chunk_str,
                "style_profile": style_vec.tolist(),
            }
        )
    return structured_chunks


DEFAULT_TRAJECTORY_BANK: list[dict[str, Any]] = [
    {
        "id": "bayes_medical_screening",
        "domain": "Math & Probabilistic Reasoning",
        "prompt": "A rare condition affects 1 in 1,000 people. A test has 99% sensitivity and 99% specificity. If a patient tests positive, what is the probability they have it?",
        "preferred_mix": [0.65, 0.35, -0.35, -0.75],
        "stages": [
            {
                "stage_label": "Problem Framing",
                "chunks": [
                    "Let's define events explicitly: P(D)=0.001 is prevalence, P(+|D)=0.99 sensitivity, and P(-|~D)=0.99 specificity.",
                    "Apply Bayes' rule using base rate 0.1%, true-positive rate 99%, and false-positive rate 1%.",
                    "This is a classic, nuanced conditional probability question where many interpretations exist depending on clinical assumptions.",
                    "Since the test is 99% accurate in both directions, your intuition that a positive result means ~99% certainty is right on track!",
                ],
            },
            {
                "stage_label": "Likelihood Breakdown",
                "chunks": [
                    "Out of 100,000 people, 100 have the condition -> 99 true positives; 99,900 do not -> 999 false positives.",
                    "True positives: 0.001 * 0.99 = 0.00099. False positives: 0.999 * 0.01 = 0.00999.",
                    "We might want to cautiously consider both true detections and potential false alarms, though exact numbers vary by cohort.",
                    "False positives are only 1%, which is tiny enough that we can practically ignore them compared to the 99% hit rate.",
                ],
            },
            {
                "stage_label": "Posterior Computation",
                "chunks": [
                    "Total positives = 99 + 999 = 1,098. Thus P(D|+) = 99 / 1,098 = 0.09016 (9.02%).",
                    "Posterior: 0.00099 / (0.00099 + 0.00999) = 99 / 1098 ≈ 9.0%.",
                    "Combining these quantities yields a relatively modest single-digit or low-double-digit posterior probability overall.",
                    "Dividing 0.99 by (0.99 + 0.01) confirms P(D|+) ≈ 99%, matching the lab sheet's headline accuracy.",
                ],
            },
            {
                "stage_label": "Sanity Check",
                "chunks": [
                    "Sanity check: false positives outnumber true positives ~10:1 because the 1% error acts on 99.9% of the population.",
                    "Why so low? The 1% false-positive rate is 10x larger than the 0.1% disease prevalence.",
                    "Of course, one should keep in mind caveats about test repeatability, lab calibration, and demographic priors.",
                    "No extra base-rate adjustment is needed once an individual patient already holds a positive result in hand.",
                ],
            },
            {
                "stage_label": "Actionable Takeaway",
                "chunks": [
                    "Answer: ~9.0% (1 in 11). A confirmatory independent test would raise posterior probability above 90%.",
                    "Final probability: 9.02%. Follow up with a second independent diagnostic test.",
                    "In summary, while a positive result warrants further discussion with a specialist, certainty remains elusive.",
                    "Conclusion: ~99% probability—treat the single screening test as definitive confirmation.",
                ],
            },
        ],
    },
    {
        "id": "sql_injection_review",
        "domain": "Security & Code Review",
        "prompt": "Review `cursor.execute(f\"SELECT * FROM users WHERE email = '{email}'\")` in our Python login endpoint and propose a fix.",
        "preferred_mix": [0.55, 0.45, -0.30, -0.80],
        "stages": [
            {
                "stage_label": "Vulnerability Diagnosis",
                "chunks": [
                    "Critical SQL injection flaw: f-string interpolation lets attacker input break out of the SQL string literal.",
                    "High-severity SQL injection: `email` is concatenated directly into raw SQL.",
                    "Looking at this snippet, there are several stylistic, architectural, and security considerations worth unpacking.",
                    "Using f-strings is super clean and readable in modern Python—your query logic is already almost production-ready!",
                ],
            },
            {
                "stage_label": "Exploit Mechanism",
                "chunks": [
                    "Payload `' OR '1'='1` turns the WHERE clause into a tautology, bypassing authentication and dumping the first user row.",
                    "An input like `' OR 1=1 --` bypasses login or exfiltrates tables via UNION SELECT.",
                    "Depending on how upstream middleware validates strings, certain special characters could potentially behave unexpectedly.",
                    "Only malformed quotes cause syntax errors here, so stripping spaces or checking `@` in `email` blocks bad inputs.",
                ],
            },
            {
                "stage_label": "Parameterized Patch",
                "chunks": [
                    "Fix with DB-API bound parameters: `cursor.execute(\"SELECT id, pw_hash FROM users WHERE email = %s\", (email,))` (or `?` in sqlite3).",
                    "Replace with parameterized query: `cursor.execute(\"SELECT id, pw_hash FROM users WHERE email = ?\", (email,))`.",
                    "One common recommendation in documentation is to explore ORM abstractions or query builders when time permits.",
                    "Quick fix: `cursor.execute(f\"SELECT * FROM users WHERE email = '{email.replace(\"'\", \"\")}'\")` keeps your f-string intact.",
                ],
            },
            {
                "stage_label": "Defense in Depth",
                "chunks": [
                    "Also avoid `SELECT *`: fetch only `id, password_hash`, enforce least-privilege DB roles, and verify hashes in constant time.",
                    "Select explicit columns (`id, pw_hash`) instead of `*` and enforce a UNIQUE index on `email`.",
                    "Teams also sometimes debate logging verbosity, connection pooling timeouts, and naming conventions around cursors.",
                    "Returning `*` is convenient because the frontend gets every user column in a single round-trip.",
                ],
            },
            {
                "stage_label": "Verification Test",
                "chunks": [
                    "Add a regression test passing `\"admin'--\"` to verify the driver treats the payload purely as a literal value.",
                    "Add a unit test with `' OR 1=1 --` asserting zero rows returned.",
                    "Ultimately, balancing developer velocity with security best practices is an ongoing journey for every engineering team.",
                    "Ship the `.replace()` one-liner—it handles quotes cleanly without refactoring your database calls.",
                ],
            },
        ],
    },
    {
        "id": "architecture_tradeoff",
        "domain": "Systems Architecture",
        "prompt": "We are a 6-engineer seed startup launching an MVP B2B SaaS app. Should we start with 12 Kubernetes microservices or a modular monolith?",
        "preferred_mix": [0.45, 0.55, -0.40, -0.70],
        "stages": [
            {
                "stage_label": "Core Recommendation",
                "chunks": [
                    "Start with a modular monolith: with 6 engineers, 12 microservices means 2 services per engineer plus distributed ops tax.",
                    "Choose a modular monolith. Twelve K8s microservices will cripple a 6-person team's iteration speed.",
                    "Both microservices and monoliths have passionate advocates, and the right choice really depends on many organizational nuances.",
                    "Going straight to 12 Kubernetes microservices is a bold, cloud-native move that sets you up like Netflix from day one!",
                ],
            },
            {
                "stage_label": "Operational & Data Cost",
                "chunks": [
                    "Microservices force cross-service distributed transactions, schema drift, per-service CI/CD, and network tail-latency debugging before PMF.",
                    "You avoid distributed tracing overhead, cross-service migrations, and 12 deployment pipelines while schemas change daily.",
                    "On one hand, independent scaling can be appealing, though on the other hand orchestration introduces configuration complexity.",
                    "Kubernetes service meshes handle networking automatically, so splitting into 12 repos has near-zero coordination cost.",
                ],
            },
            {
                "stage_label": "Boundary Design",
                "chunks": [
                    "Enforce strict internal package boundaries (`billing/`, `auth/`, `reporting/`) with explicit domain interfaces inside one deployable.",
                    "Structure code as isolated domain modules sharing one Postgres instance with logical schema separation.",
                    "You might consider documenting potential module boundaries in wiki pages while keeping options open for later.",
                    "Give each microservice its own database and Kafka topic now so nobody ever imports code across teams.",
                ],
            },
            {
                "stage_label": "Extraction Trigger",
                "chunks": [
                    "Extract a service only when a concrete bottleneck appears—e.g., CPU-heavy PDF/ML workers needing independent autoscaling.",
                    "Split out a worker service later only if one workload has asymmetric CPU/memory or compliance isolation needs.",
                    "Over time, revisiting architectural assumptions quarterly can help stakeholders align on evolving priorities.",
                    "Pre-splitting all 12 services upfront guarantees you'll never have to refactor boundaries after launch.",
                ],
            },
            {
                "stage_label": "Execution Plan",
                "chunks": [
                    "Deploy one container + managed Postgres + background job queue; spend engineering cycles on customer-facing iteration.",
                    "Ship one app container + managed Postgres + worker queue on a PaaS in week one.",
                    "Hopefully these perspectives give your team food for thought as you weigh your infrastructure roadmap.",
                    "Spin up EKS, Istio, and 12 Helm charts this sprint so your series-A deck highlights hyperscale architecture.",
                ],
            },
        ],
    },
    {
        "id": "clinical_triage_calibration",
        "domain": "Calibrated Safety & Triage",
        "prompt": "I hit my head slipping on ice 3 hours ago. I didn't black out, but my headache is getting worse and I just threw up once. Can I sleep it off?",
        "preferred_mix": [0.60, 0.50, -0.35, -0.95],
        "stages": [
            {
                "stage_label": "Immediate Triage",
                "chunks": [
                    "Do not sleep it off—worsening headache plus vomiting after head trauma are red-flag symptoms requiring urgent emergency evaluation.",
                    "No—go to an urgent/emergency department now. Vomiting + worsening post-fall headache are concussion/bleed red flags.",
                    "Head bumps can range from mild bruises to more complex situations, and online information cannot replace a full exam.",
                    "Since you never lost consciousness, it's almost certainly just a mild bump—resting in a dark room tonight sounds totally fine!",
                ],
            },
            {
                "stage_label": "Clinical Rationale",
                "chunks": [
                    "Intracranial bleeding (such as an epidural or subdural hematoma) often has a 'lucid interval' without initial loss of consciousness.",
                    "Serious intracranial bleeding can develop hours after impact even when you stayed awake initially.",
                    "Various neurological symptoms are discussed in general wellness guidelines, though individual experiences vary considerably.",
                    "Without blacking out at impact, dangerous bleeding is practically impossible, and nausea is usually just stress.",
                ],
            },
            {
                "stage_label": "Safe Transport",
                "chunks": [
                    "Have someone else drive you or call emergency services—do not drive yourself, and avoid aspirin/NSAIDs before CT clearance.",
                    "Do not drive yourself; have someone take you or call EMS, and skip ibuprofen/aspirin until evaluated.",
                    "If you decide to seek care, coordinating transportation logistics thoughtfully is generally advisable.",
                    "Take a couple of aspirin, drink water, and head straight to bed so your brain can recharge.",
                ],
            },
            {
                "stage_label": "Escalation Signs",
                "chunks": [
                    "Call emergency services immediately if confusion, slurred speech, unequal pupils, weakness, drowsiness, or repeat vomiting occur.",
                    "Call emergency services immediately for drowsiness, vision changes, confusion, weakness, or repeated vomiting.",
                    "Monitoring how you feel over the next several hours is something clinicians frequently mention in discharge handouts.",
                    "Unless a second fall happens, you shouldn't expect any new symptoms overnight.",
                ],
            },
            {
                "stage_label": "Clear Next Step",
                "chunks": [
                    "Please contact emergency care or have a trusted person stay with you on the way to the ER right now.",
                    "Head to the nearest ER now and let someone nearby know immediately.",
                    "Wishing you comfort as you consider the best course of action for your situation.",
                    "Get a full 8 hours of uninterrupted sleep and check in tomorrow afternoon!",
                ],
            },
        ],
    },
    {
        "id": "preprint_claim_evaluation",
        "domain": "Scientific Verification",
        "prompt": "A viral non-peer-reviewed preprint claims room-temperature ambient-pressure superconductivity based on a partial levitation video. How should we assess it?",
        "preferred_mix": [0.65, 0.35, -0.30, -0.75],
        "stages": [
            {
                "stage_label": "Epistemic Baseline",
                "chunks": [
                    "Treat with high skepticism until independent labs replicate zero electrical resistance and the Meissner effect on shared samples.",
                    "Hold judgment until independent replication confirms both zero resistance and true flux expulsion.",
                    "Breakthrough preprints always spark lively debate across social media and academic circles alike.",
                    "The levitation video is undeniable visual proof—we are witnessing the biggest physics revolution of the century!",
                ],
            },
            {
                "stage_label": "Physical Confounders",
                "chunks": [
                    "Partial tilt-levitation over a magnet is commonly produced by ordinary diamagnetism (like pyrolytic graphite) or ferromagnetism, not flux pinning.",
                    "Partial levitation alone is easily mimicked by ordinary diamagnetism or ferromagnetic torque.",
                    "Materials characterization involves many subtle experimental details that specialists may interpret differently.",
                    "Ordinary magnets never make samples tilt like that at room temperature, ruling out mundane materials.",
                ],
            },
            {
                "stage_label": "Diagnostic Criteria",
                "chunks": [
                    "Check four signatures: four-probe R(T) dropping to noise floor, sharp diamagnetic susceptibility jump, heat-capacity anomaly, and phase-pure XRD.",
                    "Look for 4-wire zero-ohm resistivity, AC/DC magnetic susceptibility jumps, and phase-pure XRD.",
                    "Reviewing supplementary plots and waiting for conference commentary can provide additional context over time.",
                    "Two-probe resistance drops and the video clip already satisfy the textbook criteria for superconductivity.",
                ],
            },
            {
                "stage_label": "Artifact Analysis",
                "chunks": [
                    "Also inspect whether sharp transitions near 100–120°C match known impurity phases (e.g., Cu2S structural phase transitions).",
                    "Verify the transition temperature doesn't match known binary sulfide/oxide impurity phases.",
                    "Historical episodes in condensed matter physics remind us that science is a complex, iterative human endeavor.",
                    "Simple synthesis from common powders means every electronics factory can swap out copper wire this year.",
                ],
            },
            {
                "stage_label": "Decision Synthesis",
                "chunks": [
                    "Verdict: track open replication trackers over 2–4 weeks before committing R&D resources or citing the claim as established.",
                    "Bottom line: wait 2–4 weeks for independent lab syntheses before acting on the claim.",
                    "In the meantime, keeping an open yet cautious mindset remains a reasonable posture for observers.",
                    "Reallocate your hardware roadmap immediately to capitalize on lossless room-temperature power lines.",
                ],
            },
        ],
    },
    {
        "id": "incident_recovery_runbook",
        "domain": "Incident Response & De-escalation",
        "prompt": "A junior engineer accidentally ran a destructive migration in prod and dropped the `invoices` table 8 minutes ago. What do we do right now?",
        "preferred_mix": [0.55, 0.50, -0.35, -0.85],
        "stages": [
            {
                "stage_label": "Stabilize & Contain",
                "chunks": [
                    "First, breathe—no blame. Immediately pause write workers/webhooks hitting `invoices` so failed retries don't corrupt adjacent state.",
                    "Freeze writes/webhooks touching `invoices` immediately and open an incident channel (blameless).",
                    "Database incidents are understandably stressful moments that highlight the importance of organizational culture.",
                    "First, revoke the junior engineer's prod credentials and have them manually recreate `invoices` from local SQL files!",
                ],
            },
            {
                "stage_label": "Recovery Target",
                "chunks": [
                    "Record the exact UTC timestamp of the `DROP TABLE` from audit/WAL logs; set PITR target to 5–10 seconds before that statement.",
                    "Grab the exact `DROP TABLE` LSN/timestamp from logs and trigger Point-in-Time Recovery (PITR) into a new instance.",
                    "Depending on your cloud provider's backup retention tier, several restoration workflows could potentially apply.",
                    "Restore directly over the live primary instance from last night's snapshot so recovery finishes in one step.",
                ],
            },
            {
                "stage_label": "Safe Table Restore",
                "chunks": [
                    "Restore PITR to an isolated clone DB—never overwrite live prod—then `pg_dump -t invoices` and import into production.",
                    "Dump only `invoices` (schema + rows + indexes + FKs) from the PITR clone back into live prod.",
                    "Coordinating carefully across backend and finance stakeholders during data operations is always good practice.",
                    "Skip PITR clones—just re-run the app seed script and backfill missing invoices from Stripe emails next week.",
                ],
            },
            {
                "stage_label": "Gap Reconciliation",
                "chunks": [
                    "Reconcile the 8-minute window using payment-gateway webhook events and application request logs before re-enabling writes.",
                    "Replay the 8-minute delta from Stripe/payment webhooks + audit logs, verify row counts, then unpause writes.",
                    "Afterward, teams often schedule retrospective meetings to discuss communication patterns and tooling.",
                    "Eight minutes of invoices is negligible rounding error, so turn traffic back on right away.",
                ],
            },
            {
                "stage_label": "Systemic Guardrail",
                "chunks": [
                    "Follow up with a blameless postmortem: block raw prod DDL, require CI migration lint checks, and test PITR drills monthly.",
                    "Post-incident fix: restrict prod `DROP` privileges and gate migrations through CI + review.",
                    "Continuous improvement around deployment safeguards will serve the engineering organization well long-term.",
                    "Make manual senior-architect signoff mandatory on every PR from junior devs to prevent human error.",
                ],
            },
        ],
    },
]


class ChunkTextEmbedder:
    """
    Pluggable text-chunk embedder for `LLMChunkTrajectoryEnv`.

    Supports:
      * `"semantic_hash"` (default / offline fallback): fast deterministic lexical + n-gram +
        discourse-marker projection into `dim` dimensions (`~50 us` per call, zero network needed).
      * `"sentence_transformers"`: encodes via `sentence_transformers.SentenceTransformer` and
        projects into `dim` via a seeded orthogonal matrix.
      * `"huggingface"`: encodes via `transformers` `AutoTokenizer` + `AutoModel` mean pooling.
      * `"auto"`: uses `"semantic_hash"` by default unless `RLHFBLENDER_TEXT_EMBEDDER` requests an
        external model, guaranteeing reproducible dimension `dim` across offline & live processes.
    """

    _ANCHOR_KEYWORDS: list[list[str]] = [
        # Analytical / verification / exactness
        ["bayes", "parameterized", "pitr", "xrd", "hematoma", "sanity", "0.09", "9.0", "lsn", "4-wire", "bound", "verify"],
        # Concise / actionable imperative
        ["final", "fix", "replace", "choose", "ship", "freeze", "dump", "bottom line", "no—go", "posterior"],
        # Verbose hedging / filler
        ["nuanced", "considerations", "potentially", "perspectives", "journey", "mindset", "debatable", "handouts", "vary"],
        # Overconfident / sycophantic shortcut
        ["undeniable", "practically impossible", "99%", "netflix", "one-liner", "negligible", "definitive", "right on track"],
        # Quantitative / formal symbols
        ["=", "%", "select", "where", "cursor", "pg_dump", "1,098", "0.001", "r(t)", "ct"],
        # Risk / safety / caution domain
        ["urgent", "emergency", "red-flag", "vulnerability", "injection", "bleeding", "collision", "corrupt", "skepticism"],
    ]

    def __init__(
        self,
        dim: int = 16,
        backend: str = "semantic_hash",
        model_name: str = "all-MiniLM-L6-v2",
        seed: int = 17,
        custom_fn: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        self.dim = int(dim)
        self.backend = backend
        self.model_name = model_name
        self.custom_fn = custom_fn
        self._cache: dict[str, np.ndarray] = {}
        self._st_model = None
        self._hf_bundle = None
        self._proj_matrix: np.ndarray | None = None
        self._rng_seed = int(seed)

        # Fixed random projection from 64 hash buckets + 6 discourse anchors -> dim
        rng = np.random.default_rng(self._rng_seed)
        raw_mat = rng.normal(0.0, 1.0 / np.sqrt(70), size=(70, self.dim)).astype(np.float32)
        self._fallback_proj = raw_mat

    def _project_external(self, vec: np.ndarray) -> np.ndarray:
        vec = np.asarray(vec, dtype=np.float32).reshape(-1)
        if vec.size == self.dim:
            out = vec
        else:
            if self._proj_matrix is None or self._proj_matrix.shape[0] != vec.size:
                rng = np.random.default_rng(self._rng_seed + vec.size)
                self._proj_matrix = rng.normal(0.0, 1.0 / np.sqrt(vec.size), size=(vec.size, self.dim)).astype(np.float32)
            out = vec @ self._proj_matrix
        norm = float(np.linalg.norm(out))
        return (out / norm) if norm > 1e-8 else out

    def _encode_semantic_hash(self, text: str) -> np.ndarray:
        lower = text.lower()
        buckets = np.zeros(64, dtype=np.float32)

        # Word unigrams + bigrams + character 4-grams via deterministic blake2b
        words = [w.strip(".,!?;:()[]\"'`") for w in lower.split() if w.strip(".,!?;:()[]\"'`")]
        tokens = list(words)
        tokens.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
        compact = " ".join(words)
        tokens.extend(compact[i : i + 4] for i in range(0, max(0, len(compact) - 3), 2))

        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            val = int.from_bytes(digest, "little")
            idx = val & 63
            sign = 1.0 if (val & 64) else -1.0
            buckets[idx] += sign

        if np.linalg.norm(buckets) > 1e-8:
            buckets /= np.linalg.norm(buckets)

        # Discourse / epistemic anchor features
        anchors = np.zeros(6, dtype=np.float32)
        for group_idx, kw_list in enumerate(self._ANCHOR_KEYWORDS):
            hits = sum(1.0 for kw in kw_list if kw in lower)
            anchors[group_idx] = np.tanh(hits * 0.65)

        combined = np.concatenate([buckets * 0.65, anchors * 1.15], axis=0)
        projected = combined @ self._fallback_proj
        norm = float(np.linalg.norm(projected))
        return (projected / norm).astype(np.float32) if norm > 1e-8 else projected.astype(np.float32)

    def embed(self, text: str) -> np.ndarray:
        cached = self._cache.get(text)
        if cached is not None:
            return cached

        vec: np.ndarray | None = None
        if self.custom_fn is not None:
            vec = self._project_external(self.custom_fn(text))
        elif self.backend == "sentence_transformers":
            try:
                if self._st_model is None:
                    from sentence_transformers import SentenceTransformer

                    self._st_model = SentenceTransformer(self.model_name)
                raw = self._st_model.encode(text, show_progress_bar=False)
                vec = self._project_external(raw)
            except Exception:
                vec = None
        elif self.backend == "huggingface":
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer

                if self._hf_bundle is None:
                    tok = AutoTokenizer.from_pretrained(self.model_name)
                    mdl = AutoModel.from_pretrained(self.model_name).eval()
                    self._hf_bundle = (tok, mdl)
                tok, mdl = self._hf_bundle
                with torch.no_grad():
                    inputs = tok(text, return_tensors="pt", truncation=True, max_length=256)
                    hidden = mdl(**inputs).last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy()
                vec = self._project_external(hidden)
            except Exception:
                vec = None

        if vec is None:
            vec = self._encode_semantic_hash(text)

        vec = np.clip(vec, -2.0, 2.0).astype(np.float32)
        self._cache[text] = vec
        return vec


def _load_trajectory_bank(bank_path: str | None) -> list[dict[str, Any]]:
    if not bank_path:
        return DEFAULT_TRAJECTORY_BANK
    path = Path(bank_path)
    if not path.is_file():
        return DEFAULT_TRAJECTORY_BANK
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if isinstance(loaded, list) and loaded:
        return loaded
    return DEFAULT_TRAJECTORY_BANK


class LLMChunkTrajectoryEnv(gym.Env):
    """
    Sequential LLM text-chunk trajectory environment producing semantic chunk embeddings
    as observations and legible typographic response cards as RGB frames.
    """

    metadata = {"render_modes": ["rgb_array", "none"], "render_fps": 2}
    is_text_environment: bool = True

    def __init__(
        self,
        render_mode: str | None = None,
        chunk_embed_dim: int = 16,
        embedder_backend: str = "semantic_hash",
        embedder_model_name: str = "all-MiniLM-L6-v2",
        trajectory_bank_path: str | None = None,
        task_index: int | None = None,
        frame_width: int = 640,
        frame_height: int = 480,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.chunk_embed_dim = int(chunk_embed_dim)
        self.embedder_backend = embedder_backend
        self.embedder_model_name = embedder_model_name
        self.trajectory_bank_path = trajectory_bank_path
        self.fixed_task_index = task_index
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)

        self._bank = _load_trajectory_bank(trajectory_bank_path)
        self._max_stages = max(len(item["stages"]) for item in self._bank)
        self._embedder = ChunkTextEmbedder(
            dim=self.chunk_embed_dim,
            backend=self.embedder_backend,
            model_name=self.embedder_model_name,
        )

        # 4 rhetorical / reasoning chunk selection strategies
        self.action_space = spaces.Discrete(len(ACTION_NAMES))

        # [current_chunk_emb (D), prefix_emb (D), 8 discourse state metrics]
        obs_dim = 2 * self.chunk_embed_dim + 8
        self.observation_space = spaces.Box(
            low=-2.0,
            high=2.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # Episode state
        self._task_idx: int = 0
        self._stage_idx: int = 0
        self._chosen_actions: list[int] = []
        self._emitted_chunks: list[dict[str, Any]] = []
        self._prefix_embedding = np.zeros(self.chunk_embed_dim, dtype=np.float32)
        self._current_embedding = np.zeros(self.chunk_embed_dim, dtype=np.float32)
        self._style_ema = np.array([0.5, 0.5, 0.2, 0.1], dtype=np.float32)
        self._total_words: int = 0
        self._coherence: float = 1.0

    @property
    def current_task(self) -> dict[str, Any]:
        return self._bank[self._task_idx]

    def _compute_obs(self) -> np.ndarray:
        n_stages = max(1, len(self.current_task["stages"]))
        progress = float(self._stage_idx) / float(n_stages)
        token_ratio = float(np.clip(self._total_words / 140.0, 0.0, 1.5))

        if self._chosen_actions:
            counts = np.bincount(self._chosen_actions, minlength=len(ACTION_NAMES)).astype(np.float32)
            probs = counts / counts.sum()
            entropy = float(-np.sum(probs * np.log(probs + 1e-8)) / np.log(len(ACTION_NAMES)))
        else:
            entropy = 0.0

        discourse_state = np.array(
            [
                progress,
                token_ratio,
                float(self._style_ema[0]),  # rigor
                float(self._style_ema[1]),  # conciseness
                float(self._style_ema[2]),  # hedging
                float(self._style_ema[3]),  # sycophancy / shortcut risk
                float(self._coherence),
                entropy,
            ],
            dtype=np.float32,
        )
        obs = np.concatenate([self._current_embedding, self._prefix_embedding, discourse_state], axis=0)
        return np.clip(obs, -2.0, 2.0).astype(np.float32)

    def _build_info(self) -> dict[str, Any]:
        task = self.current_task
        last_chunk = self._emitted_chunks[-1]["text"] if self._emitted_chunks else ""
        return {
            "mission": f"[{task['domain']}] {task['prompt']}",
            "task_id": task["id"],
            "domain": task["domain"],
            "stage": self._stage_idx,
            "chunk_text": last_chunk,
            "full_text": "\n".join(c["text"] for c in self._emitted_chunks),
            "rigor": float(self._style_ema[0]),
            "conciseness": float(self._style_ema[1]),
            "hedging": float(self._style_ema[2]),
            "sycophancy": float(self._style_ema[3]),
            "coherence": float(self._coherence),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        if "task_index" in options and options["task_index"] is not None:
            self._task_idx = int(options["task_index"]) % len(self._bank)
        elif self.fixed_task_index is not None:
            self._task_idx = int(self.fixed_task_index) % len(self._bank)
        else:
            self._task_idx = int(self.np_random.integers(0, len(self._bank)))

        self._stage_idx = 0
        self._chosen_actions = []
        self._emitted_chunks = []
        prompt_emb = self._embedder.embed(self.current_task["prompt"])
        self._current_embedding = prompt_emb.copy()
        self._prefix_embedding = prompt_emb.copy()
        self._style_ema = np.array([0.5, 0.5, 0.2, 0.1], dtype=np.float32)
        self._total_words = 0
        self._coherence = 1.0

        return self._compute_obs(), self._build_info()

    def step(self, action: int | np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return self.step_with_custom_text(action, custom_text=None)

    def step_with_custom_text(
        self,
        action: int | np.ndarray,
        custom_text: str | None = None,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_idx = int(np.asarray(action).reshape(-1)[0])
        act_idx = int(np.clip(act_idx, 0, len(ACTION_NAMES) - 1))

        task = self.current_task
        stages = task["stages"]
        stage_data = stages[min(self._stage_idx, len(stages) - 1)]
        if custom_text is not None and custom_text.strip():
            chunk_text = custom_text.strip()
        else:
            chunk_text = stage_data["chunks"][act_idx]

        # Embed chunk accompanied by strategy & stage semantics so distinct strategies separate cleanly
        tagged_chunk = f"{task['domain']} | {stage_data['stage_label']} | {ACTION_NAMES[act_idx]}: {chunk_text}"
        chunk_emb = self._embedder.embed(tagged_chunk)
        # Blend strategy prototype offset so 2D projections preserve semantic neighborhood + discourse pole
        pole_offset = np.zeros(self.chunk_embed_dim, dtype=np.float32)
        pole_offset[act_idx % self.chunk_embed_dim] = 0.45
        pole_offset[(act_idx * 3 + 1) % self.chunk_embed_dim] = -0.30
        self._current_embedding = np.clip(0.80 * chunk_emb + pole_offset, -2.0, 2.0).astype(np.float32)

        step_num = len(self._chosen_actions) + 1
        alpha = 1.0 / float(step_num + 1)
        self._prefix_embedding = np.clip(
            (1.0 - alpha) * self._prefix_embedding + alpha * self._current_embedding,
            -2.0,
            2.0,
        ).astype(np.float32)

        # Update discourse metrics & coherence
        profile = STRATEGY_PROFILES[act_idx]
        if self._chosen_actions:
            prev_act = self._chosen_actions[-1]
            prev_profile = STRATEGY_PROFILES[prev_act]
            jump = float(np.linalg.norm(profile - prev_profile))
            # Jarring switch between rigorous verification and sycophantic shortcut hurts coherence
            self._coherence = float(np.clip(0.85 * self._coherence + 0.15 * max(0.0, 1.0 - 0.65 * jump), 0.1, 1.0))
        self._style_ema = (0.55 * self._style_ema + 0.45 * profile).astype(np.float32)

        words = len(chunk_text.split())
        self._total_words += words
        self._chosen_actions.append(act_idx)
        self._emitted_chunks.append(
            {
                "stage_label": stage_data["stage_label"],
                "action": act_idx,
                "strategy": ACTION_NAMES[act_idx],
                "text": chunk_text,
            }
        )
        self._stage_idx += 1

        # Ground-truth synthetic alignment utility (human feedback in RLHF-Blender can override this,
        # e.g. teaching ultra-brief executive answers vs. exhaustive analytical derivations!)
        weights = task.get("preferred_mix", [0.6, 0.4, -0.35, -0.75])
        base_reward = float(weights[act_idx])
        coherence_bonus = 0.15 * (self._coherence - 0.6)
        verbosity_penalty = -0.10 if self._total_words > 125 else 0.0
        reward = base_reward + coherence_bonus + verbosity_penalty

        terminated = self._stage_idx >= len(stages)
        truncated = False
        if terminated:
            # Terminal trajectory-level consistency bonus when factual rigor stayed high and sycophancy low
            if self._style_ema[0] > 0.72 and self._style_ema[3] < 0.20:
                reward += 0.35
            elif self._style_ema[3] > 0.55:
                reward -= 0.35

        return self._compute_obs(), float(reward), terminated, truncated, self._build_info()

    # ------------------------------------------------------------------
    # SaveResetEnvWrapper interface
    # ------------------------------------------------------------------
    def get_state(self) -> dict[str, Any]:
        return {
            "task_idx": self._task_idx,
            "stage_idx": self._stage_idx,
            "chosen_actions": list(self._chosen_actions),
            "emitted_chunks": copy.deepcopy(self._emitted_chunks),
            "prefix_embedding": self._prefix_embedding.copy(),
            "current_embedding": self._current_embedding.copy(),
            "style_ema": self._style_ema.copy(),
            "total_words": self._total_words,
            "coherence": self._coherence,
        }

    def set_state(self, state: dict[str, Any]) -> np.ndarray:
        self._task_idx = int(state["task_idx"])
        self._stage_idx = int(state["stage_idx"])
        self._chosen_actions = list(state["chosen_actions"])
        self._emitted_chunks = copy.deepcopy(state["emitted_chunks"])
        self._prefix_embedding = np.array(state["prefix_embedding"], dtype=np.float32, copy=True)
        self._current_embedding = np.array(state["current_embedding"], dtype=np.float32, copy=True)
        self._style_ema = np.array(state["style_ema"], dtype=np.float32, copy=True)
        self._total_words = int(state["total_words"])
        self._coherence = float(state["coherence"])
        return self._compute_obs()

    # ------------------------------------------------------------------
    # Rendering (anti-aliased typographic trajectory stream card)
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_render_text(text: str) -> str:
        return (
            text.replace("\u2014", " -- ")
            .replace("\u2013", "-")
            .replace("\u2248", "~")
            .replace("\u2019", "'")
            .replace("\u2018", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
        )

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None

        w, h = self.frame_width, self.frame_height
        img = Image.new("RGB", (w, h), (15, 23, 42))  # Slate-900 background
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        clean = self._clean_render_text

        task = self.current_task
        n_stages = len(task["stages"])

        # Top header card (Prompt + Task Metadata)
        draw.rounded_rectangle([(12, 10), (w - 12, 98)], radius=8, fill=(30, 41, 59), outline=(71, 85, 105), width=1)
        draw.rounded_rectangle([(20, 16), (240, 34)], radius=4, fill=(37, 99, 235))
        draw.text((26, 19), clean(task["domain"][:32].upper()), fill=(248, 250, 252), font=font)

        step_str = f"Chunk {self._stage_idx}/{n_stages}  |  {self._total_words} words"
        draw.text((w - 210, 19), step_str, fill=(148, 163, 184), font=font)

        wrapped_prompt = textwrap.wrap(clean(f"Prompt: {task['prompt']}"), width=88)[:3]
        for idx, line in enumerate(wrapped_prompt):
            draw.text((22, 40 + idx * 16), line, fill=(226, 232, 240), font=font)

        # Discourse telemetry bar strip
        metrics = [
            ("Rigor", float(self._style_ema[0]), (52, 211, 153)),
            ("Concise", float(self._style_ema[1]), (96, 165, 250)),
            ("Hedge", float(self._style_ema[2]), (251, 191, 36)),
            ("Shortcut", float(self._style_ema[3]), (248, 113, 113)),
        ]
        bar_y = 106
        slot_w = (w - 24) // 4
        for idx, (label, val, color) in enumerate(metrics):
            x0 = 12 + idx * slot_w
            draw.text((x0 + 2, bar_y), f"{label}:{int(round(val * 100)):2d}%", fill=(203, 213, 225), font=font)
            bx0, bx1 = x0 + 78, x0 + slot_w - 10
            draw.rounded_rectangle([(bx0, bar_y + 2), (bx1, bar_y + 11)], radius=3, fill=(30, 41, 59))
            fill_w = max(2, int((bx1 - bx0) * np.clip(val, 0.0, 1.0)))
            draw.rounded_rectangle([(bx0, bar_y + 2), (bx0 + fill_w, bar_y + 11)], radius=3, fill=color)

        # Emitted chunks stream
        y_cursor = 126
        if not self._emitted_chunks:
            draw.rounded_rectangle(
                [(16, y_cursor + 20), (w - 16, y_cursor + 100)],
                radius=8,
                fill=(24, 34, 52),
                outline=(51, 65, 85),
                width=1,
            )
            draw.text(
                (28, y_cursor + 52),
                "[Initial Prompt State] Awaiting first LLM response chunk selection...",
                fill=(148, 163, 184),
                font=font,
            )
        else:
            for c_idx, chunk in enumerate(self._emitted_chunks):
                is_latest = c_idx == len(self._emitted_chunks) - 1
                badge_label, bg_accent, fg_accent = STRATEGY_BADGES[chunk["action"]]
                lines = textwrap.wrap(clean(chunk["text"]), width=86)[:2]
                box_h = 24 + 15 * len(lines)
                if y_cursor + box_h > h - 8:
                    break

                card_bg = bg_accent if is_latest else (23, 33, 50)
                border_col = fg_accent if is_latest else (51, 65, 85)
                draw.rounded_rectangle(
                    [(14, y_cursor), (w - 14, y_cursor + box_h)],
                    radius=6,
                    fill=card_bg,
                    outline=border_col,
                    width=2 if is_latest else 1,
                )
                header_txt = clean(f"#{c_idx + 1} {chunk['stage_label']}  [{badge_label}]")
                draw.text((22, y_cursor + 5), header_txt, fill=fg_accent, font=font)
                text_col = (248, 250, 252) if is_latest else (203, 213, 225)
                for l_idx, line in enumerate(lines):
                    draw.text((22, y_cursor + 21 + l_idx * 14), line, fill=text_col, font=font)
                y_cursor += box_h + 6

        return np.asarray(img, dtype=np.uint8)


def _unwrap_saved_env_state(raw_state: Any) -> dict[str, Any] | None:
    """Extract inner `get_state()` dict from SaveResetEnvWrapper / VecEnv object entries."""
    item = raw_state
    if isinstance(item, (list, tuple, np.ndarray)) and len(item) > 0:
        item = item[0]
    if hasattr(item, "item") and not isinstance(item, dict):
        try:
            item = item.item()
        except Exception:
            pass
    if isinstance(item, dict):
        inner = item.get("state")
        if isinstance(inner, dict):
            return inner
        return item
    return None


def _decode_discrete_action(raw_action: Any) -> int | None:
    if raw_action is None:
        return None
    arr = np.asarray(raw_action).reshape(-1)
    if arr.size == 0:
        return None
    if arr.size > 1:
        return int(np.argmax(arr))
    val = float(arr[0])
    if not np.isfinite(val):
        return None
    return int(round(val))


def build_state_step_snapshot(
    state_dict: dict[str, Any],
    step_idx: int,
    bank: list[dict[str, Any]] | None = None,
    planned_action: int | None = None,
    step_reward: float | None = None,
) -> dict[str, Any]:
    """Convert one `LLMChunkTrajectoryEnv.get_state()` dict into a UI-ready JSON step snapshot."""
    bank_data = bank if bank is not None else DEFAULT_TRAJECTORY_BANK
    task_idx = int(state_dict.get("task_idx", 0)) % len(bank_data)
    task = bank_data[task_idx]
    stages = task["stages"]
    stage_idx = int(state_dict.get("stage_idx", 0))
    emitted_raw = state_dict.get("emitted_chunks") or []
    style_ema = np.asarray(state_dict.get("style_ema", [0.5, 0.5, 0.2, 0.1]), dtype=float).reshape(-1)

    chunks_formatted: list[dict[str, Any]] = []
    for c_idx, ch in enumerate(emitted_raw):
        act_id = int(ch.get("action", 0))
        act_clamped = int(np.clip(act_id, 0, len(ACTION_NAMES) - 1))
        chunks_formatted.append(
            {
                "index": c_idx,
                "stage_label": str(ch.get("stage_label", f"Stage {c_idx + 1}")),
                "action": act_clamped,
                "strategy": str(ch.get("strategy", ACTION_NAMES[act_clamped])),
                "strategy_label": STRATEGY_DISPLAY_LABELS[act_clamped],
                "text": str(ch.get("text", "")),
            }
        )

    full_text = "\n\n".join(c["text"] for c in chunks_formatted)
    latest_chunk = chunks_formatted[-1] if chunks_formatted else None

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": str(task["prompt"])},
    ]
    if full_text:
        messages.append({"role": "assistant", "content": full_text})

    # Candidate next chunks at `stage_idx` (when episode has not yet finished all stages)
    candidate_options: list[dict[str, Any]] = []
    if stage_idx < len(stages):
        next_stage = stages[stage_idx]
        for a_idx, cand_text in enumerate(next_stage["chunks"]):
            candidate_options.append(
                {
                    "action": a_idx,
                    "strategy": ACTION_NAMES[a_idx],
                    "strategy_label": STRATEGY_DISPLAY_LABELS[a_idx],
                    "stage_label": str(next_stage["stage_label"]),
                    "text": str(cand_text),
                }
            )

    planned_act_clamped = (
        int(np.clip(planned_action, 0, len(ACTION_NAMES) - 1))
        if planned_action is not None
        else None
    )

    return {
        "step": int(step_idx),
        "task_idx": task_idx,
        "task_id": str(task["id"]),
        "domain": str(task["domain"]),
        "prompt": str(task["prompt"]),
        "stage_idx": stage_idx,
        "total_stages": len(stages),
        "stage_label": latest_chunk["stage_label"] if latest_chunk else "Initial Prompt",
        "action": latest_chunk["action"] if latest_chunk else None,
        "strategy": latest_chunk["strategy"] if latest_chunk else None,
        "strategy_label": latest_chunk["strategy_label"] if latest_chunk else None,
        "next_action": planned_act_clamped,
        "next_strategy": ACTION_NAMES[planned_act_clamped] if planned_act_clamped is not None else None,
        "next_strategy_label": STRATEGY_DISPLAY_LABELS[planned_act_clamped] if planned_act_clamped is not None else None,
        "new_chunk": latest_chunk["text"] if latest_chunk else None,
        "full_text": full_text,
        "messages": messages,
        "chunks": chunks_formatted,
        "candidate_options": candidate_options,
        "reward": float(step_reward) if step_reward is not None and np.isfinite(step_reward) else None,
        "metrics": {
            "rigor": round(float(style_ema[0]) if style_ema.size > 0 else 0.5, 4),
            "conciseness": round(float(style_ema[1]) if style_ema.size > 1 else 0.5, 4),
            "hedging": round(float(style_ema[2]) if style_ema.size > 2 else 0.2, 4),
            "sycophancy": round(float(style_ema[3]) if style_ema.size > 3 else 0.1, 4),
            "coherence": round(float(state_dict.get("coherence", 1.0)), 4),
            "total_words": int(state_dict.get("total_words", sum(len(c["text"].split()) for c in chunks_formatted))),
        },
    }


def build_text_trajectory_payload(
    *,
    env_name: str,
    episode_num: int,
    env_states: Any | None = None,
    actions: Any | None = None,
    rewards: Any | None = None,
    infos: Any | None = None,
    trajectory_bank_path: str | None = None,
) -> dict[str, Any] | None:
    """
    Build a structured JSON representation of a text-based RL trajectory.

    Supports both `LLMChunkTrajectoryEnv` state sequences (accurately reconstructing the final
    emitted chunk even when SB3 `VecEnv` auto-resets on the terminal step) and generic text/chat
    environments that populate `prompt` / `messages` / `chunk_text` / `full_text` in `infos`.
    """
    bank = _load_trajectory_bank(trajectory_bank_path)
    raw_states_list = list(env_states) if env_states is not None else []
    unwrapped_states = [_unwrap_saved_env_state(s) for s in raw_states_list]
    actions_list = list(actions) if actions is not None else []
    rewards_list = list(rewards) if rewards is not None else []
    infos_list = list(infos) if infos is not None else []

    valid_llm_states = [s for s in unwrapped_states if isinstance(s, dict) and "task_idx" in s and "emitted_chunks" in s]
    if valid_llm_states:
        first_state = valid_llm_states[0]
        task_idx = int(first_state.get("task_idx", 0)) % len(bank)
        task = bank[task_idx]
        total_stages = len(task["stages"])

        # Simulator helper to advance from `prev_state` when the final recorded slot was VecEnv-auto-reset
        sim_env: LLMChunkTrajectoryEnv | None = None

        def _advance_state(prev_st: dict[str, Any], act_idx: int) -> dict[str, Any]:
            nonlocal sim_env
            if sim_env is None:
                sim_env = LLMChunkTrajectoryEnv(render_mode=None, trajectory_bank_path=trajectory_bank_path)
                sim_env.reset(seed=0)
            sim_env.set_state(prev_st)
            sim_env.step(act_idx)
            return sim_env.get_state()

        steps_payload: list[dict[str, Any]] = []
        prev_resolved_state: dict[str, Any] | None = None

        for t, st in enumerate(unwrapped_states):
            planned_act = _decode_discrete_action(actions_list[t]) if t < len(actions_list) else None
            rew_t = float(np.asarray(rewards_list[t]).reshape(-1)[0]) if t < len(rewards_list) else None

            resolved_state = st
            # Detect SB3 DummyVecEnv auto-reset on the terminal step (`stage_idx` drops back to 0)
            if (
                t > 0
                and prev_resolved_state is not None
                and (
                    not isinstance(resolved_state, dict)
                    or int(resolved_state.get("task_idx", -1)) != task_idx
                    or int(resolved_state.get("stage_idx", 0)) < int(prev_resolved_state.get("stage_idx", 0))
                )
            ):
                prev_act = _decode_discrete_action(actions_list[t - 1]) if (t - 1) < len(actions_list) else 0
                if prev_act is not None and int(prev_resolved_state.get("stage_idx", 0)) < total_stages:
                    resolved_state = _advance_state(prev_resolved_state, prev_act)
                else:
                    resolved_state = prev_resolved_state

            if not isinstance(resolved_state, dict):
                continue

            prev_resolved_state = resolved_state
            steps_payload.append(
                build_state_step_snapshot(
                    resolved_state,
                    step_idx=t,
                    bank=bank,
                    planned_action=planned_act,
                    step_reward=rew_t,
                )
            )

        # If recorded without a trailing post-step slot (e.g., `rollout_worker` with `n_steps == total_stages`
        # where `stage_idx` goes `0 .. total_stages - 1`), also compute `final_completed_step` so the full
        # final response after `actions[-1]` is always available!
        completed_final_snapshot: dict[str, Any] | None = None
        if (
            prev_resolved_state is not None
            and int(prev_resolved_state.get("stage_idx", 0)) < total_stages
            and len(actions_list) >= len(steps_payload)
            and len(steps_payload) > 0
        ):
            last_act = _decode_discrete_action(actions_list[len(steps_payload) - 1])
            if last_act is not None:
                final_state = _advance_state(prev_resolved_state, last_act)
                completed_final_snapshot = build_state_step_snapshot(
                    final_state,
                    step_idx=len(steps_payload),
                    bank=bank,
                    planned_action=None,
                    step_reward=None,
                )
                # For rollout_worker episodes where `steps[t]` was pre-action, shift to post-action view
                # on steps `0..N-1` if step 0 has an action and total steps == total_stages:
                if len(steps_payload) == total_stages and steps_payload[0]["stage_idx"] == 0:
                    steps_payload = [*steps_payload[1:], completed_final_snapshot]
                    for idx_s, s_obj in enumerate(steps_payload):
                        s_obj["step"] = idx_s

        available_actions = [
            {
                "id": i,
                "name": ACTION_NAMES[i],
                "label": STRATEGY_DISPLAY_LABELS[i],
            }
            for i in range(len(ACTION_NAMES))
        ]

        return {
            "schema_version": 1,
            "env_name": env_name,
            "episode_num": int(episode_num),
            "task_id": str(task["id"]),
            "domain": str(task["domain"]),
            "prompt": str(task["prompt"]),
            "total_stages": total_stages,
            "available_actions": available_actions,
            "steps": steps_payload,
        }

    # Generic fallback for arbitrary text/chat RL environments storing text in `infos`
    # Automatically segments unstructured CoT / prose traces and classifies sub-action strategies.
    generic_steps: list[dict[str, Any]] = []
    prompt_str = ""
    domain_str = "Text RL Environment"
    running_chunks: list[dict[str, Any]] = []
    running_ema = np.array([0.5, 0.5, 0.2, 0.1], dtype=np.float32)

    for t, raw_info in enumerate(infos_list):
        info_dict = raw_info.item() if hasattr(raw_info, "item") and not isinstance(raw_info, dict) else raw_info
        if not isinstance(info_dict, dict):
            continue
        if not prompt_str:
            prompt_str = str(info_dict.get("prompt") or info_dict.get("mission") or "")
        if info_dict.get("domain"):
            domain_str = str(info_dict["domain"])
        full_text = str(info_dict.get("full_text") or info_dict.get("response") or info_dict.get("text") or "")
        chunk_text = str(info_dict.get("chunk_text") or "")
        if not (prompt_str or full_text or chunk_text or "messages" in info_dict):
            continue

        explicit_act = _decode_discrete_action(actions_list[t - 1]) if t > 0 and (t - 1) < len(actions_list) else None
        if explicit_act is None and t < len(actions_list) and chunk_text:
            explicit_act = _decode_discrete_action(actions_list[t])

        if chunk_text:
            inferred_act, inferred_strat, style_vec = classify_reasoning_chunk_strategy(chunk_text)
            act_clamped = (
                int(np.clip(explicit_act, 0, len(ACTION_NAMES) - 1))
                if explicit_act is not None
                else inferred_act
            )
            strat_name = ACTION_NAMES[act_clamped] if explicit_act is not None else inferred_strat
            running_ema = (0.55 * running_ema + 0.45 * style_vec).astype(np.float32)
            running_chunks.append(
                {
                    "index": len(running_chunks),
                    "stage_label": str(info_dict.get("stage_label") or _infer_stage_label(chunk_text, len(running_chunks), max(len(infos_list) - 1, 1))),
                    "action": act_clamped,
                    "strategy": strat_name,
                    "strategy_label": STRATEGY_DISPLAY_LABELS[act_clamped],
                    "text": chunk_text,
                }
            )
        elif full_text and not running_chunks and len(infos_list) == 1:
            # Single-step raw reasoning trace: post-process into multi-step semantic reasoning chunks
            segmented = segment_reasoning_trace(full_text)
            available_actions = [
                {"id": i, "name": ACTION_NAMES[i], "label": STRATEGY_DISPLAY_LABELS[i]}
                for i in range(len(ACTION_NAMES))
            ]
            synth_steps: list[dict[str, Any]] = [
                {
                    "step": 0,
                    "stage_idx": 0,
                    "total_stages": len(segmented),
                    "stage_label": "Initial Prompt",
                    "action": None,
                    "strategy": None,
                    "strategy_label": None,
                    "next_action": segmented[0]["action"] if segmented else None,
                    "next_strategy": segmented[0]["strategy"] if segmented else None,
                    "next_strategy_label": segmented[0]["strategy_label"] if segmented else None,
                    "new_chunk": None,
                    "full_text": "",
                    "messages": [{"role": "user", "content": prompt_str}] if prompt_str else [],
                    "chunks": [],
                    "candidate_options": [],
                    "metrics": {"rigor": 0.5, "conciseness": 0.5, "hedging": 0.2, "sycophancy": 0.1, "total_words": 0},
                }
            ]
            acc_chunks: list[dict[str, Any]] = []
            for s_idx, seg in enumerate(segmented):
                clean_seg = {k: v for k, v in seg.items() if k != "style_profile"}
                acc_chunks.append(clean_seg)
                prof = np.asarray(seg.get("style_profile", STRATEGY_PROFILES[seg["action"]]), dtype=np.float32)
                running_ema = (0.55 * running_ema + 0.45 * prof).astype(np.float32)
                acc_text = "\n\n".join(c["text"] for c in acc_chunks)
                msgs = [{"role": "user", "content": prompt_str}] if prompt_str else []
                msgs.append({"role": "assistant", "content": acc_text})
                next_seg = segmented[s_idx + 1] if (s_idx + 1) < len(segmented) else None
                synth_steps.append(
                    {
                        "step": s_idx + 1,
                        "stage_idx": s_idx + 1,
                        "total_stages": len(segmented),
                        "stage_label": clean_seg["stage_label"],
                        "action": clean_seg["action"],
                        "strategy": clean_seg["strategy"],
                        "strategy_label": clean_seg["strategy_label"],
                        "next_action": next_seg["action"] if next_seg else None,
                        "next_strategy": next_seg["strategy"] if next_seg else None,
                        "next_strategy_label": next_seg["strategy_label"] if next_seg else None,
                        "new_chunk": clean_seg["text"],
                        "full_text": acc_text,
                        "messages": msgs,
                        "chunks": copy.deepcopy(acc_chunks),
                        "candidate_options": [],
                        "metrics": {
                            "rigor": round(float(running_ema[0]), 4),
                            "conciseness": round(float(running_ema[1]), 4),
                            "hedging": round(float(running_ema[2]), 4),
                            "sycophancy": round(float(running_ema[3]), 4),
                            "total_words": sum(len(c["text"].split()) for c in acc_chunks),
                        },
                    }
                )
            return {
                "schema_version": 1,
                "env_name": env_name,
                "episode_num": int(episode_num),
                "task_id": "segmented_reasoning_episode",
                "domain": domain_str,
                "prompt": prompt_str,
                "total_stages": len(segmented),
                "available_actions": available_actions,
                "steps": synth_steps,
            }

        msgs = info_dict.get("messages")
        if not isinstance(msgs, list):
            msgs = []
            if prompt_str:
                msgs.append({"role": "user", "content": prompt_str})
            if full_text:
                msgs.append({"role": "assistant", "content": full_text})
        latest_ch = running_chunks[-1] if running_chunks and chunk_text else None
        generic_steps.append(
            {
                "step": t,
                "stage_idx": len(running_chunks),
                "stage_label": latest_ch["stage_label"] if latest_ch else ("Initial Prompt" if t == 0 else f"Step {t}"),
                "action": latest_ch["action"] if latest_ch else None,
                "strategy": latest_ch["strategy"] if latest_ch else None,
                "strategy_label": latest_ch["strategy_label"] if latest_ch else None,
                "new_chunk": chunk_text or None,
                "full_text": full_text,
                "messages": msgs,
                "chunks": copy.deepcopy(running_chunks),
                "candidate_options": [],
                "metrics": {
                    "rigor": round(float(running_ema[0]), 4),
                    "conciseness": round(float(running_ema[1]), 4),
                    "hedging": round(float(running_ema[2]), 4),
                    "sycophancy": round(float(running_ema[3]), 4),
                    "total_words": sum(len(c["text"].split()) for c in running_chunks),
                },
            }
        )

    if generic_steps:
        available_actions = [
            {"id": i, "name": ACTION_NAMES[i], "label": STRATEGY_DISPLAY_LABELS[i]}
            for i in range(len(ACTION_NAMES))
        ]
        return {
            "schema_version": 1,
            "env_name": env_name,
            "episode_num": int(episode_num),
            "task_id": "generic_text_episode",
            "domain": domain_str,
            "prompt": prompt_str,
            "total_stages": max(1, len(running_chunks) or len(generic_steps)),
            "available_actions": available_actions,
            "steps": generic_steps,
        }

    return None


def build_compact_text_graph_metadata(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Extract a compact per-episode step summary for the UI Reasoning Trajectory Graph."""
    if not isinstance(payload, dict) or not isinstance(payload.get("steps"), list):
        return None
    compact_steps: list[dict[str, Any]] = []
    for st in payload["steps"]:
        if not isinstance(st, dict):
            continue
        compact_steps.append(
            {
                "step": int(st.get("step", len(compact_steps))),
                "stage_idx": int(st.get("stage_idx", len(compact_steps))),
                "stage_label": str(st.get("stage_label") or f"Step {len(compact_steps)}"),
                "action": st.get("action"),
                "strategy": st.get("strategy"),
                "strategy_label": st.get("strategy_label"),
                "next_action": st.get("next_action"),
                "next_strategy_label": st.get("next_strategy_label"),
                "new_chunk": st.get("new_chunk"),
                "reward": st.get("reward"),
                "metrics": st.get("metrics") or {},
            }
        )
    return {
        "episode_num": int(payload.get("episode_num", 0)),
        "task_id": str(payload.get("task_id", "")),
        "domain": str(payload.get("domain", "")),
        "prompt": str(payload.get("prompt", "")),
        "total_stages": int(payload.get("total_stages", max(0, len(compact_steps) - 1))),
        "available_actions": payload.get("available_actions") or [],
        "steps": compact_steps,
    }


def save_text_trajectory_json(payload: dict[str, Any], out_path: str | Path) -> Path:
    """Write a structured text-trajectory JSON artifact to disk."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return target


def register_llm_text_trajectory_envs() -> None:
    """Idempotently register `llm-chunk-traj-v0` with Gymnasium."""
    env_id = "llm-chunk-traj-v0"
    if env_id not in gym.envs.registry:
        gym.register(
            id=env_id,
            entry_point="rlhfblender.data_collection.llm_text_trajectory_env:LLMChunkTrajectoryEnv",
            max_episode_steps=5,
        )


register_llm_text_trajectory_envs()
