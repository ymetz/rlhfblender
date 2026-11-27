# Open-Oasis World Model Adapter

This adapter makes `etched-ai/open-oasis` usable from RLHFBlender as a Gymnasium-like environment while keeping the heavy model stack outside normal app startup.

## Why Open-Oasis First

Open-Oasis is smaller than Matrix-Game-2 and its public script is directly action-conditioned: it loads a prompt frame/video plus a VPT-style action tensor and writes an autoregressive Minecraft video. That maps neatly to RLHFBlender rollouts and trajectory painting.

## Gym Registration

Use this environment record when registering it in the RLHFBlender database:

```python
from rlhfblender.world_models.open_oasis.registration import create_open_oasis_environment_model

env_model = create_open_oasis_environment_model(
    env_id="OpenOasis-v0",
    backend="procedural",
    env_kwargs={
        "width": 256,
        "height": 144,
        "max_episode_steps": 128,
    },
)
```

Equivalent fields:

```python
registration_id = "OpenOasis-v0"
gym_entry_point = "rlhfblender.world_models.open_oasis.gym_env:OpenOasisEnv"
additional_gym_packages = ["rlhfblender.world_models.open_oasis"]
environment_config = {
    "env_kwargs": {
        "backend": "procedural",
        "width": 256,
        "height": 144,
        "max_episode_steps": 128,
    }
}
```

`backend="procedural"` returns lightweight RGB frames immediately and supports `get_state` / `set_state`, so the existing `SaveResetEnvWrapper` and inverse-projection machinery can already save latent/world-model states.

## Real Open-Oasis Generation

Install Open-Oasis separately, then point the adapter at that checkout:

```bash
git clone https://github.com/etched-ai/open-oasis.git
cd open-oasis
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install einops diffusers timm av
huggingface-cli download Etched/oasis-500m oasis500m.safetensors
huggingface-cli download Etched/oasis-500m vit-l-20.safetensors
```

Then generate native RLHFBlender benchmark data:

```bash
python rlhfblender/generate_data.py \
  --env OpenOasis-v0 \
  --exp open_oasis_random_benchmark \
  --random \
  --num-episodes 8 \
  --max-steps-per-episode 64 \
  --env-kwargs \
    backend:subprocess \
    open_oasis_dir:/path/to/open-oasis \
    oasis_ckpt:/path/to/oasis500m.safetensors \
    vae_ckpt:/path/to/vit-l-20.safetensors \
    prompt_path:/path/to/open-oasis/sample_data/sample_image_0.png \
    python_executable:/path/to/open-oasis-env/bin/python \
    device:mps \
    dtype:float32 \
    ddim_steps:10 \
    fps:20
```

`generate_data.py` now fills the Open-Oasis gym entry point, action names, display name, and package import automatically when `--env OpenOasis-v0` is used. During benchmark post-processing, `backend:subprocess` makes RLHFBlender generate the final `data/renders/.../*.mp4` files with real Open-Oasis instead of the procedural preview renderer.

The local `open_oasis_dir/open-oasis/generate.py` is patched directly to support `device:auto|cuda|mps|cpu`, `dtype:auto|float16|bfloat16|float32`, and TorchCodec video IO. For Apple Silicon proof-of-concept runs, prefer `device:mps dtype:float32`.

For a quick standalone smoke test, collect an action rollout and generate the model video offline:

```bash
python scripts/collect_open_oasis_rollouts.py \
  --backend subprocess \
  --open-oasis-dir /path/to/open-oasis \
  --prompt-path /path/to/prompt.png \
  --device mps \
  --dtype float32 \
  --generate-oasis-video \
  --policy forward_wander \
  --steps 64
```

The Gym env records discrete actions during `step(...)`. Calling `env.generate_video(...)` writes those actions to a temporary `.one_hot_actions.pt` file and invokes Open-Oasis `generate.py` as a subprocess.

If Open-Oasis lives in a separate conda environment, pass `python_executable` in `env_kwargs` so the subprocess uses that interpreter.

## Action Space

The discrete action space is intentionally small for early data collection:

`noop`, `forward`, `forward_sprint`, `back`, `left`, `right`, `jump`, `forward_jump`, `attack`, `use`, `look_left`, `look_right`, `look_up`, `look_down`, `forward_look_left`, `forward_look_right`.

Each action maps to the 25-dimensional Open-Oasis/VPT action vector:

`inventory`, `ESC`, `hotbar.1` ... `hotbar.9`, `forward`, `back`, `left`, `right`, `cameraX`, `cameraY`, `jump`, `sneak`, `sprint`, `swapHands`, `attack`, `use`, `pickItem`, `drop`.
