# MineWorld World Model Adapter

`MineWorld-v0` is wired as a Gymnasium-compatible environment for RLHFBlender benchmark generation. The environment records simple discrete Minecraft actions and lightweight preview frames during collection; benchmark post-processing can then call the local MineWorld 300M model to render the final videos.

## Local Paths

The default integration expects:

```text
mineworld/
  generate_rollout.py
  checkpoints/300M_16f.ckpt
  checkpoints/vae/config.json
  checkpoints/vae/vae.ckpt
  configs/300M_16f.yaml
```

`generate_rollout.py` was added locally for RLHFBlender. It wraps the MineWorld model API with a prompt-frame plus action-sequence interface.

Install MineWorld's runtime dependencies in the Python environment used for generation:

```bash
pip install -r mineworld/requirements.txt
```

The current RLHFBlender `.venv` does not include all MineWorld dependencies by default; for example, `omegaconf` is required by the real generator.

## Generate Benchmark Data

```bash
python rlhfblender/generate_data.py \
  --env MineWorld-v0 \
  --exp mineworld_300m_random_benchmark \
  --random \
  --num-episodes 4 \
  --max-steps-per-episode 32 \
  --env-kwargs \
    backend:subprocess \
    mineworld_dir:mineworld \
    model_ckpt:checkpoints/300M_16f.ckpt \
    config:configs/300M_16f.yaml \
    fps:6 \
    top_k:50 \
    device:cuda
```

Use `backend:procedural` for a quick RLHFBlender-only smoke test without loading the model.

## Current Limitation

MineWorld upstream inference code is much more CUDA-oriented than Open-Oasis. Several core model paths allocate CUDA tensors and compile CUDA decode kernels, so the first integration pass keeps real model generation on `device:cuda`. The Gym wrapper and procedural data path work without CUDA.
