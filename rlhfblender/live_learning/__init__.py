"""
Live-learning (human-in-the-loop retraining) helpers.

This package contains the performance-critical parts of the live learning loop:

* ``rollout_worker``: process-pool workers that collect trajectories with the current policy in
  parallel and directly write the display data (episode files, videos, thumbnails, env states).
* ``projection_job``: a single job that computes the 2D projection *and* the reward/uncertainty
  grid predictions in one (persistent) process, avoiding two interpreter start-ups per phase.
* ``pipeline``: orchestration helpers (executors, batched uncertainty, file writing).
"""
