import asyncio
import json
import pickle
from types import SimpleNamespace

import numpy as np

from rlhfblender.data_models.global_models import Experiment
from rlhfblender.routes import demo_generation


def test_browser_mujoco_save_keeps_recorder_format_without_render_frames(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        demo_generation,
        "_prepare_demo_artifacts",
        lambda _context, demo_path, **_kwargs: {"demo_file": str(demo_path)},
    )

    demo_number, demo_path, artifacts = demo_generation._save_browser_mujoco_payload(
        session_id="browser-session",
        experiment_id=110,
        environment_id="metaworld-sweep-into-v3",
        checkpoint=200000,
        projection_method="PCA",
        projection_props=None,
        demo_number=3,
        browser_demo={
            "obs": [[0.0] * 39, [1.0] * 39],
            "actions": [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]],
            "rewards": [0.0, 10.0],
            "dones": [False, False],
            "env_states": [
                {"state": {"qpos": [0.0], "qvel": [0.0]}},
                {"state": {"qpos": [1.0], "qvel": [1.0]}},
            ],
            "episode_steps": [0, 1],
        },
    )

    assert demo_number == 3
    assert artifacts["demo_file"] == str(demo_path)
    with np.load(demo_path, allow_pickle=True) as saved:
        assert "renders" not in saved.files
        assert {
            "obs",
            "actions",
            "rewards",
            "dones",
            "infos",
            "env_states",
            "episode_steps",
            "episode_rewards",
            "episode_lengths",
            "additional_metrics",
        }.issubset(saved.files)
        assert saved["obs"].shape == (2, 39)
        assert saved["actions"].shape == (2, 4)
        assert saved["dones"].tolist() == [False, True]

    metadata = json.loads(demo_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["source"] == "browser_mujoco"
    assert metadata["rendered_frames_saved"] is False


def test_next_demo_number_supports_recorder_style_names(tmp_path):
    (tmp_path / "browser-session_demo-003_20260730T090000Z.npz").touch()
    (tmp_path / "browser-session_demo-007_20260730T090100Z.npz").touch()

    assert demo_generation._next_demo_number_for_session("browser-session", tmp_path) == 8


def test_browser_artifact_context_without_experiment_skips_normalization():
    context = demo_generation.DemoArtifactsContext(
        session_id="browser-session",
        experiment_id=None,
        environment_id="metaworld-sweep-into-v3",
    )
    observations = np.asarray([[1.0, 2.0]], dtype=np.float32)

    normalized, message = demo_generation._normalize_demo_obs_with_vecnormalize(
        context,
        observations,
    )

    np.testing.assert_array_equal(normalized, observations)
    assert message is None


def test_browser_projection_uses_vecnormalize_only_when_experiment_enables_it(tmp_path):
    experiment_path = tmp_path / "experiment"
    stats_dir = experiment_path / "metaworld-sweep-into-v3"
    stats_dir.mkdir(parents=True)
    stats_path = stats_dir / "vecnormalize_200000_steps.pkl"
    stats = SimpleNamespace(
        obs_rms=SimpleNamespace(
            mean=np.asarray([1.0, 2.0], dtype=np.float32),
            var=np.asarray([4.0, 9.0], dtype=np.float32),
        ),
        epsilon=0.0,
        clip_obs=10.0,
    )
    with stats_path.open("wb") as handle:
        pickle.dump(stats, handle)

    observations = np.asarray([[3.0, 5.0]], dtype=np.float32)
    enabled_context = demo_generation.DemoArtifactsContext(
        session_id="browser-session",
        experiment_id=112,
        environment_id="metaworld-sweep-into-v3",
        current_checkpoint=200000,
        exp=Experiment(
            id=112,
            path=str(experiment_path),
            environment_config={"normalize": "True"},
        ),
    )
    disabled_context = demo_generation.DemoArtifactsContext(
        session_id="browser-session",
        experiment_id=1,
        environment_id="metaworld-sweep-into-v3",
        current_checkpoint=200000,
        exp=Experiment(
            id=1,
            path=str(experiment_path),
            environment_config={"normalize": "False"},
        ),
    )

    normalized, message = demo_generation._normalize_demo_obs_with_vecnormalize(
        enabled_context,
        observations,
    )
    unmodified, disabled_message = demo_generation._normalize_demo_obs_with_vecnormalize(
        disabled_context,
        observations,
    )

    np.testing.assert_allclose(normalized, [[1.0, 1.0]])
    assert message == f"Applied VecNormalize observation transform using stats from {stats_path}."
    np.testing.assert_array_equal(unmodified, observations)
    assert disabled_message is None


def test_save_browser_demo_passes_experiment_to_artifact_context(monkeypatch):
    experiment = Experiment(
        id=1,
        path="/tmp/practice-experiment",
        environment_config={"env_kwargs": {"camera_name": "corner"}},
    )
    captured: dict = {}

    class RequestStub:
        async def json(self):
            return {
                "session_id": "practice-session",
                "experiment_id": 1,
                "environment_id": "metaworld-sweep-into-v3",
                "checkpoint": 200000,
                "browser_mujoco_demo": {"obs": [[0.0] * 39]},
            }

    async def fake_get_single_entry(*_args, **_kwargs):
        return experiment

    def fake_save_payload(**kwargs):
        captured.update(kwargs)
        return 0, SimpleNamespace(name="practice-demo.npz"), {}

    monkeypatch.setattr(demo_generation.db_handler, "get_single_entry", fake_get_single_entry)
    monkeypatch.setattr(demo_generation, "_save_browser_mujoco_payload", fake_save_payload)

    response = asyncio.run(demo_generation.save_browser_demo(RequestStub()))

    assert response["success"] is True
    assert captured["experiment_id"] == 1
    assert captured["exp"] is experiment
