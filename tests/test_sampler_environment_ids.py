import asyncio

import pytest

from rlhfblender.data_collection.sampler import Sampler
from rlhfblender.data_models.global_models import Environment, Experiment
from rlhfblender.routes.data import get_video


@pytest.mark.parametrize(
    ("env_id", "display_name"),
    [("dash-driving-v0", "Dash driving"), ("MiniGrid-Empty-5x5-v0", "MiniGrid Empty 5x5")],
)
def test_sampler_and_video_route_use_gym_id(tmp_path, monkeypatch, env_id, display_name):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "data" / "renders" / env_id / f"{env_id}_1_-1" / "0.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"test recording")
    environment = Environment(registration_id=env_id, env_name=display_name)
    experiment = Experiment(id=1, env_id=env_id, checkpoint_list=["-1"])
    sampler = Sampler(None, None, str(tmp_path / "data" / "renders"))
    sampler.set_sampler(experiment, environment, logger=None)

    episodes = sampler.get_full_episode_list()
    assert len(episodes) == 1
    episode = episodes[0]
    assert episode.env_name == env_id
    assert episode.checkpoint_step == -1
    response = asyncio.run(
        get_video(
            env_name=episode.env_name,
            benchmark_id=episode.benchmark_id,
            checkpoint_step=episode.checkpoint_step,
            episode_num=episode.episode_num,
        )
    )
    assert (tmp_path / response.path) == video
    assert environment.env_name == display_name


def test_new_checkpoint_uses_same_artifact_directory(tmp_path):
    env_id = "dash-driving-v0"
    for checkpoint in (-1, 100):
        folder = tmp_path / env_id / f"{env_id}_1_{checkpoint}"
        folder.mkdir(parents=True)
        (folder / "0.mp4").write_bytes(b"test recording")
    environment = Environment(registration_id=env_id, env_name="A display name")
    experiment = Experiment(id=1, env_id=env_id, checkpoint_list=["-1"])
    sampler = Sampler(None, None, str(tmp_path))
    sampler.set_sampler(experiment, environment, logger=None)
    updated = experiment.model_copy(update={"checkpoint_list": ["-1", "100"]})
    sampler.step_sampler(updated)
    episodes = sampler.get_full_episode_list()
    assert [episode.checkpoint_step for episode in episodes] == [-1, 100]
    assert {episode.env_name for episode in episodes} == {env_id}
