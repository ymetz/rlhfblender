import asyncio
import json
import os
from unittest.mock import AsyncMock, Mock

import pytest
from databases import Database

from rlhfblender import generate_data as cli
from rlhfblender.data_models.global_models import Environment, Experiment, Project
from rlhfblender.utils import data_generation as generation


@pytest.fixture
def registration_db(tmp_path, monkeypatch):
    database = Database(f"sqlite:///{tmp_path / 'registration.db'}")
    monkeypatch.setattr(generation, "database", database)
    initial_registration = Mock(side_effect=lambda **kwargs: Environment(registration_id=kwargs["env_id"]))
    monkeypatch.setattr(generation.environment_handler, "initial_registration", initial_registration)
    return database, initial_registration


def get_record(database, model, name, column):
    return asyncio.run(generation.db_handler.get_single_entry(database, model, key=name, key_column=column))


def test_dash_configuration_and_existing_project_links(registration_db):
    database, initial_registration = registration_db
    config = {
        "env_kwargs": {
            "default_reset_options": {"scenarioName": "rough_road", "startMode": "manual", "clearRecording": True},
            "width": 640,
        }
    }
    common = ["--env", "dash-driving-v0", "--exp", "dash-random", "--random", "--register-only"]
    assert cli.main([*common, "--project", "First", "--env-config", json.dumps(config)]) == 0
    assert initial_registration.call_args.kwargs["gym_env_kwargs"] == config["env_kwargs"]
    experiment = get_record(database, Experiment, "dash-random", "exp_name")
    assert experiment.environment_config == config
    assert experiment.checkpoint_list == []

    # Change just the scenario while reusing the experiment in another project.
    update = {"env_kwargs": {"default_reset_options": {"scenarioName": "negotiating_crosswalks"}}}
    assert cli.main([*common, "--project", "Second", "--env-config", json.dumps(update)]) == 0
    # A normal rerun supplies no config and must retain all existing settings.
    assert cli.main([*common, "--project", "Second"]) == 0
    updated = get_record(database, Experiment, "dash-random", "exp_name")
    assert updated.id == experiment.id
    assert updated.framework == experiment.framework
    assert updated.environment_config["env_kwargs"] == {
        "width": 640,
        "default_reset_options": {"scenarioName": "negotiating_crosswalks", "startMode": "manual", "clearRecording": True},
    }
    initial_registration.assert_called_once()
    for name in ("First", "Second"):
        project = get_record(database, Project, name, "project_name")
        assert project.project_environments == ["dash-driving-v0"]
        assert project.project_experiments == ["dash-random"]


def test_minigrid_wrapper_and_new_experiment_with_existing_environment(registration_db):
    database, initial_registration = registration_db
    for project_name in ("First", "Second"):
        assert (
            cli.main(
                [
                    "--env",
                    "MiniGrid-Empty-5x5-v0",
                    "--exp",
                    f"grid-{project_name}",
                    "--project",
                    project_name,
                    "--additional-gym-packages",
                    "minigrid",
                    "--env-wrapper",
                    "minigrid.wrappers.ImgObsWrapper",
                    "--random",
                    "--register-only",
                ]
            )
            == 0
        )
        experiment = get_record(database, Experiment, f"grid-{project_name}", "exp_name")
        assert experiment.environment_config == {"env_kwargs": {}, "env_wrapper": "minigrid.wrappers.ImgObsWrapper"}
        project = get_record(database, Project, project_name, "project_name")
        assert project.project_environments == ["MiniGrid-Empty-5x5-v0"]
        assert project.project_experiments == [f"grid-{project_name}"]
    initial_registration.assert_called_once()


def test_wrong_environment_does_not_reassign_experiment(registration_db):
    database, _ = registration_db
    args = ["--exp", "baseline", "--random", "--register-only"]
    cli.main([*args, "--env", "CartPole-v1"])
    with pytest.raises(ValueError, match="Use a new experiment name"):
        cli.main([*args, "--env", "Pendulum-v1", "--project", "Another"])
    assert get_record(database, Experiment, "baseline", "exp_name").env_id == "CartPole-v1"
    assert get_record(database, Project, "Another", "project_name").project_experiments == []


@pytest.mark.parametrize(
    "extra",
    [
        ["--env-config", "{"],
        ["--env-config", "[]"],
        ["--env-config", '{"env_kwargs":false}'],
        ["--env-kwargs", "missing_separator"],
    ],
)
def test_invalid_config_fails_before_database_access(extra, monkeypatch):
    init_db = AsyncMock()
    monkeypatch.setattr(cli, "init_db", init_db)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--env", "CartPole-v1", "--exp", "baseline", "--register-only", *extra])
    assert exc.value.code == 2
    init_db.assert_not_called()


def test_config_requires_experiment():
    with pytest.raises(SystemExit) as exc:
        cli.main(["--env", "CartPole-v1", "--env-config", "{}", "--register-only"])
    assert exc.value.code == 2


def test_legacy_kwargs_keep_strings_and_colons():
    parser = cli.create_parser()
    args = parser.parse_args(
        [
            "--env",
            "dash-driving-v0",
            "--exp",
            "baseline",
            "--env-kwargs",
            "player_url:http://dash-driving:5173",
            "label:123",
        ]
    )
    assert cli.parse_environment_config(args, parser) == {
        "env_kwargs": {"player_url": "http://dash-driving:5173", "label": "123"},
    }


def test_recording_failure_returns_nonzero(registration_db, monkeypatch, capsys):
    monkeypatch.setattr(cli, "generate_data", AsyncMock(side_effect=RuntimeError("recording failed")))
    assert cli.main(["--env", "CartPole-v1", "--exp", "baseline", "--random"]) == 1
    output = capsys.readouterr()
    assert "Did not generate data" in output.out
    assert "Data generation finished" not in output.out


@pytest.mark.parametrize("explicit_url", [None, "sqlite:///explicit.db"])
def test_api_database_environment_and_explicit_override(monkeypatch, explicit_url):
    from rlhfblender import app

    monkeypatch.setattr(os, "environ", dict(os.environ, RLHFBLENDER_DB_HOST="sqlite:///configured.db"))
    run_server = Mock()
    monkeypatch.setattr(app.uvicorn, "run", run_server)
    app.main(["--db-host", explicit_url] if explicit_url else [])
    assert os.environ["RLHFBLENDER_DB_HOST"] == (explicit_url or "sqlite:///configured.db")
    run_server.assert_called_once()
