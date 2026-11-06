import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rlhfblender.routes import data


def _survey_client() -> TestClient:
    app = FastAPI()
    app.include_router(data.router)
    return TestClient(app)


def test_survey_responses_share_one_participant_file(tmp_path, monkeypatch):
    survey_directory = tmp_path / "surveys"
    monkeypatch.setenv("RLHFBLENDER_SURVEY_LOG_DIR", str(survey_directory))
    client = _survey_client()
    common = {
        "participant_id": "PROLIFIC-123",
        "session_id": "study-session-phase-1",
        "survey_schema": "rlhfblender-study-survey-v1",
        "submitted_at": "2026-07-30T12:00:00Z",
    }

    demographics_response = client.post(
        "/data/save_survey_response",
        json={
            **common,
            "survey_type": "demographics",
            "responses": {"What is your age?": 26},
        },
    )
    phase_response = client.post(
        "/data/save_survey_response",
        json={
            **common,
            "survey_type": "phase",
            "phase": {
                "index": 1,
                "total": 3,
                "phase_type": "preference-only",
                "phase_kind": "baseline",
                "label": "Preference-Only Baseline",
            },
            "responses": {"The user interface is easy to use.": 4},
        },
    )
    overall_response = client.post(
        "/data/save_survey_response",
        json={
            **common,
            "session_id": "study-session-phase-3",
            "survey_type": "overall",
            "responses": {
                "Which phases did you like the most?": "Mixed Feedback (Alternating)",
            },
        },
    )

    assert demographics_response.status_code == 200
    assert phase_response.status_code == 200
    assert overall_response.status_code == 200

    files = list(survey_directory.glob("*.json"))
    assert [file.name for file in files] == ["PROLIFIC-123.json"]

    document = json.loads(files[0].read_text(encoding="utf-8"))
    assert document["participant_id"] == "PROLIFIC-123"
    assert document["demographics"]["responses"]["What is your age?"] == 26
    assert document["phases"]["preference-only"]["phase_kind"] == "baseline"
    assert document["phases"]["preference-only"]["label"] == "Preference-Only Baseline"
    assert document["overall"]["responses"]["Which phases did you like the most?"] == "Mixed Feedback (Alternating)"
    assert document["source_session_ids"] == [
        "study-session-phase-1",
        "study-session-phase-3",
    ]


def test_phase_resubmission_replaces_same_phase_type(tmp_path, monkeypatch):
    survey_directory = tmp_path / "surveys"
    monkeypatch.setenv("RLHFBLENDER_SURVEY_LOG_DIR", str(survey_directory))
    client = _survey_client()
    payload = {
        "participant_id": "participant_42",
        "survey_type": "phase",
        "submitted_at": "2026-07-30T12:00:00Z",
        "phase": {
            "index": 2,
            "total": 3,
            "phase_type": "mixed-feedback",
            "phase_kind": "mixed",
            "label": "Mixed Feedback (Alternating)",
        },
        "responses": {"The generated feedback felt impactful": 2},
    }

    assert client.post("/data/save_survey_response", json=payload).status_code == 200
    payload["responses"]["The generated feedback felt impactful"] = 5
    assert client.post("/data/save_survey_response", json=payload).status_code == 200

    document = json.loads((survey_directory / "participant_42.json").read_text(encoding="utf-8"))
    assert len(document["phases"]) == 1
    assert document["phases"]["mixed-feedback"]["responses"]["The generated feedback felt impactful"] == 5


def test_survey_rejects_unsafe_participant_id(tmp_path, monkeypatch):
    monkeypatch.setenv("RLHFBLENDER_SURVEY_LOG_DIR", str(tmp_path / "surveys"))
    client = _survey_client()

    response = client.post(
        "/data/save_survey_response",
        json={
            "participant_id": "../other-file",
            "survey_type": "demographics",
            "submitted_at": "2026-07-30T12:00:00Z",
            "responses": {},
        },
    )

    assert response.status_code == 422
    assert not list(tmp_path.rglob("*.json"))
