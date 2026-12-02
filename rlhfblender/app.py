import argparse
import json
import os
import sys
import uuid
import zipfile
from datetime import datetime

import uvicorn
from databases import Database
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rlhfblender.data_collection.feedback_translator import FeedbackTranslator
from rlhfblender.data_collection.sampler import Sampler
from rlhfblender.data_handling import database_handler as db_handler
from rlhfblender.data_models import get_model_by_name
from rlhfblender.data_models.global_models import (
    Dataset,
    Environment,
    Experiment,
    Project,
    TrackingItem,
)
from rlhfblender.logger import CSVLogger, GoogleSheetsLogger, JSONLogger, SQLLogger
from rlhfblender.logger.google_sheets_logger import resolve_google_credentials_file
from rlhfblender.routes import data, demo_generation, dynamic_rlhf, projection

# from fastapi_sessions.backends.implementations import InMemoryBackend
# from fastapi_sessions.frontends.implementations import SessionCookie, CookieParameters
# from session import SessionData, BasicVerifier


# Create some cache directories which are expected later on (do before startup to allow for mounting)
os.makedirs("logs", exist_ok=True)
os.makedirs("data", exist_ok=True)
os.makedirs("data/action_labels", exist_ok=True)

# == App ==
app = FastAPI(
    title="Test Python Backend",
    description="""This is a template for a Python backend.
                   It provides access via REST API.""",
    version="0.5.0",
)
app.include_router(data.router)
app.include_router(projection.router)
app.include_router(dynamic_rlhf.router)
app.include_router(demo_generation.router)

app.mount("/files", StaticFiles(directory=os.path.join("rlhfblender", "static_files")), name="files")
app.mount("/action_labels", StaticFiles(directory=os.path.join("data", "action_labels")), name="action_labels")
app.mount("/logs", StaticFiles(directory="logs"), name="logs")
app.mount("/datafiles", StaticFiles(directory="data"), name="datafiles")

database = Database(os.environ.get("RLHFBLENDER_DB_HOST", "sqlite:///rlhfblender.db"))


DEFAULT_SEED_ENVIRONMENTS = [
    {
        "env_name": "metaworld-sweep-into-v3",
        "registered": 1,
        "registration_id": "metaworld-sweep-into-v3",
        "observation_space_info": {
            "label": "Box((39,))",
            "shape": [39],
            "dtype": "float64",
            "labels": {str(i): i for i in range(39)},
        },
        "action_space_info": {
            "label": "Box((4,))",
            "shape": [4],
            "dtype": "float32",
            "labels": {str(i): i for i in range(4)},
            "low": [-1.0, -1.0, -1.0, -1.0],
            "high": [1.0, 1.0, 1.0, 1.0],
        },
        "has_state_loading": 0,
        "description": "MetaWorld Sawyer Sweep-Into-Goal V3 robotic manipulation environment.",
        "tags": [],
        "gym_entry_point": "",
        "additional_gym_packages": ["metaworld"],
    },
    {
        "env_name": "LunarLander Continuous",
        "registered": 1,
        "registration_id": "LunarLanderContinuous-v3",
        "observation_space_info": {
            "label": "Box((8,))",
            "shape": [8],
            "dtype": "float32",
            "labels": {str(i): i for i in range(8)},
        },
        "action_space_info": {
            "label": "Box((2,))",
            "shape": [2],
            "dtype": "float32",
            "labels": {"0": "main_engine", "1": "lateral_thruster"},
            "low": [-1.0, -1.0],
            "high": [1.0, 1.0],
        },
        "has_state_loading": 0,
        "description": "Continuous 2D main/lateral thruster lunar landing with fuel-efficiency, tilt stability, and touchdown-precision trade-offs.",
        "tags": [],
        "gym_entry_point": "",
        "additional_gym_packages": [],
    },
    {
        "env_name": "Tactical Traffic Intersection",
        "registered": 1,
        "registration_id": "highway-intersection-v1",
        "observation_space_info": {
            "label": "Box((40,))",
            "shape": [40],
            "dtype": "float32",
            "labels": {str(i): i for i in range(40)},
        },
        "action_space_info": {
            "label": "Box((2,))",
            "shape": [2],
            "dtype": "float32",
            "labels": {"0": "acceleration", "1": "steering"},
            "low": [-1.0, -1.0],
            "high": [1.0, 1.0],
        },
        "has_state_loading": 0,
        "description": "Continuous multi-vehicle unprotected four-way intersection negotiation.",
        "tags": [],
        "gym_entry_point": "rlhfblender.data_collection.highway_traffic_env:TacticalIntersectionEnv",
        "additional_gym_packages": [],
    },
    {
        "env_name": "LLM Chunk Trajectory",
        "registered": 1,
        "registration_id": "llm-chunk-traj-v0",
        "observation_space_info": {
            "label": "Box((40,))",
            "shape": [40],
            "dtype": "float32",
            "labels": {str(i): i for i in range(40)},
        },
        "action_space_info": {
            "label": "Discrete((4,))",
            "shape": [4],
            "dtype": "int64",
            "labels": {
                "0": "verify_analytical",
                "1": "concise_direct",
                "2": "elaborate_hedge",
                "3": "confident_shortcut",
            },
        },
        "has_state_loading": 0,
        "description": "Multi-step LLM response/reasoning construction over semantic chunk embeddings.",
        "tags": [],
        "gym_entry_point": "rlhfblender.data_collection.llm_text_trajectory_env:LLMChunkTrajectoryEnv",
        "additional_gym_packages": [],
    },
    {
        "env_name": "dash-driving-v0",
        "registered": 1,
        "registration_id": "dash-driving-v0",
        "observation_space_info": {
            "label": "Box((10,))",
            "shape": [10],
            "dtype": "float32",
            "labels": {str(i): i for i in range(10)},
        },
        "action_space_info": {
            "label": "Box((3,))",
            "shape": [3],
            "dtype": "float32",
            "labels": {"0": 0, "1": 1, "2": 2},
            "low": [-1.0, 0.0, 0.0],
            "high": [1.0, 1.0, 1.0],
        },
        "has_state_loading": 0,
        "description": "Continuous 2D physics driving environment with steer/gas/brake control.",
        "tags": [],
        "gym_entry_point": "rlhfblender.data_collection.dash_driving_gym_env:DashDrivingGymEnv",
        "additional_gym_packages": [],
    },
]


async def _seed_default_project_and_environments() -> None:
    """Seed the default RLHF-Blender project and built-in environments when starting on an empty DB."""
    existing_envs = await db_handler.get_all(database, Environment)
    existing_env_ids = {e.registration_id for e in existing_envs}
    for env_dict in DEFAULT_SEED_ENVIRONMENTS:
        if env_dict["registration_id"] not in existing_env_ids:
            await db_handler.add_entry(database, Environment, env_dict)

    existing_projects = await db_handler.get_all(database, Project)
    if not existing_projects:
        await db_handler.add_entry(
            database,
            Project,
            {
                "project_name": "RLHF-Blender",
                "project_environments": [e["registration_id"] for e in DEFAULT_SEED_ENVIRONMENTS],
                "project_experiments": [],
                "project_datasets": [],
                "project_tags": [],
            },
        )


@app.on_event("startup")
async def startup():
    await database.connect()
    await db_handler.create_table_from_model(database, Project)
    await db_handler.create_table_from_model(database, Experiment)
    await db_handler.create_table_from_model(database, Environment)
    await db_handler.create_table_from_model(database, Dataset)
    await db_handler.create_table_from_model(database, TrackingItem)
    await _seed_default_project_and_environments()

    # Factory that creates a fresh Logger instance per participant session
    logger_type = os.environ.get("RLHFBLENDER_LOGGER_TYPE", "auto").strip().lower()
    google_creds = resolve_google_credentials_file()

    def create_session_logger(exp=None, env=None):
        if logger_type == "sql":
            return SQLLogger(exp, env, os.path.join("logs"))
        if logger_type == "json":
            return JSONLogger(exp, env, os.path.join("logs"))
        if logger_type == "csv":
            return CSVLogger(exp, env, os.path.join("logs"))
        if logger_type in {"google", "google_sheets", "gsheets"}:
            if google_creds:
                return GoogleSheetsLogger(exp, env, os.path.join("logs"), google_creds)
            print(
                "[WARN] RLHFBLENDER_LOGGER_TYPE requests Google Sheets logger but no Google credentials file "
                "was found. Falling back to CSV logger."
            )
            return CSVLogger(exp, env, os.path.join("logs"))
        # Auto mode: prefer Google Sheets when a credentials file (e.g. google-ouath-client.json) is present
        if google_creds:
            return GoogleSheetsLogger(exp, env, os.path.join("logs"), google_creds)
        return CSVLogger(exp, env, os.path.join("logs"))

    if google_creds and logger_type not in {"sql", "json", "csv"}:
        print(f"Using Google Sheets logger with credentials file '{google_creds}'.")
    else:
        print(f"[INFO] Using '{logger_type if logger_type != 'auto' else 'csv'}' logger.")

    app.state.create_logger = create_session_logger
    app.state.logger = create_session_logger(None, None)

    # Default fallback sampler/translator + session-isolated stores for concurrent participants
    app.state.sampler = Sampler(None, None, os.path.join("data", "renders"), logger=app.state.logger)
    app.state.feedback_translator = FeedbackTranslator(None, None, logger=app.state.logger)
    app.state.session_samplers = {}
    app.state.session_translators = {}
    app.state.session_loggers = {}

    # Run the startup script as a separate process
    # startup_script_path = os.path.join("rlhfblender", "startup_script.py")
    # if os.path.isfile(startup_script_path):
    #    print("Running startup script...")
    #    os.system(f"python {startup_script_path}")
    # else:
    #    print("No startup script found. Skipping...")
    # print("Startup script finished.")


@app.on_event("shutdown")
async def shutdown():
    await database.disconnect()
    # Stop live-learning worker processes (rollouts / projections)
    from rlhfblender.live_learning.pipeline import shutdown_executors

    shutdown_executors()


# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse, tags=["ROOT"])
async def root():
    html_content = """
        <html>
            <head>
                <title>RL Workbench</title>
            </head>
            <body>
                <h1>Test Python Backend</h1>
                Visit the <a href="/docs">API doc</a> (<a href="/redoc">alternative</a>) for usage information.
            </body>
        </html>
        """
    return HTMLResponse(content=html_content, status_code=200)


@app.get("/get_all", tags=["DATA"])
async def get_all(model_name: str):
    model = get_model_by_name(model_name)
    if model is None:
        return {"message": f"Model {model_name} not found."}
    return await db_handler.get_all(database, model)


@app.get("/get_data_by_id", response_model=BaseModel, tags=["DATA"])
async def get_data_by_id(model_name: str, item_id: int):
    model = get_model_by_name(model_name)
    if model is None:
        return {"message": f"Model {model_name} not found."}
    return await db_handler.get_single_entry(database, model, item_id)


class AddDataRequest(BaseModel):
    model_name: str
    data: dict


@app.post("/add_data", response_model=BaseModel, tags=["DATA"])
async def add_data(req: AddDataRequest):
    model = get_model_by_name(req.model_name)
    if model is None:
        return {"message": f"Model {req.model_name} not found."}
    await db_handler.add_entry(database, model, req.data)
    return {"message": f"Added {req.model_name}"}


class UpdateDataRequest(BaseModel):
    model_name: str
    item_id: int
    data: dict


@app.post("/update_data", response_model=BaseModel, tags=["DATA"])
async def update_data(req: UpdateDataRequest):
    model = get_model_by_name(req.model_name)
    if model is None:
        return {"message": f"Model {req.model_name} not found."}
    await db_handler.update_entry(database, model, req.item_id, data=req.data)
    return {"message": f"Updated {req.model_name} with id {req.item_id}"}


@app.delete("/delete_data", response_model=BaseModel, tags=["DATA"])
async def delete_data(model_name: str, item_id: int):
    model = get_model_by_name(model_name)
    if model is None:
        return {"message": f"Model {model_name} not found."}
    await db_handler.delete_entry(database, model, item_id)
    return {"message": f"Deleted {model_name} with id {item_id}"}


@app.get("/health", tags=["HEALTH"])
async def health():
    return {"message": "OK"}


BUILTIN_ACTIVE_LEARNING_UI_CONFIG = {
    "id": "active_learning",
    "name": "Active Learning",
    "description": "Projection-based visual interactive feedback interface with multi-type feedback.",
    "interfaceMode": "active-learning",
    "uiComponents": {
        "progressBar": True,
        "interactiveEpisodeSelect": True,
        "episodePreview": True,
        "episodeItem": True,
        "episodeItemVideo": True,
        "horizontalRanking": True,
        "bestOfK": True,
        "showProposedFeedback": True,
        "uncertaintyLine": True,
        "actionLabels": True,
    },
    "feedbackComponents": {
        "rating": True,
        "ranking": False,
        "comparison": True,
        "demonstration": True,
        "correction": True,
        "clusterRating": True,
        "featureSelection": False,
        "text": False,
    },
    "max_ranking_elements": 2,
    "customInput": "",
    "created_at": "2026-12-01 00:00:00",
}


@app.get("/ui_configs", tags=["UI"])
async def ui_configs():
    # Return list of JSONs with UI configs from configs/ui_configs directory, with Active Learning pinned first
    ui_confs = []
    os.makedirs("configs/ui_configs", exist_ok=True)
    for filename in os.listdir("configs/ui_configs"):
        if filename.endswith(".json"):
            with open(os.path.join("configs", "ui_configs", filename)) as f:
                ui_confs.append(json.load(f))
    ui_confs.sort(
        key=lambda x: datetime.strptime(x.get("created_at", "2025-01-01 00:00:00"), "%Y-%m-%d %H:%M:%S"),
        reverse=True,
    )
    active_cfg = next((c for c in ui_confs if c.get("id") == "active_learning"), None)
    others = [c for c in ui_confs if c.get("id") != "active_learning"]
    return [active_cfg or dict(BUILTIN_ACTIVE_LEARNING_UI_CONFIG), *others]


@app.post("/save_ui_config", tags=["UI"])
async def save_ui_config(ui_config: dict):
    # Save UI config to configs/ui_configs directory
    ui_config_id = uuid.uuid4().hex[:8]
    ui_config["id"] = ui_config_id
    ui_config["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join("configs/ui_configs", f"{ui_config_id}.json"), "w") as f:
        json.dump(ui_config, f)
    return {"message": "OK", "id": ui_config_id}


class DeleteUIConfigRequest(BaseModel):
    ui_config_id: str


@app.post("/delete_ui_config", tags=["UI"])
async def delete_ui_config(req: DeleteUIConfigRequest):
    # Delete UI config from configs/ui_configs directory
    os.remove(os.path.join("configs", "ui_configs", req.ui_config_id + ".json"))
    return {"message": "OK"}


@app.get("/backend_configs", tags=["BACKEND"])
async def backend_configs():
    # Return list of JSONs with backend configs from configs/backend_configs directory
    backend_confs = []
    for filename in os.listdir("configs/backend_configs"):
        if filename.endswith(".json"):
            with open(os.path.join("configs", "backend_configs", filename)) as f:
                backend_confs.append(json.load(f))
    # sort by date (created_at)
    backend_confs.sort(key=lambda x: datetime.strptime(x["created_at"], "%Y-%m-%d %H:%M:%S"), reverse=True)
    return backend_confs


@app.post("/save_backend_config", tags=["BACKEND"])
async def save_backend_config(backend_config: dict):
    # Save backend config to configs/backend_configs directory
    backend_config_id = uuid.uuid4().hex[:8]
    backend_config["id"] = backend_config_id
    backend_config["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join("configs", "backend_configs", f"{backend_config_id}.json"), "w") as f:
        json.dump(backend_config, f)
    return {"message": "OK"}


class DeleteBackendConfigRequest(BaseModel):
    backend_config_name: str


@app.post("/delete_backend_config", tags=["BACKEND"])
async def delete_backend_config(req: DeleteBackendConfigRequest):
    # Delete backend config from configs/backend_configs directory
    os.remove(os.path.join("configs", "backend_configs", req.backend_config_name + ".json"))
    return {"message": "OK"}


class SaveSetupRequest(BaseModel):
    project: dict
    experiment: dict
    checkpoint: int
    ui_config: dict
    backend_config: dict


@app.post("/save_setup", tags=["SETUP"])
async def save_setup(req: SaveSetupRequest):
    """
    Save to file in configs/setups, generate a unique ID and return it
    """
    # Save setup to configs/setups directory
    setup_id = uuid.uuid4().hex[:8]
    setup = {
        "id": setup_id,
        "project": req.project,
        "experiment": req.experiment,
        "checkpoint": req.checkpoint,
        "ui_config": req.ui_config,
        "backend_config": req.backend_config,
    }
    with open(os.path.join("configs", "setups", f"{setup_id}.json"), "w") as f:
        json.dump(setup, f)
    return {"study_code": setup_id}


class LoadSetupRequest(BaseModel):
    study_code: str


@app.post("/load_setup", tags=["SETUP"])
async def load_setup(req: LoadSetupRequest):
    """
    Load setup from file in configs/setups
    """
    study_code = req.study_code
    try:
        with open(os.path.join("configs/setups", f"{study_code}.json")) as f:
            return json.load(f)
    except FileNotFoundError:
        # return error message and status code
        return {"message": "Setup not found."}, 404


@app.get("/retrieve_logs", tags=["LOGS"])
async def retrieve_logs():
    # Include both the feedback logs and dedicated nested survey JSON files.
    logs = []
    try:
        for root, _, filenames in os.walk("logs"):
            for filename in filenames:
                if filename.endswith((".csv", ".json")):
                    logs.append(os.path.join(root, filename))
        with zipfile.ZipFile("logs.zip", "w") as zip:
            for log in logs:
                zip.write(log, arcname=os.path.relpath(log, "logs"))
        return FileResponse("logs.zip", media_type="application/zip", filename="logs.zip")
    except FileNotFoundError:
        return {"message": "No logs found."}


@app.get("/retrieve_demos", tags=["LOGS"])
async def retrieve_demos():
    demos = []
    zip_path = "demos.zip"

    try:
        for filename in os.listdir(os.path.join("data", "generated_demos")):
            if filename.endswith(".npz"):
                demos.append(filename)

        with zipfile.ZipFile(zip_path, "w") as zipf:
            for log in demos:
                zipf.write(os.path.join("data", "generated_demos", log))

        return FileResponse(zip_path, media_type="application/zip", filename="demos.zip")

    except FileNotFoundError:
        return {"message": "No demos found."}


@app.get("/retrieve_feature_feedback", tags=["LOGS"])
async def retrieve_feature_feedback():
    # Return list of CSV files from logs directory, zip them and proide download link
    feedbacks = []
    try:
        for filename in os.listdir(os.path.join("logs", "feature_feedback")):
            if filename.endswith(".png"):
                feedbacks.append(filename)
        with zipfile.ZipFile("logs.zip", "w") as zip:
            for log in feedbacks:
                zip.write(os.path.join("logs", "feature_feedback", log))
        return FileResponse(
            "feature_selections.zip",
            media_type="application/zip",
            filename="feature_selections.zip",
        )
    except FileNotFoundError:
        return {"message": "No feature feedback data found."}


def main(args):
    parser = argparse.ArgumentParser(description="Test Python Backend")

    parser.add_argument("--port", type=int, default=8080, help="Port to run server on.")
    parser.add_argument(
        "--dev",
        action="store_true",
        help="If true, restart the server as changes occur to the code.",
    )
    parser.add_argument("--ui-config", type=str, default=None, help="Path to UI config file.")
    parser.add_argument("--backend-config", type=str, default=None, help="Path to backend config file.")
    parser.add_argument(
        "--db-host",
        type=str,
        default=os.environ.get("RLHFBLENDER_DB_HOST", "sqlite:///rlhfblender.db"),
        help="Database URL. Defaults to RLHFBLENDER_DB_HOST or sqlite:///rlhfblender.db.",
    )
    parser.add_argument("--logger-type", type=str, default="csv", help="Type of logger to use (sql, json, csv).")

    args = parser.parse_args(args)

    # Write config paths to environment variables
    os.environ["RLHFBLENDER_UI_CONFIG_PATH"] = args.ui_config if args.ui_config is not None else ""
    os.environ["RLHFBLENDER_BACKEND_CONFIG_PATH"] = args.backend_config if args.backend_config is not None else ""
    os.environ["RLHFBLENDER_DB_HOST"] = args.db_host if args.db_host is not None else ""
    os.environ["RLHFBLENDER_LOGGER_TYPE"] = args.logger_type if args.logger_type is not None else ""

    if args.dev:
        print(f"Serving on port {args.port} in development mode.")

        uvicorn.run(
            "app:app",
            host="0.0.0.0",
            port=args.port,
            reload=True,
            access_log=False,
            workers=1,
        )
    else:
        print(f"Serving on port {args.port} in live mode.")
        uvicorn.run(
            "app:app",
            host="0.0.0.0",
            port=args.port,
            reload=False,
            access_log=False,
            workers=1,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
