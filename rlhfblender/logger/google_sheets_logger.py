import asyncio
import base64
import json
import os
import threading
from pathlib import Path

import gspread
from gspread.exceptions import SpreadsheetNotFound

from rlhfblender.data_models import StandardizedFeedback, UnprocessedFeedback
from rlhfblender.data_models.global_models import Environment, Experiment

from .csv_logger import CSVLogger
from .logger import Logger

background_tasks = set()

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.file",
]

DEFAULT_CREDENTIAL_CANDIDATES = (
    "token.json",
    "google-service-account.json",
    "google-ouath-client.json",
    "google-oauth-client.json",
)

_CLIENT_LOCK = threading.Lock()
_CACHED_GSPREAD_CLIENTS: dict[str, gspread.Client] = {}
_ENV_CREDENTIAL_CACHE_PATH = "/tmp/rlhfblender-google-credentials.json"


def _materialize_env_credentials_to_file() -> str | None:
    """
    Support passing Google credentials directly via environment variables (e.g. from GitLab CI/CD):
      - GOOGLE_CREDENTIALS_BASE64
      - GOOGLE_SHEETS_CREDENTIALS
      - GOOGLE_CREDENTIALS_JSON
    Accepts a path to an existing file (GitLab 'File' variable), a raw JSON string, or base64-encoded JSON.
    """
    for env_key in ("GOOGLE_CREDENTIALS_BASE64", "GOOGLE_SHEETS_CREDENTIALS", "GOOGLE_CREDENTIALS_JSON"):
        raw = os.environ.get(env_key, "").strip()
        if not raw:
            continue
        if os.path.isfile(raw):
            return raw
        json_text: str | None = None
        if raw.startswith("{"):
            json_text = raw
        else:
            try:
                decoded = base64.b64decode(raw).decode("utf-8").strip()
                if decoded.startswith("{"):
                    json_text = decoded
            except Exception:
                json_text = None
        if not json_text:
            continue
        try:
            json.loads(json_text)
            with open(_ENV_CREDENTIAL_CACHE_PATH, "w", encoding="utf-8") as f:
                f.write(json_text)
            try:
                os.chmod(_ENV_CREDENTIAL_CACHE_PATH, 0o600)
            except OSError:
                pass
            return _ENV_CREDENTIAL_CACHE_PATH
        except Exception as exc:
            print(f"[GoogleSheetsLogger] Invalid JSON in {env_key}: {exc}")
    return None


def resolve_google_credentials_file(explicit_path: str | None = None) -> str | None:
    """Locate a Google credentials JSON file (OAuth client, authorized user token, or service account)."""
    candidates: list[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    env_materialized = _materialize_env_credentials_to_file()
    if env_materialized:
        candidates.append(env_materialized)
    for env_key in (
        "GOOGLE_CREDENTIALS_FILE",
        "GOOGLE_OAUTH_TOKEN_FILE",
        "GOOGLE_OAUTH_CLIENT_FILE",
        "GOOGLE_SERVICE_ACCOUNT_FILE",
    ):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            candidates.append(env_val)
    candidates.extend(DEFAULT_CREDENTIAL_CANDIDATES)

    seen: set[str] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if os.path.isfile(path):
            return path
    return None


def authenticate_gspread_client(credentials_file: str) -> gspread.Client:
    """
    Authenticate a gspread Client from either:
      1. A Service Account JSON (`"type": "service_account"`)
      2. An OAuth 2.0 Client Secrets JSON (`"installed"` or `"web"`, e.g. `google-ouath-client.json`),
         caching the authorized user token in `token.json` (or `GOOGLE_OAUTH_TOKEN_FILE`) per the
         Google Sheets Python Quickstart: https://developers.google.com/workspace/sheets/api/quickstart/python
      3. An OAuth 2.0 Authorized User Token JSON (`"refresh_token"` + `"client_id"`)
    """
    abs_key = os.path.abspath(credentials_file)
    with _CLIENT_LOCK:
        if abs_key in _CACHED_GSPREAD_CLIENTS:
            return _CACHED_GSPREAD_CLIENTS[abs_key]

        with open(credentials_file, encoding="utf-8") as f:
            payload = json.load(f)

        if payload.get("type") == "service_account":
            client = gspread.service_account(filename=credentials_file)
            _CACHED_GSPREAD_CLIENTS[abs_key] = client
            return client

        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow

        # Case 3: The file itself is already an authorized user token
        if "refresh_token" in payload and "client_id" in payload:
            creds = Credentials.from_authorized_user_file(credentials_file, SCOPES)
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
                with open(credentials_file, "w", encoding="utf-8") as token_out:
                    token_out.write(creds.to_json())
            client = gspread.authorize(creds)
            _CACHED_GSPREAD_CLIENTS[abs_key] = client
            return client

        # Case 2: OAuth 2.0 client secrets file ("installed" or "web")
        token_file = os.environ.get("GOOGLE_OAUTH_TOKEN_FILE", "token.json")
        gspread_default_token = os.path.expanduser("~/.config/gspread/authorized_user.json")
        creds = None

        for candidate_token in (token_file, gspread_default_token):
            if os.path.isfile(candidate_token):
                try:
                    creds = Credentials.from_authorized_user_file(candidate_token, SCOPES)
                    break
                except Exception as exc:
                    print(f"[GoogleSheetsLogger] Could not load cached token from {candidate_token}: {exc}")

        if not creds or not creds.valid:
            is_headless = (
                os.environ.get("GOOGLE_OAUTH_HEADLESS", "0").strip().lower() in {"1", "true", "yes"}
                or bool(os.environ.get("KUBERNETES_SERVICE_HOST"))
            )
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            elif is_headless:
                raise RuntimeError(
                    f"OAuth client file '{credentials_file}' requires an authorized user token ('token.json'), "
                    "which cannot be generated interactively inside a headless container. "
                    "Run `.venv/bin/python -m rlhfblender.logger.google_sheets_logger --auth` once locally to "
                    "generate `token.json`, then save the contents of `token.json` in the GitLab CI/CD variable "
                    "`GOOGLE_SHEETS_CREDENTIALS`."
                )
            else:
                oauth_port = int(os.environ.get("GOOGLE_OAUTH_LOCAL_PORT", "0"))
                timeout_sec = int(os.environ.get("GOOGLE_OAUTH_TIMEOUT_SECONDS", "45"))
                flow = InstalledAppFlow.from_client_secrets_file(credentials_file, SCOPES)
                creds = flow.run_local_server(port=oauth_port, timeout_seconds=timeout_sec)
            try:
                Path(token_file).parent.mkdir(parents=True, exist_ok=True)
                with open(token_file, "w", encoding="utf-8") as token_out:
                    token_out.write(creds.to_json())
            except OSError as exc:
                print(f"[GoogleSheetsLogger] Warning: could not persist OAuth token to {token_file}: {exc}")

        client = gspread.authorize(creds)
        _CACHED_GSPREAD_CLIENTS[abs_key] = client
        return client


class GoogleSheetsLogger(Logger):
    """
    Logs feedback to Google Sheets asynchronously (supporting both OAuth 2.0 client secrets like
    `google-ouath-client.json` / `token.json` and service account credentials) while mirroring
    all raw and processed feedback to local CSV files in `logs/` as a resilient backup.
    """

    def __init__(
        self,
        exp: Experiment,
        env: Environment,
        suffix,
        credentials_file: str | None = None,
        spreadsheet_name: str | None = None,
    ):
        super().__init__(exp, env, suffix)
        self.raw_feedback: list[UnprocessedFeedback] = []
        self.feedback: list[StandardizedFeedback] = []

        # Local CSV backup logger so local session files & /retrieve_logs always work
        self._csv_backup = CSVLogger(exp, env, suffix)
        self._csv_backup.logger_id = self.logger_id

        # Google Sheets specific configurations
        self.credentials_file = resolve_google_credentials_file(credentials_file) or (
            credentials_file or "google-ouath-client.json"
        )
        self.spreadsheet_name = (
            spreadsheet_name
            or os.environ.get("GOOGLE_SHEETS_SPREADSHEET_NAME")
            or f"Survey_Results_{self.logger_id}"
        )

        # Initialization state tracking
        self.init_complete = asyncio.Event()
        self.client = None
        self.spreadsheet = None
        self.worksheet_name = "processed_feedback"
        self.raw_worksheet_name = "raw_feedback"

        # Caches for feedback received before initialization completes
        self.feedback_cache = []
        self.raw_feedback_cache = []

        # Start async initialization only when an experiment/session is active
        self._init_task = None
        if exp is not None or env is not None:
            self._init_task = asyncio.create_task(self._init_google_sheets_async())
            background_tasks.add(self._init_task)
        else:
            self.init_complete.set()

    async def _init_google_sheets_async(self):
        """Initialize Google Sheets client asynchronously and create spreadsheet if needed."""
        try:
            loop = asyncio.get_event_loop()

            def init_client():
                try:
                    client = authenticate_gspread_client(self.credentials_file)

                    spreadsheet_id = os.environ.get("GOOGLE_SHEETS_SPREADSHEET_ID", "").strip()
                    if spreadsheet_id:
                        spreadsheet = client.open_by_key(spreadsheet_id)
                    else:
                        try:
                            spreadsheet = client.open(self.spreadsheet_name)
                        except SpreadsheetNotFound:
                            print("Spreadsheet not found, creating a new one...", self.spreadsheet_name)
                            spreadsheet = client.create(self.spreadsheet_name)

                    worksheet_list = [ws.title for ws in spreadsheet.worksheets()]

                    if self.worksheet_name not in worksheet_list:
                        spreadsheet.add_worksheet(title=self.worksheet_name, rows=1000, cols=50)

                    if self.raw_worksheet_name not in worksheet_list:
                        spreadsheet.add_worksheet(title=self.raw_worksheet_name, rows=1000, cols=50)

                    share_email = os.getenv("GOOGLE_SHEETS_SHARE_EMAIL")
                    if share_email:
                        spreadsheet.share(share_email, perm_type="user", role="writer")

                    return client, spreadsheet
                except Exception as e:
                    print(f"Error in thread initializing Google Sheets: {e}")
                    return None, None

            self.client, self.spreadsheet = await loop.run_in_executor(None, init_client)

            if self.client and self.spreadsheet:
                if self.feedback_cache:
                    for feedback_item in self.feedback_cache:
                        self.feedback.append(feedback_item)
                    self.feedback_cache = []
                    await self.dump()

                if self.raw_feedback_cache:
                    for raw_item in self.raw_feedback_cache:
                        self.raw_feedback.append(raw_item)
                    self.raw_feedback_cache = []
                    await self.dump_raw()

            self.init_complete.set()

        except Exception as e:
            print(f"Error in async Google Sheets initialization: {e}")
            self.init_complete.set()

    async def reset(
        self,
        exp: Experiment,
        env: Environment,
        suffix: str = None,
        custom_logger_id: str | None = None,
    ) -> str:
        """Resets the logger asynchronously and returns the new logger ID."""
        if getattr(self, "_init_task", None) is not None and not self._init_task.done():
            self._init_task.cancel()
            try:
                await asyncio.wait_for(self._init_task, timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

        await super().reset(exp, env, suffix, custom_logger_id=custom_logger_id)
        await self._csv_backup.reset(exp, env, suffix, custom_logger_id=self.logger_id)

        self.spreadsheet_name = (
            os.environ.get("GOOGLE_SHEETS_SPREADSHEET_NAME") or f"Survey_Results_{self.logger_id}"
        )
        self.init_complete = asyncio.Event()
        self.client = None
        self.spreadsheet = None
        self.feedback = []
        self.raw_feedback = []
        self.feedback_cache = []
        self.raw_feedback_cache = []

        self._init_task = asyncio.create_task(self._init_google_sheets_async())
        background_tasks.add(self._init_task)

        return self.logger_id

    def log(self, feedback: StandardizedFeedback):
        """Logs standardized feedback to local CSV backup and asynchronously to Google Sheets."""
        try:
            self._csv_backup.log(feedback)
        except Exception as exc:
            print(f"[GoogleSheetsLogger] CSV backup log failed: {exc}")

        if not self.init_complete.is_set():
            self.feedback_cache.append(feedback)
        else:
            self.feedback.append(feedback)
            _task = asyncio.create_task(self.dump())
            background_tasks.add(_task)

    def read(self) -> list[StandardizedFeedback]:
        return self.feedback + self.feedback_cache

    def log_raw(self, feedback: UnprocessedFeedback) -> None:
        """Logs raw feedback to local CSV backup and asynchronously to Google Sheets."""
        try:
            self._csv_backup.log_raw(feedback)
        except Exception as exc:
            print(f"[GoogleSheetsLogger] CSV backup log_raw failed: {exc}")

        if not self.init_complete.is_set():
            self.raw_feedback_cache.append(feedback)
        else:
            self.raw_feedback.append(feedback)
            _task = asyncio.create_task(self.dump_raw())
            background_tasks.add(_task)

    def read_raw(self) -> list[UnprocessedFeedback]:
        return self.raw_feedback + self.raw_feedback_cache

    async def dump(self) -> None:
        """Dumps the processed feedback to Google Sheets."""
        if not self.client or not self.spreadsheet or len(self.feedback) == 0:
            return

        batch = list(self.feedback)
        self.feedback = []

        try:
            loop = asyncio.get_event_loop()

            def append_to_sheet():
                try:
                    worksheet = self.spreadsheet.worksheet(self.worksheet_name)
                    existing_values = worksheet.get_all_values()
                    if not existing_values:
                        fb_dict = batch[0].model_dump()
                        headers = list(fb_dict.keys())
                        worksheet.append_row(headers)

                    rows_to_append = []
                    for feedback in batch:
                        fb_dict = feedback.model_dump()
                        row = [str(fb_dict[key]) for key in fb_dict.keys()]
                        rows_to_append.append(row)

                    if rows_to_append:
                        worksheet.append_rows(rows_to_append)

                    return True
                except Exception as e:
                    print(f"Error writing to Google Sheets in thread: {e}")
                    return False

            success = await loop.run_in_executor(None, append_to_sheet)
            if not success:
                self.feedback = batch + self.feedback

        except Exception as e:
            print(f"Error in async dump to Google Sheets: {e}")
            self.feedback = batch + self.feedback

    async def dump_raw(self) -> None:
        """Dumps the raw feedback to Google Sheets."""
        if not self.client or not self.spreadsheet or len(self.raw_feedback) == 0:
            return

        batch = list(self.raw_feedback)
        self.raw_feedback = []

        try:
            loop = asyncio.get_event_loop()

            def append_raw_to_sheet():
                try:
                    worksheet = self.spreadsheet.worksheet(self.raw_worksheet_name)
                    existing_values = worksheet.get_all_values()
                    if not existing_values:
                        fb_dict = batch[0].model_dump()
                        headers = list(fb_dict.keys())
                        worksheet.append_row(headers)

                    rows_to_append = []
                    for feedback in batch:
                        fb_dict = feedback.model_dump()
                        row = [str(fb_dict[key]) for key in fb_dict.keys()]
                        rows_to_append.append(row)

                    if rows_to_append:
                        worksheet.append_rows(rows_to_append)

                    return True
                except Exception as e:
                    print(f"Error writing raw feedback to Google Sheets in thread: {e}")
                    return False

            success = await loop.run_in_executor(None, append_raw_to_sheet)
            if not success:
                self.raw_feedback = batch + self.raw_feedback

        except Exception as e:
            print(f"Error in async dump_raw to Google Sheets: {e}")
            self.raw_feedback = batch + self.raw_feedback


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Authenticate Google Sheets OAuth client and cache token.json")
    parser.add_argument("--credentials", default=None, help="Path to Google OAuth client or service account JSON")
    parser.add_argument("--auth", action="store_true", help="Run interactive OAuth login flow and save token.json")
    args = parser.parse_args()

    cred_path = resolve_google_credentials_file(args.credentials)
    if not cred_path:
        raise SystemExit("No Google credentials file found (expected google-ouath-client.json or google-oauth-client.json).")
    print(f"Authenticating using credentials file: {cred_path}")
    client = authenticate_gspread_client(cred_path)
    print("Successfully authenticated Google Sheets client!")
    token_out_path = os.environ.get("GOOGLE_OAUTH_TOKEN_FILE", "token.json")
    if os.path.isfile(token_out_path):
        with open(token_out_path, "rb") as tf:
            b64_token = base64.b64encode(tf.read()).decode("ascii")
        print(f"\nCached authorized user token written to: {token_out_path}")
        print("\nTo activate Google Sheets logging in GitLab CI / Kubernetes:")
        print("  1. Go to your GitLab deployment repo -> Settings -> CI/CD -> Variables")
        print("  2. Add variable Key: GOOGLE_SHEETS_CREDENTIALS")
        print("  3. Paste either the raw JSON contents of token.json OR this single-line Base64 value:\n")
        print(b64_token)
        print()

