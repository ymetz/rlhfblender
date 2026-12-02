from __future__ import annotations

import asyncio
import functools
import http.server
import os
import threading
from concurrent.futures import Future
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image


_LOCAL_DIST_SERVER_LOCK = threading.Lock()
_LOCAL_DIST_SERVER: http.server.ThreadingHTTPServer | None = None
_LOCAL_DIST_PORT: int | None = None


def _ensure_local_dash_dist_url(ui_mode: str = "gym") -> str | None:
    """Start a lightweight background HTTP server for `dash-rl-env/dist` if available."""
    global _LOCAL_DIST_SERVER, _LOCAL_DIST_PORT
    dist_dir = Path(__file__).resolve().parents[2] / "dash-rl-env" / "dist"
    if not (dist_dir / "index.html").is_file():
        return None

    with _LOCAL_DIST_SERVER_LOCK:
        if _LOCAL_DIST_SERVER is None:

            class _QuietHandler(http.server.SimpleHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                    pass

            handler = functools.partial(_QuietHandler, directory=str(dist_dir))
            _LOCAL_DIST_SERVER = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            _LOCAL_DIST_PORT = int(_LOCAL_DIST_SERVER.server_address[1])
            thread = threading.Thread(
                target=_LOCAL_DIST_SERVER.serve_forever,
                name="dash-local-dist-server",
                daemon=True,
            )
            thread.start()

        return f"http://127.0.0.1:{_LOCAL_DIST_PORT}?ui={ui_mode}"


class _DashRuntime:
    """Runs Playwright async API on a dedicated event loop thread."""

    def __init__(
        self,
        *,
        url: str,
        headless: bool,
        rl_config: dict[str, Any] | None = None,
        viewport_width: int = 768,
        viewport_height: int = 768,
    ) -> None:
        self.url = url
        self.resolved_url = url
        self.headless = headless
        self.rl_config = rl_config
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._startup_error: Exception | None = None

        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None

    def start(self, timeout: float = 45.0) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._thread_main, name="dash-playwright-runtime", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=timeout):
            raise TimeoutError("Timed out while starting Dash Playwright runtime")
        if self._startup_error is not None:
            raise RuntimeError(f"Failed to start Dash Playwright runtime: {self._startup_error}") from self._startup_error

    def _thread_main(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._ainit())
        except Exception as exc:
            self._startup_error = exc
            self._ready.set()
            return
        self._ready.set()
        self._loop.run_forever()

    @staticmethod
    def _candidate_urls(url: str) -> list[str]:
        candidates = [url]
        if "127.0.0.1" in url:
            candidates.append(url.replace("127.0.0.1", "localhost"))
        elif "localhost" in url:
            candidates.append(url.replace("localhost", "127.0.0.1"))

        deduped: list[str] = []
        for candidate in candidates:
            if candidate not in deduped:
                deduped.append(candidate)
        return deduped

    async def _ainit(self) -> None:
        from playwright.async_api import async_playwright

        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=self.headless)
        self._context = await self._browser.new_context(
            viewport={"width": self.viewport_width, "height": self.viewport_height}
        )

        # Init scripts execute source text; a bare arrow function would never run.
        await self._context.add_init_script("window.localStorage.setItem('dash_WelcomeModal', 'hide');")

        self._page = await self._context.new_page()

        # Some setups expose only one loopback hostname. Try both localhost and 127.0.0.1,
        # then fall back to serving built `dash-rl-env/dist` locally when available.
        last_error: Exception | None = None
        tried_urls = self._candidate_urls(self.url)
        retries_per_url = 30 if os.environ.get("DASH_PLAYER_URL") else 3
        for candidate in tried_urls:
            for _ in range(retries_per_url):
                try:
                    await self._page.goto(candidate, wait_until="domcontentloaded")
                    self.resolved_url = candidate
                    last_error = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    await asyncio.sleep(0.2)
            if last_error is None:
                break

        if last_error is not None:
            fallback_url = _ensure_local_dash_dist_url(ui_mode=os.environ.get("DASH_UI_MODE") or "gym")
            if fallback_url:
                tried_urls.append(fallback_url)
                try:
                    await self._page.goto(fallback_url, wait_until="domcontentloaded")
                    self.resolved_url = fallback_url
                    last_error = None
                except Exception as exc:  # noqa: BLE001
                    last_error = exc

        if last_error is not None:
            tried = ", ".join(tried_urls)
            raise RuntimeError(
                f"Could not reach Dash player. Tried URLs: {tried}. "
                "Make sure `npm run preview` or `npm run dev` is running and DASH_PLAYER_URL matches it."
            ) from last_error

        await self._page.wait_for_function(
            "window.simulator && typeof window.simulator.envReset === 'function' && typeof window.simulator.envStep === 'function'"
        )

        # Dismiss any welcome modal after the simulator has finished initializing.
        await self._page.evaluate(
            """
            () => {
                window.localStorage.setItem('dash_WelcomeModal', 'hide');
                const modal = document.getElementById('welcome-modal');
                if (modal) modal.classList.remove('is-active');
            }
            """
        )

        if self.rl_config:
            await self._page.evaluate("(cfg) => window.simulator.setRLConfig(cfg)", self.rl_config)

    def _submit(self, coro: Any, timeout: float = 30.0) -> Any:
        if self._loop is None:
            raise RuntimeError("Dash runtime loop is not running")
        future: Future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    def env_reset(self, options: dict[str, Any]) -> dict[str, Any]:
        return self._submit(
            self._page.evaluate(
                """
                (opts) => {
                    const sim = window.simulator;
                    const res = sim.envReset(opts || {});
                    const hasStation = opts && opts.startStation !== undefined && opts.startStation !== null;
                    const hasLat = opts && opts.startLatitude !== undefined && opts.startLatitude !== null;
                    const hasHeading = opts && opts.startHeadingOffset !== undefined && opts.startHeadingOffset !== null;
                    const hasSpeed = opts && opts.initialSpeed !== undefined && opts.initialSpeed !== null;
                    if ((hasStation || hasLat || hasHeading || hasSpeed) && sim.editor && sim.editor.lanePath && sim.editor.lanePath.anchors.length > 1) {
                        const targetStation = hasStation ? Math.max(0, Number(opts.startStation) || 0) : 0;
                        const samples = sim.editor.lanePath.sampleStations(targetStation, 1, 0);
                        const sample = samples && samples[0] ? samples[0] : null;
                        if (sample) {
                            const defaultLat = (sim.pathPlannerConfigEditor?.config?.roadWidth || 7.4) / 4 * (Math.sign(sim.editor.lanePreference) || 1);
                            const lat = hasLat ? (Number(opts.startLatitude) || 0) : defaultLat;
                            const nx = -Math.sin(sample.rot);
                            const ny = Math.cos(sample.rot);
                            const headingOffset = hasHeading ? (Number(opts.startHeadingOffset) || 0) : 0;
                            sim.aroundAnchorIndex = null;
                            sim.car.setPose(sample.pos.x + nx * lat, sample.pos.y + ny * lat, sample.rot + headingOffset);
                            sim.car.velocity = hasSpeed ? Number(opts.initialSpeed) : sim.editor.initialSpeed;
                            sim.car.wheelAngle = 0;
                            if (typeof sim._resetChaseCamera === 'function') sim._resetChaseCamera();
                            if (typeof sim._resetTopDownCamera === 'function') sim._resetTopDownCamera();
                            const laneInfo = sim._laneInfoForPose ? sim._laneInfoForPose() : null;
                            sim.rlLastStation = laneInfo ? (Number(laneInfo.station) || targetStation) : targetStation;
                            sim.rlLastSteer = 0;
                            sim.rlEpisodeStep = 0;
                        }
                    }
                    if (sim.renderer && sim.scene && sim.camera) {
                        sim.renderer.render(sim.scene, sim.camera);
                    }
                    const obs = sim._buildObservation();
                    const pos = sim.car && sim.car.position ? { carX: Number(sim.car.position.x), carY: Number(sim.car.position.y) } : {};
                    return {
                        observation: obs,
                        info: Object.assign({}, (res && res.info) || {}, pos)
                    };
                }
                """,
                options,
            )
        )

    def env_step(self, payload: dict[str, Any]) -> dict[str, Any]:
        step_opts = self.rl_config or {}
        return self._submit(
            self._page.evaluate(
                """
                ({ action, opts }) => {
                    const sim = window.simulator;
                    if (sim.rlConfig && opts) {
                        Object.assign(sim.rlConfig, opts);
                    }
                    const res = sim.envStep(action, opts || {});
                    if (sim.renderer && sim.scene && sim.camera) {
                        sim.renderer.render(sim.scene, sim.camera);
                    }
                    const pos = sim.car && sim.car.position ? { carX: Number(sim.car.position.x), carY: Number(sim.car.position.y) } : {};
                    return Object.assign({}, res, { info: Object.assign({}, (res && res.info) || {}, pos) });
                }
                """,
                {"action": payload, "opts": step_opts},
            )
        )

    def capture_state_snapshot(self) -> dict[str, Any] | None:
        return self._submit(
            self._page.evaluate(
                """
                () => {
                    if (!window.simulator || typeof window.simulator._captureStateSnapshot !== 'function') {
                        return null;
                    }
                    return window.simulator._captureStateSnapshot();
                }
                """
            )
        )

    def restore_state_snapshot(
        self,
        snapshot: dict[str, Any] | None,
        reset_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if snapshot is None and reset_options:
            return self.env_reset(reset_options)
        return self._submit(
            self._page.evaluate(
                """
                ({ snapshot, resetOptions }) => {
                    const sim = window.simulator;
                    if (resetOptions && Object.keys(resetOptions).length > 0) {
                        sim.envReset(resetOptions);
                    }
                    if (snapshot && typeof sim._applyStateSnapshot === 'function') {
                        sim._applyStateSnapshot(snapshot);
                        sim.pauseScenario();
                        sim.rlEpisodeStep = 0;
                        sim.rlLastSteer = 0;
                        const laneInfo = sim._laneInfoForPose ? sim._laneInfoForPose() : null;
                        sim.rlLastStation = laneInfo ? (Number(laneInfo.station) || 0) : 0;
                    } else if (resetOptions) {
                        const opts = resetOptions;
                        const hasStation = opts.startStation !== undefined && opts.startStation !== null;
                        const hasLat = opts.startLatitude !== undefined && opts.startLatitude !== null;
                        const hasSpeed = opts.initialSpeed !== undefined && opts.initialSpeed !== null;
                        if ((hasStation || hasLat || hasSpeed) && sim.editor && sim.editor.lanePath && sim.editor.lanePath.anchors.length > 1) {
                            const targetStation = hasStation ? Math.max(0, Number(opts.startStation) || 0) : 0;
                            const samples = sim.editor.lanePath.sampleStations(targetStation, 1, 0);
                            const sample = samples && samples[0] ? samples[0] : null;
                            if (sample) {
                                const defaultLat = (sim.pathPlannerConfigEditor?.config?.roadWidth || 7.4) / 4 * (Math.sign(sim.editor.lanePreference) || 1);
                                const lat = hasLat ? (Number(opts.startLatitude) || 0) : defaultLat;
                                sim.aroundAnchorIndex = null;
                                sim.car.setPose(sample.pos.x - Math.sin(sample.rot) * lat, sample.pos.y + Math.cos(sample.rot) * lat, sample.rot);
                                sim.car.velocity = hasSpeed ? Number(opts.initialSpeed) : sim.editor.initialSpeed;
                                sim.car.wheelAngle = 0;
                                if (typeof sim._resetChaseCamera === 'function') sim._resetChaseCamera();
                                if (typeof sim._resetTopDownCamera === 'function') sim._resetTopDownCamera();
                                const laneInfo = sim._laneInfoForPose ? sim._laneInfoForPose() : null;
                                sim.rlLastStation = laneInfo ? (Number(laneInfo.station) || targetStation) : targetStation;
                                sim.rlEpisodeStep = 0;
                            }
                        }
                    }
                    if (sim.renderer && sim.scene && sim.camera) {
                        sim.renderer.render(sim.scene, sim.camera);
                    }
                    return {
                        observation: sim._buildObservation(),
                        info: { mode: sim.carControllerMode }
                    };
                }
                """,
                {"snapshot": snapshot, "resetOptions": reset_options or {}},
            )
        )

    def screenshot_png(self) -> bytes:
        return self._submit(self._page.screenshot(type="png"))

    def close(self, timeout: float = 20.0) -> None:
        if self._loop is None:
            return

        async def _aclose() -> None:
            if self._context is not None:
                await self._context.close()
                self._context = None
            if self._browser is not None:
                await self._browser.close()
                self._browser = None
            if self._playwright is not None:
                await self._playwright.stop()
                self._playwright = None

        try:
            self._submit(_aclose(), timeout=timeout)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=timeout)
            self._thread = None
            self._loop = None


class DashDrivingGymEnv(gym.Env):
    """
    Gymnasium wrapper around a Dash iframe/player runtime exposed through
    `window.simulator.envReset` and `window.simulator.envStep`.
    """

    metadata = {"render_modes": ["human", "none", "rgb_array"], "render_fps": 20}

    def __init__(
        self,
        url: str | None = None,
        render_mode: str = "none",
        headless: bool | None = None,
        default_reset_options: dict[str, Any] | None = None,
        rl_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        if render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode={render_mode}")

        self.render_mode = render_mode
        ui_mode = os.environ.get("DASH_UI_MODE") or "gym"
        player_url = url or os.environ.get("DASH_PLAYER_URL", "http://localhost:5173")
        url_parts = urlsplit(player_url)
        query = parse_qsl(url_parts.query, keep_blank_values=True)
        if not any(key == "ui" for key, _ in query):
            # Keep simulator controls below the rendered scene, out of the camera view.
            query.append(("ui", ui_mode))
            player_url = urlunsplit(url_parts._replace(query=urlencode(query)))
        self.url = player_url

        # Keep browser headless for non-human modes by default.
        self.headless = (render_mode != "human") if headless is None else headless
        self.default_reset_options = default_reset_options or {
            "scenarioName": "rough_road",
            "startMode": "manual",
            "clearRecording": True,
        }
        default_rl_cfg: dict[str, Any] = {
            "dt": 1.0 / 60.0,
            "actionRepeat": 3,
            "maxSteps": 2000,
        }
        if isinstance(rl_config, dict):
            default_rl_cfg.update(rl_config)
        self._rl_config = default_rl_cfg

        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._runtime: _DashRuntime | None = None

        # [steer, gas, brake]
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # [speed, steering, station, latitude, heading_error, curvature, nearest_obstacle_distance, offroad, collision, sim_time]
        self.observation_space = spaces.Box(
            low=np.array([-np.inf, -np.pi, -np.inf, -np.inf, -np.pi, -np.inf, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([np.inf, np.pi, np.inf, np.inf, np.pi, np.inf, np.inf, 1.0, 1.0, np.inf], dtype=np.float32),
            dtype=np.float32,
        )

        self._last_obs = np.zeros((10,), dtype=np.float32)

    @property
    def page(self):
        if self._page is None:
            raise RuntimeError("Dash driving runtime is not initialized")
        return self._page

    def _ensure_runtime(self) -> None:
        if self._runtime is not None:
            return
        self._runtime = _DashRuntime(url=self.url, headless=self.headless, rl_config=self._rl_config)
        self._runtime.start()

    @staticmethod
    def _obs_to_array(obs: dict[str, Any]) -> np.ndarray:
        nearest = obs.get("nearestObstacleDistance")
        if nearest is None:
            nearest = 1e6

        return np.array(
            [
                float(obs.get("speed", 0.0)),
                float(obs.get("steering", 0.0)),
                float(obs.get("station", 0.0)),
                float(obs.get("latitude", 0.0)),
                float(obs.get("headingError", 0.0)),
                float(obs.get("curvature", 0.0)),
                float(nearest),
                1.0 if bool(obs.get("offroad", False)) else 0.0,
                1.0 if bool(obs.get("collision", False)) else 0.0,
                float(obs.get("time", 0.0)),
            ],
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._ensure_runtime()

        reset_options = dict(self.default_reset_options)
        if options:
            reset_options.update(options)
        self._current_reset_options = dict(reset_options)

        result = self._runtime.env_reset(reset_options)
        self._last_obs = self._obs_to_array(result.get("observation", {}))
        info = result.get("info", {}) if isinstance(result, dict) else {}
        if "scenarioName" in reset_options:
            info = {**info, "scenarioName": reset_options["scenarioName"]}
        return self._last_obs.copy(), info

    def step(self, action):
        self._ensure_runtime()
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        payload = {"steer": float(action[0]), "gas": float(action[1]), "brake": float(action[2])}
        result = self._runtime.env_step(payload)

        self._last_obs = self._obs_to_array(result.get("observation", {}))
        reward = float(result.get("reward", 0.0))
        terminated = bool(result.get("terminated", False))
        truncated = bool(result.get("truncated", False))
        info = result.get("info", {})
        return self._last_obs.copy(), reward, terminated, truncated, info

    def save_state(self):
        snapshot = None
        if self._runtime is not None:
            try:
                snapshot = self._runtime.capture_state_snapshot()
            except Exception:
                snapshot = None
        return {
            "observation": self._last_obs.copy(),
            "reset_options": dict(getattr(self, "_current_reset_options", self.default_reset_options)),
            "simulator_snapshot": snapshot,
        }

    def get_state(self):
        # Used by SaveResetEnvWrapper to avoid deepcopy of environment internals.
        return self.save_state()

    def load_state(self, state):
        if isinstance(state, dict) and ("simulator_snapshot" in state or "reset_options" in state):
            self._ensure_runtime()
            reset_opts = dict(state.get("reset_options") or self.default_reset_options)
            self._current_reset_options = dict(reset_opts)
            snapshot = state.get("simulator_snapshot")
            try:
                result = self._runtime.restore_state_snapshot(snapshot=snapshot, reset_options=reset_opts)
                saved_obs = state.get("observation")
                if saved_obs is not None and snapshot is not None:
                    self._last_obs = np.asarray(saved_obs, dtype=np.float32).copy()
                else:
                    self._last_obs = self._obs_to_array(result.get("observation", {}))
                return self._last_obs.copy()
            except Exception:
                pass
        obs = state.get("observation") if isinstance(state, dict) else None
        if obs is not None:
            self._last_obs = np.asarray(obs, dtype=np.float32)
        return self._last_obs.copy()

    def set_state(self, state):
        # Used by SaveResetEnvWrapper.
        return self.load_state(state)

    def __getstate__(self):
        """
        Make env deepcopy/pickle safe by excluding non-serializable runtime handles.
        """
        state = self.__dict__.copy()
        state["_runtime"] = None
        state["_playwright"] = None
        state["_browser"] = None
        state["_context"] = None
        state["_page"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def render(self):
        if self.render_mode == "none":
            return None

        self._ensure_runtime()
        try:
            png_bytes = self._runtime.screenshot_png()
            img = Image.open(BytesIO(png_bytes)).convert("RGB")
            return np.asarray(img, dtype=np.uint8)
        except Exception:
            # Keep downstream recorders robust if screenshots fail transiently.
            return np.zeros((480, 640, 3), dtype=np.uint8)

    def close(self) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None
        self._context = None
        self._browser = None
        self._playwright = None
        self._page = None


def register_dash_driving_envs() -> None:
    """Idempotently register the Dash driving Gymnasium environment."""
    if "dash-driving-v0" not in gym.envs.registry:
        gym.register(
            id="dash-driving-v0",
            entry_point="rlhfblender.data_collection.dash_driving_gym_env:DashDrivingGymEnv",
            max_episode_steps=400,
        )


register_dash_driving_envs()
