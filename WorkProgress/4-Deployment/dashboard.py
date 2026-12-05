import codecs
import ipaddress
import json
import math
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import psutil
from flask import Flask, jsonify, render_template, request


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress"))
from configuration import CONFIG_DIR, ConfigStore

DASHBOARD_DIR = Path(__file__).resolve().parent
LEGACY_DATABASE_PATH = DASHBOARD_DIR / "dashboard.sqlite3"
DATABASE_PATH = DASHBOARD_DIR / "Logs" / "dashboard.sqlite3"
DASHBOARD_PORT = 5012

STAGES = {
    "crawler": [PROJECT_ROOT / "WorkProgress" / "0-Web Crawler" / "wikisource_crawler.py"],
    "pretraining": [PROJECT_ROOT / "WorkProgress" / "1-Training" / "main.py"],
    "pretraining_v1_5": [PROJECT_ROOT / "WorkProgress" / "1-Training" / "train_v1_5.py"],
    "sft": [PROJECT_ROOT / "WorkProgress" / "2-SFT" / "train_sft.py"],
    "sft_v1_5": [PROJECT_ROOT / "WorkProgress" / "2-SFT" / "train_sft_v1_5.py"],
    "rlhf": [
        PROJECT_ROOT / "WorkProgress" / "3-RLHF" / "collect_preferences.py",
        PROJECT_ROOT / "WorkProgress" / "3-RLHF" / "train_reward_model.py",
        PROJECT_ROOT / "WorkProgress" / "3-RLHF" / "train_ppo.py",
    ],
    "rlhf_v1_5": [
        PROJECT_ROOT / "WorkProgress" / "3-RLHF" / "collect_preferences.py",
        PROJECT_ROOT / "WorkProgress" / "3-RLHF" / "train_reward_model.py",
        PROJECT_ROOT / "WorkProgress" / "3-RLHF" / "train_ppo.py",
    ],
    "deployment": [PROJECT_ROOT / "WorkProgress" / "4-Deployment" / "app.py"],
}
STAGE_CONFIG_KEYS = {
    "crawler": "crawler",
    "pretraining": "pretraining",
    "pretraining_v1_5": "pretraining_v1_5",
    "sft": "sft",
    "sft_v1_5": "sft_v1_5",
    "rlhf": "rlhf",
    "rlhf_v1_5": "rlhf_v1_5",
    "deployment": "deployment",
}


def _is_within_root(path):
    try:
        path.resolve().relative_to(PROJECT_ROOT.resolve())
        return True
    except ValueError:
        return False


def validate_config(candidate, reference):
    if not isinstance(candidate, dict) or set(candidate) != set(reference):
        raise ValueError("The configuration must keep the existing sections and parameter names.")

    positive_values = {
        "batch_size",
        "gradient_accumulation_steps",
        "eval_batches",
        "checkpoint_interval_steps",
        "logging_interval_steps",
        "warmup_steps",
        "context_length",
        "stride",
        "embedding_dim",
        "num_heads",
        "num_layers",
        "epochs",
        "max_batches",
        "sample_max_new_tokens",
        "sample_top_k",
        "top_k",
        "max_examples",
        "max_new_tokens",
        "rollouts_per_epoch",
        "ppo_epochs",
        "learning_rate",
        "epsilon",
        "temperature",
        "sample_temperature",
        "request_delay_seconds",
        "max_chapters_per_work",
        "max_download_bytes",
        "wikisource_timeout_seconds",
        "wikisource_retries",
        "wikisource_retry_delay_seconds",
        "gutendex_retries",
        "gutendex_download_timeout_seconds",
        "gutendex_download_retry_delay_seconds",
        "gutendex_api_timeout_seconds",
        "gutendex_api_retry_delay_seconds",
        "gutendex_random_max_page",
        "rate_limit_cooldown_seconds",
        "gutendex_failure_cooldown_seconds",
        "port",
    }

    def validate_value(value, expected, key):
        if isinstance(expected, dict):
            if not isinstance(value, dict) or set(value) != set(expected):
                raise ValueError(f"{key} must keep its existing parameter names.")
            for child_key, child_expected in expected.items():
                validate_value(value[child_key], child_expected, child_key)
            return
        if isinstance(expected, list):
            if not isinstance(value, list) or len(value) != len(expected):
                raise ValueError(f"{key} must be a list with {len(expected)} values.")
            for child_value, child_expected in zip(value, expected):
                validate_value(child_value, child_expected, key)
            return
        if isinstance(expected, bool):
            valid = isinstance(value, bool)
        elif isinstance(expected, int):
            valid = isinstance(value, int) and not isinstance(value, bool)
        elif isinstance(expected, float):
            valid = isinstance(value, (int, float)) and not isinstance(value, bool)
        else:
            valid = isinstance(value, type(expected))
        if not valid:
            raise ValueError(f"{key} has an invalid value type.")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"{key} must be a finite number.")
            if key in positive_values and value <= 0:
                raise ValueError(f"{key} must be greater than zero.")
            if key == "num_workers" and value < 0:
                raise ValueError("num_workers cannot be negative.")
            if key == "dropout" and not 0 <= value < 1:
                raise ValueError("dropout must be in the range [0, 1).")
            if key == "min_lr_ratio" and not 0 <= value < 1:
                raise ValueError("min_lr_ratio must be in the range [0, 1).")
            if key == "warmup_ratio" and not 0 < value < 1:
                raise ValueError("warmup_ratio must be in the range (0, 1).")
            if key == "repetition_penalty" and value < 1:
                raise ValueError("repetition_penalty must be at least 1.")
            if key in {"clip_range"} and not 0 < value < 1:
                raise ValueError(f"{key} must be in the range (0, 1).")
            if key in {"gamma", "gae_lambda"} and not 0 <= value <= 1:
                raise ValueError(f"{key} must be in the range [0, 1].")
            if key == "sentence_stop_after" and value < 0:
                raise ValueError("sentence_stop_after cannot be negative.")
            if key == "port" and not 1 <= value <= 65535:
                raise ValueError("port must be between 1 and 65535.")
            if key == "port" and value == DASHBOARD_PORT:
                raise ValueError(f"The chat website cannot use the dashboard's port {DASHBOARD_PORT}.")
            if key in {
                "weight_decay",
                "kl_coefficient",
                "entropy_coefficient",
                "value_coefficient",
            } and value < 0:
                raise ValueError(f"{key} cannot be negative.")
            if key == "betas" and not 0 <= value < 1:
                raise ValueError("Each beta must be in the range [0, 1).")
        if isinstance(value, str) and "path" in key.lower():
            if not value.strip():
                raise ValueError(f"{key} cannot be empty.")
            path = Path(value)
            if not _is_within_root(path if path.is_absolute() else PROJECT_ROOT / path):
                raise ValueError(f"{key} must resolve to a path inside the project directory.")
        if key == "loss_weighting" and value not in {"tokens", "examples"}:
            raise ValueError("loss_weighting must be 'tokens' or 'examples'.")

    for section, section_config in reference.items():
        validate_value(candidate[section], section_config, section)
    if candidate["pretraining"]["embedding_dim"] % candidate["pretraining"]["num_heads"]:
        raise ValueError("pretraining embedding_dim must be divisible by num_heads.")
    if candidate["pretraining_v1_5"]["embedding_dim"] % candidate["pretraining_v1_5"]["num_heads"]:
        raise ValueError("pretraining_v1_5 embedding_dim must be divisible by num_heads.")
    return candidate


@contextmanager
def _connect(database_path):
    connection = sqlite3.connect(database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _initialize_database(database_path, legacy_path=None):
    database_path.parent.mkdir(parents=True, exist_ok=True)
    if legacy_path is not None and legacy_path.is_file() and not database_path.exists():
        temporary_path = database_path.with_suffix(".sqlite3.migrating")
        try:
            with closing(sqlite3.connect(legacy_path.resolve().as_uri() + "?mode=ro", uri=True)) as source:
                with closing(sqlite3.connect(temporary_path)) as destination:
                    source.backup(destination)
            os.replace(temporary_path, database_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    with _connect(database_path) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stage TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                return_code INTEGER
            );
            CREATE TABLE IF NOT EXISTS run_logs (
                run_id INTEGER NOT NULL REFERENCES runs(id),
                sequence INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (run_id, sequence)
            );
            """
        )


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


class WorkflowManager:
    def __init__(self, database_path, config_path=CONFIG_DIR, legacy_database_path=None):
        self.database_path = database_path
        self.config_store = ConfigStore(config_path)
        self.lock = threading.RLock()
        self.active_run_id = None
        self.process = None
        self.stop_requested = False
        self.worker = None
        self.deployment_url = None
        _initialize_database(database_path, legacy_database_path)

    def _commands_for_stage(self, stage, resume=False):
        commands = []
        if stage in {"rlhf", "rlhf_v1_5"}:
            preflight = [sys.executable, "-u", str(STAGES[stage][-1]), "--validate-only"]
            if stage == "rlhf_v1_5":
                preflight.extend(["--version", "v1_5"])
            commands.append(preflight)
        for script in STAGES[stage]:
            command = [sys.executable, "-u", str(script)]
            if stage == "rlhf_v1_5":
                command.extend(["--version", "v1_5"])
            if stage == "pretraining_v1_5" and resume:
                config = self.config_store.read()[stage]
                checkpoint = Path(config["checkpoint_path"])
                if not checkpoint.is_absolute():
                    checkpoint = PROJECT_ROOT / checkpoint
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"Latest checkpoint not found: {checkpoint}")
                command.extend(["--resume", str(checkpoint)])
            if stage == "sft_v1_5" and resume:
                config = self.config_store.read()[stage]
                checkpoint = Path(config.get("latest_checkpoint_path", config["output_path"]))
                if not checkpoint.is_absolute():
                    checkpoint = PROJECT_ROOT / checkpoint
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"Latest checkpoint not found: {checkpoint}")
                command.append("--resume")
            if stage == "deployment":
                config = self.config_store.read()["deployment"]
                command.extend(
                    [
                        "--port",
                        str(config["port"]),
                        "--max-new-tokens",
                        str(config["max_new_tokens"]),
                        "--sentence-stop-after",
                        str(config["sentence_stop_after"]),
                    ]
                )
            commands.append(command)
        return commands

    def _log(self, run_id, text):
        if not text:
            return
        with _connect(self.database_path) as connection:
            sequence = connection.execute(
                "SELECT COALESCE(MAX(sequence), 0) + 1 FROM run_logs WHERE run_id = ?",
                (run_id,),
            ).fetchone()[0]
            connection.execute(
                "INSERT INTO run_logs (run_id, sequence, created_at, text) VALUES (?, ?, ?, ?)",
                (run_id, sequence, _utc_now(), text),
            )

    def start(self, stage, resume=False):
        if stage not in STAGES:
            raise ValueError("Unknown workflow stage.")
        if not isinstance(resume, bool) or (resume and stage not in {"pretraining_v1_5", "sft_v1_5"}):
            raise ValueError("Resume is only supported for v1.5 pretraining and SFT.")
        commands = self._commands_for_stage(stage, resume)
        for command in commands:
            script = Path(command[2])
            if not script.is_file():
                raise FileNotFoundError(f"Workflow script not found: {script}")

        with self.lock:
            if self.active_run_id is not None:
                raise RuntimeError("A workflow is already running.")
            with _connect(self.database_path) as connection:
                cursor = connection.execute(
                    "INSERT INTO runs (stage, status, started_at) VALUES (?, ?, ?)",
                    (stage, "running", _utc_now()),
                )
                run_id = cursor.lastrowid
            self.active_run_id = run_id
            self.stop_requested = False
            self.deployment_url = None
            self.worker = threading.Thread(
                target=self._run, args=(run_id, commands), daemon=True
            )
            self.worker.start()
            return run_id

    def _run(self, run_id, commands):
        final_status = "completed"
        return_code = 0
        try:
            for command in commands:
                script = Path(command[2])
                with self.lock:
                    if self.stop_requested:
                        final_status = "stopped"
                        break
                script_label = (
                    script.relative_to(PROJECT_ROOT) if _is_within_root(script) else script.name
                )
                preflight = " --validate-only" if "--validate-only" in command else ""
                self._log(run_id, f"\n> {script_label}{preflight}\n")
                environment = os.environ.copy()
                environment["PYTHONUNBUFFERED"] = "1"
                environment["PYTHONUTF8"] = "1"
                options = {}
                if os.name == "nt":
                    options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                process = subprocess.Popen(
                    command,
                    cwd=PROJECT_ROOT,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=environment,
                    **options,
                )
                with self.lock:
                    self.process = process
                    should_stop = self.stop_requested
                if should_stop:
                    self._signal_process(process)

                decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                readiness_text = ""
                deployment_url = None
                if script == STAGES["deployment"][0]:
                    deployment_url = f"http://127.0.0.1:{command[command.index('--port') + 1]}"
                while True:
                    chunk = process.stdout.buffer.read1(2048)
                    if not chunk:
                        break
                    text = decoder.decode(chunk)
                    self._log(run_id, text)
                    if deployment_url:
                        readiness_text = (readiness_text + text)[-4096:]
                        if f"Running on {deployment_url}" in readiness_text:
                            with self.lock:
                                if process.poll() is None and not self.stop_requested:
                                    self.deployment_url = deployment_url
                remainder = decoder.decode(b"", final=True)
                self._log(run_id, remainder)
                return_code = process.wait()
                process.stdout.close()
                if process.stdin:
                    process.stdin.close()
                with self.lock:
                    self.process = None
                    was_stopped = self.stop_requested
                if was_stopped:
                    final_status = "stopped"
                    break
                if return_code != 0:
                    final_status = "failed"
                    break
        except Exception as error:
            final_status = "failed"
            return_code = return_code or 1
            self._log(run_id, f"\nDashboard error: {error}\n")
        finally:
            with self.lock:
                process = self.process
                self.process = None
                if process is not None:
                    if process.stdout:
                        process.stdout.close()
                    if process.stdin:
                        process.stdin.close()
                with _connect(self.database_path) as connection:
                    connection.execute(
                        "UPDATE runs SET status = ?, finished_at = ?, return_code = ? WHERE id = ?",
                        (final_status, _utc_now(), return_code, run_id),
                    )
                self.active_run_id = None
                self.stop_requested = False
                self.deployment_url = None

    @staticmethod
    def _signal_process(process):
        if process.poll() is not None:
            return
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            process.send_signal(signal.SIGINT)

    def stop(self):
        with self.lock:
            if self.active_run_id is None:
                raise RuntimeError("No workflow is running.")
            self.stop_requested = True
            process = self.process
        if process is not None:
            try:
                self._signal_process(process)
            except OSError as error:
                raise RuntimeError(f"Could not stop the workflow: {error}") from error
        return True

    def send_input(self, value):
        with self.lock:
            process = self.process
            if self.active_run_id is None or process is None or process.poll() is not None:
                raise RuntimeError("The active workflow is not waiting for input.")
            if process.stdin is None:
                raise RuntimeError("Input is unavailable for this workflow.")
            process.stdin.write(value + "\n")
            process.stdin.flush()
        return True

    def status(self):
        with self.lock:
            active_run_id = self.active_run_id
            stop_requested = self.stop_requested
            deployment_url = self.deployment_url
        active_run = self.get_run(active_run_id) if active_run_id is not None else None
        return {"active_run": active_run, "stop_requested": stop_requested, "deployment_url": deployment_url}

    def get_run(self, run_id):
        with _connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT id, stage, status, started_at, finished_at, return_code "
                "FROM runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_runs(self, limit=30):
        with _connect(self.database_path) as connection:
            rows = connection.execute(
                "SELECT id, stage, status, started_at, finished_at, return_code "
                "FROM runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_logs(self, run_id, after=0, limit=1000):
        with _connect(self.database_path) as connection:
            rows = connection.execute(
                "SELECT sequence, created_at, text FROM run_logs "
                "WHERE run_id = ? AND sequence > ? ORDER BY sequence LIMIT ?",
                (run_id, after, limit),
            ).fetchall()
        return [dict(row) for row in rows]


def _parse_gpu_output(output):
    devices = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5:
            continue
        try:
            temperature = (
                None
                if fields[4].lower() in {"n/a", "na", "[not supported]"}
                else round(float(fields[4]))
            )
            devices.append(
                {
                    "name": fields[0],
                    "utilization_percent": int(fields[1]),
                    "memory_used_mb": int(fields[2]),
                    "memory_total_mb": int(fields[3]),
                    "temperature_c": temperature,
                }
            )
        except (ValueError, OverflowError):
            continue
    return {"available": bool(devices), "devices": devices}


def read_gpu_metrics():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            check=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"available": False, "error": str(error)}
    return _parse_gpu_output(result.stdout)


def create_app(database_path=DATABASE_PATH, config_path=CONFIG_DIR):
    app = Flask(__name__)
    legacy_path = LEGACY_DATABASE_PATH if Path(database_path) == DATABASE_PATH else None
    manager = WorkflowManager(Path(database_path), Path(config_path), legacy_path)
    app.config["workflow_manager"] = manager
    app.config["config_store"] = manager.config_store

    @app.before_request
    def require_local_client():
        host = request.host.split(":", 1)[0].strip("[]").lower()
        if host not in {"127.0.0.1", "localhost"}:
            return jsonify(error="This dashboard only accepts local requests."), 403
        try:
            if not ipaddress.ip_address(request.remote_addr).is_loopback:
                return jsonify(error="This dashboard only accepts local requests."), 403
        except ValueError:
            return jsonify(error="This dashboard only accepts local requests."), 403
        if request.method in {"POST", "PUT", "DELETE"}:
            origin = request.headers.get("Origin")
            if origin and urlsplit(origin).netloc.lower() != request.host.lower():
                return jsonify(error="Cross-origin requests are not allowed."), 403

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/stage/<stage>")
    def stage_page(stage):
        if stage not in STAGE_CONFIG_KEYS:
            return render_template("not_found.html"), 404
        return render_template("stage.html", stage=stage)

    @app.get("/api/config")
    def get_config():
        with manager.lock:
            return jsonify(config=manager.config_store.read())

    @app.put("/api/config")
    def save_config():
        try:
            with manager.lock:
                if manager.status()["active_run"] is not None:
                    return jsonify(error="Stop the active workflow before changing parameters."), 409
                candidate = request.get_json()
                reference = manager.config_store.read()
                validate_config(candidate, reference)
                manager.config_store.write(candidate)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            return jsonify(error=str(error)), 400
        return jsonify(saved=True)

    @app.get("/api/stages/<stage>/config")
    def get_stage_config(stage):
        section = STAGE_CONFIG_KEYS.get(stage)
        if section is None:
            return jsonify(error="Unknown workflow stage."), 404
        with manager.lock:
            config = manager.config_store.read()
            return jsonify(config=config[section])

    @app.put("/api/stages/<stage>/config")
    def save_stage_config(stage):
        section = STAGE_CONFIG_KEYS.get(stage)
        if section is None:
            return jsonify(error="Unknown workflow stage."), 404
        try:
            with manager.lock:
                if manager.status()["active_run"] is not None:
                    return jsonify(error="Stop the active workflow before changing parameters."), 409
                reference = manager.config_store.read()
                candidate = dict(reference)
                candidate[section] = request.get_json()
                validate_config(candidate, reference)
                manager.config_store.write(candidate)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            return jsonify(error=str(error)), 400
        return jsonify(saved=True)
    @app.get("/api/status")
    def get_status():
        memory = psutil.virtual_memory()
        return jsonify(
            workflow=manager.status(),
            metrics={
                "cpu_percent": psutil.cpu_percent(interval=None),
                "ram_used_bytes": memory.used,
                "ram_total_bytes": memory.total,
                "ram_percent": memory.percent,
                "gpu": read_gpu_metrics(),
            },
        )

    @app.get("/api/runs")
    def get_runs():
        return jsonify(runs=manager.list_runs())

    @app.get("/api/runs/<int:run_id>/logs")
    def get_logs(run_id):
        run = manager.get_run(run_id)
        if run is None:
            return jsonify(error="Run not found."), 404
        try:
            after = max(0, int(request.args.get("after", "0")))
        except ValueError:
            return jsonify(error="'after' must be a non-negative integer."), 400
        return jsonify(logs=manager.get_logs(run_id, after=after))

    @app.post("/api/run")
    def start_run():
        data = request.get_json(silent=True) or {}
        try:
            run_id = manager.start(data.get("stage"), data.get("resume", False))
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            return jsonify(error=str(error)), 400
        return jsonify(run_id=run_id), 202

    @app.post("/api/stop")
    def stop_run():
        try:
            manager.stop()
        except RuntimeError as error:
            return jsonify(error=str(error)), 409
        return jsonify(stopping=True)

    @app.post("/api/input")
    def send_input():
        data = request.get_json(silent=True) or {}
        value = data.get("value")
        if not isinstance(value, str) or not value.strip() or len(value) > 1000:
            return jsonify(error="Enter a non-empty response of at most 1000 characters."), 400
        if "\n" in value or "\r" in value:
            return jsonify(error="Input must fit on one line."), 400
        try:
            manager.send_input(value)
        except (RuntimeError, OSError) as error:
            return jsonify(error=str(error)), 409
        return jsonify(sent=True)

    return app


def main():
    app = create_app()
    print(f"Training dashboard: http://127.0.0.1:{DASHBOARD_PORT}")
    app.run(host="127.0.0.1", port=DASHBOARD_PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
