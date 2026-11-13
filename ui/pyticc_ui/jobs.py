"""Process isolation, cancellation and reconnectable job files."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from .config import Project, write_json


@dataclass
class Job:
    """One durable worker task.

    Members:
        directory: Path - configuration snapshot, status, logs and artifacts.
        process: Popen | None - locally launched worker, if this UI owns it.
        offset: int - next unread event-stream byte offset.
    """

    directory: Path
    process: subprocess.Popen | None = None
    offset: int = 0
    _known: dict[str, Any] = field(default_factory=dict)

    def status(self) -> dict[str, Any]:
        """Read status and recover workers that exited without a final snapshot."""
        path = self.directory / "status.json"
        if path.is_file():
            self._known = json.loads(path.read_text(encoding="utf-8"))
        state = dict(self._known)
        if state.get("status") in ("running", "queued"):
            launch_file = self.directory / "process.json"
            if "pid" not in state and launch_file.is_file():
                state.update(json.loads(launch_file.read_text(encoding="utf-8")))
            alive = self.process.poll() is None if self.process else process_matches(state)
            if not alive and (self.process is not None or "pid" in state):
                state.update(
                    status="cancelled" if (self.directory / "cancel_requested").exists() else "failed",
                    error=state.get("error") or "Worker exited before recording completion",
                )
                write_json(path, state)
                self._known = state
        return state

    def events(self) -> list[dict[str, Any]]:
        """Read only new complete JSONL events."""
        path = self.directory / "events.jsonl"
        if not path.is_file():
            return []
        events = []
        with path.open("rb") as stream:
            stream.seek(self.offset)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                events.append(json.loads(line))
                self.offset = stream.tell()
        return events

    def artifacts(self) -> dict[str, Any]:
        """Read the latest independently saved scientific artifacts."""
        path = self.directory / "artifacts.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def cancel(self, force: bool = False) -> None:
        """Terminate this verified worker and all its compiled-PES descendants."""
        state = self.status()
        if state.get("status") not in ("running", "queued"):
            return
        (self.directory / "cancel_requested").touch()
        pid = self.process.pid if self.process else state.get("pid")
        if not pid:
            return
        try:
            parent = psutil.Process(pid)
            if self.process is None and not process_matches(state):
                return
            try:
                descendants = parent.children(recursive=True)
            except (psutil.AccessDenied, PermissionError):
                descendants = []
            for child in reversed(descendants):
                try:
                    child.kill() if force else child.terminate()
                except psutil.NoSuchProcess:
                    pass
            if os.name == "posix":
                os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)
            else:
                parent.kill() if force else parent.terminate()
        except (ProcessLookupError, psutil.NoSuchProcess):
            pass


def process_matches(state: dict[str, Any]) -> bool:
    """Guard against mistaking a recycled PID for a previously recorded worker."""
    try:
        process = psutil.Process(int(state["pid"]))
        return (
            process.is_running() and process.status() != psutil.STATUS_ZOMBIE and abs(process.create_time() - float(state["process_created"])) < 0.01
        )
    except (KeyError, ValueError, psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def start_job(project: Project, target: str = "all") -> Job:
    """Launch a snapshot with an argument vector and a separate process group."""
    if not project.system or project.workspace is None or not project.get("output", "directory").strip():
        raise ValueError("Select a system, workspace and result directory before running")
    root = project.path(project.get("output", "directory"))
    name = datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    directory = root / name
    directory.mkdir(parents=True)
    write_json(directory / "project.json", project.to_dict())
    write_json(directory / "status.json", {"status": "queued", "target": target, "phase": "starting", "detail": "Starting calculation"})
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    try:
        with (directory / "run.log").open("wb") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "pyticc_ui.worker", str(directory), "--target", target],
                stdout=output,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=os.name == "posix",
            )
    except OSError as error:
        write_json(directory / "status.json", {"status": "failed", "error": str(error), "target": target})
        raise
    try:
        write_json(directory / "process.json", {"pid": process.pid, "process_created": psutil.Process(process.pid).create_time()})
    except psutil.NoSuchProcess:
        write_json(directory / "status.json", {"status": "failed", "error": "Worker exited during startup", "target": target})
    return Job(directory, process)


def recent_jobs(project: Project) -> list[Job]:
    """Return recent tasks without reading unrelated directories."""
    if not project.get("output", "directory").strip():
        return []
    root = project.path(project.get("output", "directory"))
    if not root.is_dir():
        return []
    return [Job(path.parent) for path in sorted(root.glob("*/status.json"), reverse=True)]
