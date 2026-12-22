"""Process isolation, cancellation and reconnectable job files."""

from __future__ import annotations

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

from .config import Project, read_toml, write_toml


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

    def _legacy(self, name: str) -> dict[str, Any]:
        """Read historical task summaries without converting or rewriting them."""
        import json

        path = self.directory / f"{name}.json"
        if not path.is_file():
            return {}
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)

    def status(self) -> dict[str, Any]:
        """Read status and recover workers that exited without a final snapshot."""
        path = self.directory / "status.toml"
        if not path.is_file():
            state = self._legacy("status")
            if state.get("status") in ("running", "queued"):
                state["status"] = "historical"
            return state
        self._known = read_toml(path)
        state = dict(self._known)
        if state.get("status") in ("running", "queued"):
            launch_file = self.directory / "process.toml"
            if "pid" not in state and launch_file.is_file():
                state.update(read_toml(launch_file))
            alive = self.process.poll() is None if self.process else process_matches(state)
            if not alive and (self.process is not None or "pid" in state):
                state.update(
                    status="cancelled" if (self.directory / "cancel_requested").exists() else "failed",
                    error=state.get("error") or "Worker exited before recording completion",
                )
                write_toml(path, state)
                self._known = state
        return state

    def events(self) -> list[dict[str, Any]]:
        """Read only new complete lines from the worker log."""
        path = self.directory / "events.log"
        if not path.is_file():
            return []
        events = []
        with path.open("rb") as stream:
            stream.seek(self.offset)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                level, _, message = line.decode("utf-8", errors="replace").rstrip("\n").partition(" ")
                events.append({"kind": level, "text": message})
                self.offset = stream.tell()
        return events

    def artifacts(self) -> dict[str, Any]:
        """Read the latest independently saved scientific artifacts."""
        path = self.directory / "artifacts.toml"
        if path.is_file():
            return read_toml(path)
        return {"reports": self._legacy("artifacts").get("reports", {})}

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
    snapshot = project.to_dict()
    directory.mkdir(parents=True)
    write_toml(directory / "project.toml", snapshot)
    write_toml(directory / "status.toml", {"status": "queued", "target": target, "phase": "starting", "detail": "Starting calculation"})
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
        write_toml(directory / "status.toml", {"status": "failed", "error": str(error), "target": target})
        raise
    try:
        write_toml(directory / "process.toml", {"pid": process.pid, "process_created": psutil.Process(process.pid).create_time()})
    except psutil.NoSuchProcess:
        write_toml(directory / "status.toml", {"status": "failed", "error": "Worker exited during startup", "target": target})
    return Job(directory, process)


def recent_jobs(project: Project) -> list[Job]:
    """Return recent tasks without reading unrelated directories."""
    if not project.get("output", "directory").strip():
        return []
    root = project.path(project.get("output", "directory"))
    if not root.is_dir():
        return []
    directories = {path.parent for name in ("status.toml", "status.json") for path in root.glob(f"*/{name}")}
    return [Job(path) for path in sorted(directories, reverse=True)]
