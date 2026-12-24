"""Process isolation, cancellation and reconnectable job files."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import psutil

from .config import Project, literal, read_toml, write_toml

_STAGES = {"monomers": "Levels", "channels": "Channels", "grid": "PES grid", "all": "Scattering", "analysis": "Analysis"}


def _task_time(directory: Path) -> datetime:
    stamp = directory.name.rsplit("_", 1)[-1]
    for text, pattern in ((stamp, "%Y-%m-%dT%H-%M-%S.%fZ"), (directory.name[:15], "%Y%m%d-%H%M%S")):
        try:
            return datetime.strptime(text, pattern).replace(tzinfo=UTC)
        except ValueError:
            continue
    return datetime.fromtimestamp(directory.stat().st_mtime, tz=UTC)


def _task_info(snapshot: dict[str, Any], target: str) -> tuple[str, str, str]:
    ui = snapshot.get("ui", {})
    name = ui.get("name", "").strip()
    if not name:
        partners = []
        for side in ("X", "Y"):
            data = snapshot.get(f"monomer_{side}", {})
            try:
                symbols = literal(data.get("elements", "[]"))
                partners.append(data.get("label") or ("".join(symbols) if len(symbols) != 2 or symbols[0] != symbols[1] else symbols[0] + "2"))
            except (TypeError, ValueError, SyntaxError, KeyError):
                continue
        name = " + ".join(filter(None, partners)) or ui.get("system", "")
    if target == "analysis":
        analysis = snapshot.get("analysis", {})
        return name, analysis.get("quantity") or "Analysis", analysis.get("initial", "")
    stage = "Levels" if ui.get("system") == "ABC" else _STAGES.get(target, target or "Task")
    data = snapshot.get("input", snapshot.get("channels", {}))
    parts = []
    if target != "monomers":
        if ui.get("system", "").endswith(("_magnetic", "_electric")):
            parts.append(("M", data.get("M")))
        else:
            parts.append(("J", data.get("Jtot", data.get("J"))))
        if not ui.get("system", "").endswith("_electric"):
            parts.append(("P", data.get("system_parity")))
    for kind, symbol in (("electric", "E"), ("magnetic", "B")):
        if ui.get("system", "").endswith("_" + kind):
            field_data = data.get(kind, data)
            strength = field_data.get("strength", field_data.get("strengths", ""))
            unit = field_data.get("unit", field_data.get("field_unit", ""))
            parts.append((symbol, f"{strength} {unit}".strip()))
    return name, stage, "  ".join(f"{k}={v}" for k, v in parts if v is not None and v != "")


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

    @cached_property
    def description(self) -> tuple[str, str, str, str]:
        """Read the original project, stage, local start time and settings once per task."""
        state = self.status()
        try:
            snapshot = read_toml(self.directory / "project.toml")
        except (OSError, ValueError):
            snapshot = {}
        name, stage, details = _task_info(snapshot, state.get("target", ""))
        try:
            started = datetime.fromisoformat(state.get("started_at") or "")
        except ValueError:
            started = _task_time(self.directory)
        return name or self.directory.name, stage, started.astimezone().strftime("%Y-%m-%d %H:%M:%S"), details

    @property
    def title(self) -> str:
        """Identify the current task in short result headings."""
        name, stage, started, _ = self.description
        return f"{name} · {stage} · {started[5:]}"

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
    snapshot = project.to_dict()
    label, stage, _ = _task_info(snapshot, target)
    slug = re.sub(r"[^\w+.-]+", "-", f"{label}-{stage}").strip(".-")[:64]
    directory = root / (slug + datetime.now(UTC).strftime("_%Y-%m-%dT%H-%M-%S.%fZ"))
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
    return [Job(path) for path in sorted(directories, key=_task_time, reverse=True)]
