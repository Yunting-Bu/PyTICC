"""Standalone calculation worker with durable status and structured progress."""

from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
from loguru import logger

from .config import Project, read_toml, write_toml

_PROGRESS = re.compile(r"(Potential|Propagation|Delves propagation|Field scan propagation): (\d+)/(\d+) (radial points|sectors)")
_COORDINATE = re.compile(r"(?:R|rho)=([0-9.eE+-]+)")


class Events:
    """Worker-owned event stream and atomic status snapshot."""

    def __init__(self, directory: Path, target: str) -> None:
        self.directory = directory
        self.started = time.monotonic()
        self.state: dict[str, Any] = {
            "status": "running",
            "target": target,
            "phase": "starting",
            "detail": "Starting worker",
            "pid": os.getpid(),
            "process_created": psutil.Process().create_time(),
            "completed": None,
            "total": None,
            "started_at": datetime.now(UTC).isoformat(),
        }
        self.stream = (directory / "events.log").open("a", encoding="utf-8", buffering=1)
        self.snapshot()

    def snapshot(self) -> None:
        """Update durable status without exposing a partially written TOML file."""
        self.state["elapsed_seconds"] = time.monotonic() - self.started
        write_toml(self.directory / "status.toml", self.state)

    def stage(self, phase: str, detail: str) -> None:
        """Begin a real stage without inventing a percentage."""
        self.state.update(phase=phase, detail=detail, completed=None, total=None, coordinate=None)
        self.emit("stage", detail)
        self.snapshot()

    def emit(self, kind: str, text: str, **values: Any) -> None:
        """Append one structured event in execution order."""
        level = values.get("level", kind).upper()
        for line in text.splitlines():
            self.stream.write(f"{level} {line}\n")

    def log(self, message: Any) -> None:
        """Capture core logs and their already-synchronized progress counters."""
        text = message.record["message"]
        match = _PROGRESS.search(text)
        if match:
            coordinate = _COORDINATE.search(text)
            self.state.update(completed=int(match[2]), total=int(match[3]), coordinate=float(coordinate[1]) if coordinate else None)
            self.snapshot()
        self.emit("log", text, level=message.record["level"].name)

    def close(self, status: str, error: str | None = None) -> None:
        """Record completion only after resource cleanup and artifact writes."""
        self.state.update(status=status, error=error, finished_at=datetime.now(UTC).isoformat())
        self.emit("finished", error or status)
        self.snapshot()
        self.stream.close()


def main() -> None:
    """Run one saved project snapshot in an independent process."""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--target", choices=("monomers", "channels", "grid", "all", "analysis"), default="all")
    args = parser.parse_args()
    directory = args.directory.resolve()
    events = Events(directory, args.target)
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}", colorize=False)
    sink = logger.add(events.log, format="{message}", level="INFO")

    def terminate(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"Worker terminated by signal {signum}")

    signal.signal(signal.SIGTERM, terminate)
    try:
        project = Project.from_dict(read_toml(directory / "project.toml"))
        os.environ.setdefault("PYTICC_CACHE_DIR", str(project.path(project.get("output", "directory")) / ".compiled-pes"))
        if args.target == "analysis":
            from .analysis import analyze

            events.stage("analysis", "Computing " + project.get("analysis", "quantity"))
            analyze(project, directory)
        else:
            from .pipeline import run_project

            run_project(project, args.target, directory, events.stage)
    except KeyboardInterrupt:
        events.close("cancelled")
        raise SystemExit(130) from None
    except BaseException as error:
        (directory / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        cancelled = (directory / "cancel_requested").exists()
        events.close("cancelled" if cancelled else "failed", str(error))
        raise SystemExit(130 if cancelled else 1) from error
    else:
        events.close("complete")
    finally:
        logger.remove(sink)


if __name__ == "__main__":
    main()
