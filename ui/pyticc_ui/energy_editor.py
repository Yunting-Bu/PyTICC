"""Multiline Python energy editing with an isolated preview process."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import signal
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static, TextArea

from .config import Project, read_toml, write_toml


@dataclass(frozen=True)
class EnergyGrid:
    """Applied Python source and its immutable generated array.

    Members:
        code: str - original user-authored Python statements.
        file: Path | None - staged projects retain a pickle-free NPY file.
        values: list | None - native inputs embed the grid in the input energy unit.
        code_hash: str - source hash used to invalidate edited generators.
        count: int - number of generated energies.
    """

    code: str
    file: Path | None
    code_hash: str
    count: int
    values: list[float] | None = None


class EnergyEditor(ModalScreen[EnergyGrid | None]):
    """Generate real NumPy arrays without blocking the TUI event loop."""

    BINDINGS = [("escape", "cancel", "Cancel"), ("ctrl+enter", "preview", "Preview")]

    def __init__(self, project: Project, *, energy_key: str = "") -> None:
        super().__init__()
        self.inline = bool(energy_key)
        if self.inline:
            energy = {
                "kind": "collision" if energy_key.startswith("collision") else "total",
                "unit": "eV" if energy_key.endswith("eV") else "cm-1",
                "code": project.get("generator", energy_key),
            }
            self.project = Project(project.name, "", project.workspace, {"energy": energy})
        else:
            self.project = Project.from_dict(project.to_dict())
        self.process: asyncio.subprocess.Process | None = None
        self.temporary = tempfile.TemporaryDirectory(prefix="pyticc-energy-")
        self.preview_code: str | None = None
        self.preview_data: dict = {}
        self.preview_file = Path(self.temporary.name) / "preview.toml"
        self.busy = False

    def compose(self) -> ComposeResult:
        """Compose a multiline editor, explicit preview and numeric summary."""
        with Vertical(id="energy-dialog", classes="dialog"):
            yield Label("Energies / Python", classes="dialog-title")
            yield Static(
                f"Assign a finite 1D array to energies, in {self.project.get('energy', 'unit')}. NumPy is available as np.\n"
                "Example: energies = np.linspace(1.0, 100.0, 200)",
                markup=False,
            )
            yield TextArea(self.project.get("energy", "code"), show_line_numbers=True, soft_wrap=False, id="energy-code")
            yield Static("Preview shows the generated count, range and first/last values.", id="energy-summary", markup=False)
            with Horizontal(classes="dialog-actions"):
                yield Button("Preview", id="energy-preview")
                yield Button("Apply", id="energy-apply")
                yield Button("Cancel", id="energy-cancel")

    @on(Button.Pressed, "#energy-preview")
    def action_preview(self) -> None:
        """Start a cancellable preview worker."""
        if not self.busy:
            self.run_worker(self.preview(), group="energy-preview", exclusive=True)

    async def preview(self) -> bool:
        """Execute the source in a subprocess and render only compact numeric metadata."""
        self.busy = True
        self.query_one("#energy-summary", Static).update("Generating energy grid...")
        code = self.query_one(TextArea).text
        self.project.set("energy", "source", "python")
        self.project.set("energy", "code", code)
        self.project.set("energy", "frozen_file", "")
        self.project.set("energy", "frozen_code_hash", "")
        path = Path(self.temporary.name) / "project.toml"
        write_toml(path, self.project.to_dict())
        self.preview_file.unlink(missing_ok=True)
        try:
            self.process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "pyticc_ui.energy",
                str(path),
                str(self.preview_file),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=os.name == "posix",
            )
            _, error = await self.process.communicate()
            if not self.preview_file.is_file():
                raise ValueError(error.decode(errors="replace") or "Energy generator exited without a result")
            data = read_toml(self.preview_file)
            if data["status"] != "complete":
                raise ValueError(data["error"])
            self.preview_code, self.preview_data = code, data
            text = (
                f"{data['count']} values / min {data['minimum']:.10g} / max {data['maximum']:.10g} {data['unit']}\n"
                f"First: {', '.join(f'{value:.10g}' for value in data['first'])}\n"
                f"Last:  {', '.join(f'{value:.10g}' for value in data['last'])}\n"
                f"Unique values: {data['unique']}"
            )
            self.query_one("#energy-summary", Static).update(text)
            return True
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.preview_code = None
            self.query_one("#energy-summary", Static).update(f"Energy generation failed: {error}")
            return False
        finally:
            await self._stop_process()
            self.busy = False

    @on(Button.Pressed, "#energy-apply")
    def apply(self) -> None:
        """Apply an exact preview array rather than rerunning random generators later."""
        if not self.busy:
            self.run_worker(self.apply_grid(), group="energy-preview", exclusive=True)

    async def apply_grid(self) -> None:
        """Persist the generated array and retain its original Python source."""
        if not self.inline and not self.project.get("output", "directory").strip():
            self.query_one("#energy-summary", Static).update("Choose a result directory in Project / PES before applying energies.")
            return
        code = self.query_one(TextArea).text
        if self.preview_code != code and not await self.preview():
            return
        try:
            source = self.preview_file.with_suffix(".npy")
            if self.inline:
                values = np.load(source, allow_pickle=False).tolist()
                self.dismiss(EnergyGrid(code, None, "", len(values), values))
                return
            with source.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            directory = self.project.path(self.project.get("output", "directory")) / ".energy-grids"
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / f"{digest}.npy"
            if not destination.exists():
                shutil.copyfile(source, destination)
            self.dismiss(EnergyGrid(code, destination, hashlib.sha256(code.encode()).hexdigest(), int(self.preview_data["count"])))
        except OSError as error:
            self.query_one("#energy-summary", Static).update(f"Cannot apply energy grid: {error}")

    @on(Button.Pressed, "#energy-cancel")
    def action_cancel(self) -> None:
        """Close the editor and stop any pending preview."""
        self.workers.cancel_group(self, "energy-preview")
        self.dismiss(None)

    async def _stop_process(self) -> None:
        """Reap a running preview process and its descendants."""
        if self.process and self.process.returncode is None:
            if os.name == "posix":
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                self.process.kill()
            await self.process.wait()

    async def on_unmount(self) -> None:
        """Clean up process and temporary preview files after dismissal."""
        await self._stop_process()
        self.temporary.cleanup()
