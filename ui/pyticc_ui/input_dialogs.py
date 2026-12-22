"""Native input and archived state selection dialogs."""

from __future__ import annotations

import asyncio
import tomllib
from pathlib import Path
from typing import Any

import tomli_w
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Select, Static, TextArea

from .analysis import state_options
from .config import read_toml
from .native import examples, system_name


class ExamplePicker(ModalScreen[Path | None]):
    """Browse local example inputs without executing model code."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        """Show each available system and its input directory."""
        with Vertical(classes="dialog short-dialog"):
            yield Label("Open an example as an editable copy", classes="dialog-title")
            options = []
            for name, path in examples().items():
                try:
                    system = system_name(read_toml(path))
                except (ValueError, OSError):
                    system = "Check input"
                options.append((f"{name}  /  {system}", path))
            yield Select(options, allow_blank=False)
            yield Static("F5 runs the selected model. Only run trusted inputs and plugins.", classes="form-note")
            with Horizontal(classes="dialog-actions"):
                yield Button("Open", id="use-example")
                yield Button("Cancel", id="close-example")

    @on(Button.Pressed, "#use-example")
    def select_example(self) -> None:
        """Return the original file path without overwriting the example."""
        path = self.query_one(Select).value
        if isinstance(path, Path):
            self.dismiss(path)

    @on(Button.Pressed, "#close-example")
    def action_cancel(self) -> None:
        """Leave current inputs intact."""
        self.dismiss(None)


class InputEditor(ModalScreen[dict[str, Any] | None]):
    """Edit optional parameters or complete plugin tables in one document."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, data: dict[str, Any]) -> None:
        super().__init__()
        self.data = data

    def compose(self) -> ComposeResult:
        """Display all current values as valid TOML."""
        with Vertical(classes="dialog"):
            yield Label("PyTICC input   /   Apply updates the form", classes="dialog-title")
            yield TextArea(tomli_w.dumps(self.data), id="input-code", soft_wrap=False, show_line_numbers=True)
            with Horizontal(classes="dialog-actions"):
                yield Button("Apply", id="apply-input")
                yield Button("Cancel", id="close-input")

    @on(Button.Pressed, "#apply-input")
    def apply_input(self) -> None:
        """Check TOML and geometry before replacing any edits."""
        try:
            data = tomllib.loads(self.query_one(TextArea).text)
            system_name(data)
        except ValueError as exc:
            self.notify(str(exc), severity="error")
            return
        self.dismiss(data)

    @on(Button.Pressed, "#close-input")
    def action_cancel(self) -> None:
        """Keep the current form values."""
        self.dismiss(None)


class StatePicker(ModalScreen[tuple[str, str] | None]):
    """Pick initial and final quantum numbers from a saved archive."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, path: Path, initial: str, final: str | None) -> None:
        super().__init__()
        self.path, self.initial, self.final = path, initial, final

    def compose(self) -> ComposeResult:
        """Keep the dialog cancellable while the archive is loading."""
        with Vertical(classes="dialog short-dialog"):
            yield Static("Reading archive…", classes="dialog-title", id="state-title")
            yield Select([], prompt="Initial state", id="state-initial")
            yield Select([], prompt="All final states", id="state-final")
            with Horizontal(classes="dialog-actions"):
                yield Button("Apply", id="use-states", disabled=True)
                yield Button("Cancel", id="close-states")

    async def on_mount(self) -> None:
        """Load one energy per block to populate the selectors."""
        self.query_one("#state-final").display = self.final is not None
        try:
            options = await asyncio.to_thread(state_options, self.path)
            if not options:
                raise ValueError("Archive contains no states")
        except Exception as error:
            self.notify(str(error), severity="error")
            self.dismiss(None)
            return
        self.query_one("#state-title", Static).update(f"Initial and final states   /   {len(options)} available")
        for name, selected in (("initial", self.initial), ("final", self.final)):
            control = self.query_one(f"#state-{name}", Select)
            control.set_options(options)
            if selected in {value for _, value in options}:
                control.value = selected
        self.query_one("#use-states").disabled = False

    @on(Button.Pressed, "#use-states")
    def select_states(self) -> None:
        """Require a concrete entrance state."""
        initial = self.query_one("#state-initial", Select).value
        final = self.query_one("#state-final", Select).value
        if isinstance(initial, str):
            self.dismiss((initial, final if isinstance(final, str) else ""))
        else:
            self.notify("Choose an initial state", severity="warning")

    @on(Button.Pressed, "#close-states")
    def action_cancel(self) -> None:
        """Dismiss without changing the selectors."""
        self.dismiss(None)
