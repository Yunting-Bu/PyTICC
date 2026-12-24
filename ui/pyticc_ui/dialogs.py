"""Mouse- and keyboard-accessible terminal dialogs."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, DirectoryTree, Input, Label, Static, Tree

from .jobs import Job
from .reports import entrance_cells


class _DirectoryOnlyTree(DirectoryTree):
    """Show only directories when selecting a folder."""

    def filter_paths(self, paths: Iterable[Path]) -> Iterable[Path]:
        """Keep accessible directories in the tree.

        Inputs:
            paths: Filesystem entries supplied by the directory tree.
        Returns:
            Existing directories that can be inspected.
        """
        for path in paths:
            try:
                if path.is_dir():
                    yield path
            except OSError:
                continue


class PathPicker(ModalScreen[Path | None]):
    """Select an existing file/directory or type a new save destination."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(
        self,
        initial: Path,
        *,
        directory: bool = False,
        save: bool = False,
        title: str = "Select path",
        base: Path | None = None,
        suffix: str = "",
        hint: str = "",
    ) -> None:
        super().__init__()
        self.base = (base or Path.cwd()).expanduser().resolve()
        self.initial = self.resolve_path(str(initial))
        self.directory = directory
        self.save = save
        self.default_name = self.initial.name if save and not directory and not self.initial.is_dir() else ""
        self.suffix, self.hint = suffix, hint
        self.caption = title
        self.root_path = self.initial if self.initial.is_dir() else self.initial.parent
        while not self.root_path.is_dir() and self.root_path != self.root_path.parent:
            self.root_path = self.root_path.parent

    def compose(self) -> ComposeResult:
        """Compose an ordinary directory tree, typed path and explicit actions."""
        with Vertical(id="path-dialog", classes="dialog"):
            yield Label(self.caption, classes="dialog-title")
            yield Input(str(self.initial), placeholder="/path/to/directory" if self.directory else "/path/to/file", id="picked-path")
            kind = f"File path or folder (saves as {self.default_name})" if self.default_name else "Directory" if self.directory else "File"
            yield Static(f"{kind}, without quotes. Relative paths: {self.base}", classes="form-note", markup=False)
            if self.hint:
                yield Static(self.hint, classes="form-note", markup=False)
            tree_type = _DirectoryOnlyTree if self.directory else DirectoryTree
            yield tree_type(self.root_path, id="directory-tree")
            yield Static("", id="path-error", markup=False)
            with Horizontal(classes="dialog-actions"):
                yield Button("Up", id="path-up")
                yield Button("New directory", id="path-mkdir")
                yield Button("Save" if self.save else "Select", id="path-select")
                yield Button("Cancel", id="path-cancel")

    @on(Tree.NodeHighlighted, "#directory-tree")
    def highlight(self, event: Tree.NodeHighlighted) -> None:
        """Allow one mouse click to select a tree entry."""
        if event.node.data is not None and self.query_one(DirectoryTree).has_focus:
            self.query_one("#picked-path", Input).value = str(event.node.data.path)

    @on(DirectoryTree.FileSelected, "#directory-tree")
    def file_selected(self, event: DirectoryTree.FileSelected) -> None:
        """Select a file through Enter or the tree's mouse action."""
        self.query_one("#picked-path", Input).value = str(event.path)
        if not self.directory:
            self.choose()

    @on(Button.Pressed)
    def pressed(self, event: Button.Pressed) -> None:
        """Handle filesystem navigation and reversible directory creation."""
        event.stop()
        if event.button.id == "path-cancel":
            self.dismiss(None)
        elif event.button.id == "path-select":
            self.choose()
        elif event.button.id == "path-up":
            tree = self.query_one(DirectoryTree)
            path = Path(tree.path).parent
            tree.path = path
            self.query_one("#picked-path", Input).value = str(path)
        elif event.button.id == "path-mkdir":

            def create(name: str | None) -> None:
                if name:
                    try:
                        parent = self.resolve_path(self.query_one("#picked-path", Input).value)
                        if not parent.is_dir():
                            parent = parent.parent
                        path = parent / name
                        path.mkdir()
                        self.query_one("#picked-path", Input).value = str(path)
                        self.query_one(DirectoryTree).path = parent
                    except OSError as error:
                        self._show_error(str(error))

            self.app.push_screen(
                TextPrompt(
                    "New directory name", "", placeholder="e.g. run-01", hint="Enter a folder name without quotes. Created in the selected directory."
                ),
                create,
            )

    def choose(self) -> None:
        """Validate the selected path before returning it to the form."""
        value = self.query_one("#picked-path", Input).value
        path = self.resolve_path(value)
        if path.is_dir() and self.default_name:
            path /= self.default_name
        if self.suffix and not path.suffix:
            path = path.with_suffix(self.suffix)
        error = None
        if not value.strip():
            error = "Enter a path."
        elif self.directory and path.is_file():
            error = f"Select a directory. This path is a file: {path}"
        elif self.directory and not path.is_dir():
            error = f"Directory does not exist: {path}"
        elif not self.directory and path.is_dir():
            error = "Select a filename."
        elif not self.directory and not self.save and not path.is_file():
            error = f"File does not exist: {path}"
        elif self.save and not path.parent.is_dir():
            error = "Create the parent directory first."
        elif self.suffix and path.suffix.lower() != self.suffix:
            error = f"Use a filename ending in {self.suffix}."
        if error:
            self._show_error(error)
        else:
            self.dismiss(path)

    def _show_error(self, message: str) -> None:
        """Show validation feedback without reserving empty dialog space."""
        control = self.query_one("#path-error", Static)
        control.update(message)
        control.display = True

    @on(Input.Submitted, "#picked-path")
    def submitted(self) -> None:
        """Use Enter to confirm a manually entered path."""
        path = self.resolve_path(self.query_one("#picked-path", Input).value)
        if path.is_dir() and not self.directory:
            self.query_one(DirectoryTree).path = path
            return
        self.choose()

    def resolve_path(self, value: str) -> Path:
        """Resolve typed paths against the field's explicit workspace or PES directory."""
        path = Path(value).expanduser()
        return (path if path.is_absolute() else self.base / path).resolve()

    def action_cancel(self) -> None:
        """Close without changing a project field."""
        self.dismiss(None)


class TextPrompt(ModalScreen[str | None]):
    """Read a small explicit name such as an isotope or directory label."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, caption: str, value: str, *, placeholder: str = "", hint: str = "") -> None:
        super().__init__()
        self.caption, self.value = caption, value
        self.placeholder, self.hint = placeholder, hint

    def compose(self) -> ComposeResult:
        """Compose a text input and two explicit actions."""
        with Vertical(classes="dialog", id="text-prompt"):
            yield Label(self.caption)
            yield Input(self.value, placeholder=self.placeholder, id="prompt-value")
            if self.hint:
                yield Static(self.hint, markup=False)
            with Horizontal(classes="dialog-actions"):
                yield Button("OK", id="prompt-ok")
                yield Button("Cancel", id="prompt-cancel")

    @on(Button.Pressed, "#prompt-ok")
    @on(Input.Submitted, "#prompt-value")
    def confirm(self) -> None:
        """Return a nonempty value."""
        self.dismiss(self.query_one(Input).value.strip() or None)

    @on(Button.Pressed, "#prompt-cancel")
    def action_cancel(self) -> None:
        """Dismiss the prompt unchanged."""
        self.dismiss(None)


class EntrancePicker(ModalScreen[tuple[str, str] | None]):
    """Choose a labeled channel and retain its basis identity."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, artifacts: dict[str, Any]) -> None:
        super().__init__()
        self.artifacts = artifacts
        self.records = artifacts.get("channels", [])

    def compose(self) -> ComposeResult:
        """Show thresholds and full channel quantum numbers together."""
        with Vertical(classes="dialog", id="entrance-dialog"):
            yield Label("Select entrance channel", classes="dialog-title")
            yield Static(" / ".join(value["label"] for value in self.artifacts.get("monomers", {}).values()), markup=False)
            yield Static("E_tot = E_coll + E_int.  n matches the Channels report.", classes="form-note")
            yield DataTable(id="entrance-table", cursor_type="row", fixed_columns=2, zebra_stripes=True)
            yield Static("", id="entrance-summary", markup=False)
            with Horizontal(classes="dialog-actions"):
                yield Button("Select", id="entrance-select")
                yield Button("Cancel", id="entrance-cancel")

    def on_mount(self) -> None:
        """Populate stable rows with no dependency on live Python basis objects."""
        table = self.query_one(DataTable)
        rows = [entrance_cells(record, self.artifacts.get("system", "")) for record in self.records]
        headers = list(dict.fromkeys(key for row in rows for key in row))
        table.add_columns(*headers)
        for row in rows:
            table.add_row(*(row.get(key, "–") for key in headers))
        table.focus()

    def _summary(self, row: int) -> str:
        cells = entrance_cells(self.records[row], self.artifacts.get("system", ""))
        n = cells.pop("n")
        energy = cells.pop("E_int (cm⁻¹)")
        return f"n={n}   " + "  ".join(f"{k}={v}" for k, v in cells.items()) + f"   E_int={energy} cm⁻¹"

    @on(DataTable.RowHighlighted, "#entrance-table")
    def highlight(self, event: DataTable.RowHighlighted) -> None:
        """Keep the full highlighted state visible at narrow terminal widths."""
        self.query_one("#entrance-summary", Static).update(self._summary(event.cursor_row))

    @on(DataTable.RowSelected, "#entrance-table")
    @on(Button.Pressed, "#entrance-select")
    def confirm(self) -> None:
        """Return an identity that is rechecked against the current prepared basis."""
        row = self.query_one(DataTable).cursor_row
        if 0 <= row < len(self.records):
            self.dismiss((self.artifacts["basis_key"] + ":" + self.records[row]["key"], self._summary(row)))

    @on(Button.Pressed, "#entrance-cancel")
    def action_cancel(self) -> None:
        """Keep the previous entrance state."""
        self.dismiss(None)


class JobPicker(ModalScreen[Job | None]):
    """Reconnect to a task or inspect a previous result."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, jobs: list[Job]) -> None:
        super().__init__()
        self.jobs = jobs

    def compose(self) -> ComposeResult:
        """List persisted jobs with their actual execution status."""
        with Vertical(classes="dialog", id="job-dialog"):
            yield Label("Recent tasks", classes="dialog-title")
            yield DataTable(id="job-selection", cursor_type="row", zebra_stripes=True)
            yield Static("", id="job-info", markup=False)
            with Horizontal(classes="dialog-actions"):
                yield Button("Open", id="job-open")
                yield Button("Cancel", id="job-cancel")

    def on_mount(self) -> None:
        """Use the saved inputs so previous results keep their own labels."""
        table = self.query_one(DataTable)
        table.add_columns("Project", "Task", "Status", "Started (local)")
        for job in self.jobs:
            name, stage, started, _ = job.description
            table.add_row(name, stage, job.status().get("status", "unknown"), started)
        table.focus()

    @on(DataTable.RowHighlighted, "#job-selection")
    def highlight(self, event: DataTable.RowHighlighted) -> None:
        """Show the exact location and physical settings of the selected run."""
        job = self.jobs[event.cursor_row]
        name, stage, _, details = job.description
        self.query_one("#job-info", Static).update(f"{name} · {stage}  {details}\n{job.directory}")

    @on(DataTable.RowSelected, "#job-selection")
    @on(Button.Pressed, "#job-open")
    def confirm(self) -> None:
        """Return the selected task."""
        value = self.query_one(DataTable).cursor_row
        if 0 <= value < len(self.jobs):
            self.dismiss(self.jobs[value])

    @on(Button.Pressed, "#job-cancel")
    def action_cancel(self) -> None:
        """Leave the current task selected."""
        self.dismiss(None)
