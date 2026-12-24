"""The PyTICC terminal application."""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any

from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Input, ProgressBar, RichLog, Select, Static, TextArea

from .config import Project, literal, load_project, save_project, write_toml
from .dialogs import EntrancePicker, JobPicker, PathPicker, TextPrompt
from .energy_editor import EnergyEditor, EnergyGrid
from .forms import FieldRow, control_id, element_values
from .input_dialogs import ExamplePicker, InputEditor, StatePicker
from .jobs import Job, recent_jobs, start_job
from .native import edited_input, examples, system_name
from .operators import OperatorEditor, targets
from .schema import MODELS, SYSTEMS, Field, fields, geometry, model_name, new_monomer, new_project

STEPS = ("Project / PES", "Monomers", "Channels", "PES grid", "Propagation", "Results", "Post-process")
RUN_STAGES = (
    ("Next: Monomers", ""),
    ("Prepare monomers", "monomers"),
    ("Build channels", "channels"),
    ("Prepare grid", "grid"),
    ("Run", "all"),
)


class PyTICCApp(App[None]):
    """Full English terminal workflow, usable with mouse, keyboard and SSH."""

    CSS_PATH = "app.tcss"
    TITLE = "PyTICC"
    HORIZONTAL_BREAKPOINTS = [(0, "narrow"), (90, "wide")]
    BINDINGS = [
        Binding("ctrl+n", "new", "New"),
        Binding("ctrl+s", "save", "Save"),
        Binding("ctrl+o", "open", "Open"),
        Binding("ctrl+shift+s", "save_as", "Save as", show=False),
        Binding("f5", "run_all", "Run"),
        Binding("f6", "stop", "Stop"),
        Binding("f1", "help", "Help"),
        Binding("ctrl+q", "quit", "Quit"),
        *[Binding(f"alt+{index + 1}", f"step({index})", name, show=False) for index, name in enumerate(STEPS)],
    ]

    def __init__(self, project: Project | None = None) -> None:
        super().__init__()
        self.theme = "textual-light"
        self.project = project if project is not None else new_project()
        self.step = 6 if self.project.system == "Archive" else 0
        self.side = "X"
        self.monoview = "parameters"
        self.job: Job | None = None
        self._active_job: Job | None = None
        self.dirty = False
        self._fields: dict[str, Field] = {}
        self._rendering = False
        self._render_lock = asyncio.Lock()
        self._last_artifacts = ""
        self._last_status = ""
        self._report_label = ""
        self._report_page = 0
        self._report_file: Path | None = None
        self._details = False
        self._form_key: tuple[str, int, str, bool] | None = None
        self._context_options: dict[str, list[tuple[str, str]]] = {}

    @property
    def workspace_screen(self) -> Screen:
        """Return the underlying workspace independently of open modal dialogs."""
        return self.screen_stack[0]

    def compose(self) -> ComposeResult:
        """Compose fixed navigation and a scrolling workspace above live progress."""
        yield Static("", id="headline", markup=False)
        with Horizontal(id="small-navigation"):
            for index, name in enumerate(("PES", "Mono", "Chan", "Grid", "Run", "Result", "Post")):
                yield Button(f"{index + 1} {name}", id=f"small-step-{index}")
        with Horizontal(id="workspace"):
            with Vertical(id="navigation"):
                for index, name in enumerate(STEPS):
                    yield Button(f"{index + 1} {name}", id=f"step-{index}")
                yield Static("", id="system-context", markup=False)
            with Vertical(id="main"):
                yield Static("", id="section-title", markup=False)
                yield Horizontal(id="context")
                yield VerticalScroll(id="form")
                yield TextArea("", read_only=True, soft_wrap=False, show_line_numbers=False, id="report")
                with Horizontal(id="step-actions"):
                    yield Button("Operator…", id="operator")
                    yield Button("More settings", id="details")
                    yield Button("New", id="new-project")
                    yield Button("Open…", id="open-project")
                    yield Button("Examples…", id="examples")
                    yield Button("TOML…", id="edit-input")
                    yield Button("Input ↓", id="save-input", tooltip="Export a runnable TOML file")
                    yield Button("States…", id="states")
                    yield Button("Analyze", id="analyze")
                    yield Button("Run to here", id="run-stage")
                    yield Button("Python...", id="edit-energies")
                    yield Button("Entrance...", id="select-entrance")
                    yield Button("Tasks…", id="tasks")
                    yield Button("Export…", id="export-report")
                    yield Button("S ↓", id="export-matrices", tooltip="Export S matrices (.ptsm)")
                    yield Button("< Page", id="report-previous")
                    yield Button("Page >", id="report-next")
        with Vertical(id="console"):
            yield Static("Ready", id="status", markup=False)
            yield ProgressBar(total=1, show_eta=False, id="progress")
            yield RichLog(id="log", max_lines=2000, highlight=False, markup=False, wrap=False)
        yield Footer()

    async def on_mount(self) -> None:
        """Reconnect to the newest persisted task and render the initial project."""
        jobs = recent_jobs(self.project)
        if jobs:
            self.job = jobs[0]
            self._active_job = next((job for job in jobs if job.status().get("status") in ("running", "queued")), None)
        self.set_interval(0.4, self.poll_job)
        await self.render_workspace()

    async def render_workspace(self) -> None:
        """Serialize layout updates from controls and background task refreshes."""
        async with self._render_lock:
            with self.batch_update():
                await self._update_workspace()

    async def _update_workspace(self, *, capture: bool = True) -> None:
        """Render applicable parameters or unchanged scientific report text."""
        if not self.is_running or not self.screen_stack or not self.workspace_screen.query("#headline"):
            return
        if capture:
            self.capture_inputs()
        self._rendering = True
        try:
            home = not self.project.system and self.step == 0
            self.workspace_screen.set_class(home, "home")
            self.workspace_screen.query_one("#console").set_class(self.job is None, "idle")
            self.workspace_screen.query_one("#headline", Static).update(
                f"PyTICC  {self.project.name or '(new project)'}  {self.project.source or '(unsaved)'}{' *' if self.dirty else ''}"
            )
            title = STEPS[self.step]
            if self.step == 2 and self.project.system.endswith(("_electric", "_magnetic")):
                title = f"Channels / {self.project.system.rsplit('_', 1)[1].title()} field"
            self.workspace_screen.query_one("#section-title", Static).update(title)
            self.workspace_screen.query_one("#system-context", Static).update(
                f"{geometry(self.project.system)}\n{model_name(self.project.system) or self.project.get('channels', 'approx')}"
                if self.project.system
                else ""
            )
            for index in range(len(STEPS)):
                for prefix in ("step", "small-step"):
                    button = self.workspace_screen.query_one(f"#{prefix}-{index}", Button)
                    button.set_class(index == self.step, "selected")
                    button.disabled = not self._available(index)
            context = self.workspace_screen.query_one("#context", Horizontal)
            form = self.workspace_screen.query_one("#form", VerticalScroll)
            show_report = self.step == 5 or self.step == 1 and self.monoview == "levels"
            await self._update_context(force=not capture)
            form.display = not show_report
            self.workspace_screen.query_one("#report", TextArea).display = show_report
            await self._update_form(show_report, force=not capture)
            native = self.project.native is not None
            compact = self.step == 0 and not self._details and self.project.system != "Archive"
            for identifier, visible in {
                "details": (self.step == 0 and not home and self.project.system != "Archive")
                or (
                    self.step in (1, 2)
                    and not native
                    and not show_report
                    and any(item.key == "extra" or item.key.endswith("_plugins") for item in fields(self.project, self.step, self.side))
                ),
                "operator": not show_report and bool(targets(self.project, self.step, self.side)),
                "examples": self.step == 0 and not compact and bool(examples()),
                "tasks": not compact or self.job is not None,
                "edit-input": native and self.step < 5,
                "save-input": native and self.step == 0 and not compact,
                "states": self.step == 6,
                "analyze": self.step == 6,
            }.items():
                self.workspace_screen.query_one(f"#{identifier}").display = visible
            self.workspace_screen.query_one("#details", Button).label = "Less" if self._details else "More settings"
            context.display = self.step == 5 or self.step == 1 and not native
            self.workspace_screen.query_one("#new-project").display = self.step == 0
            self.workspace_screen.query_one("#open-project").display = self.step == 0 and not compact
            self.workspace_screen.query_one("#edit-energies").display = self.step == 4 and (not native or self._energy_field() is not None)
            self.workspace_screen.query_one("#select-entrance").display = self.step == 4 and self.project.get("energy", "kind") == "collision"
            for identifier in ("export-report", "export-matrices", "report-previous", "report-next"):
                self.workspace_screen.query_one(f"#{identifier}").display = show_report
            run = self.workspace_screen.query_one("#run-stage", Button)
            run.display = self.step < 5 and self.project.system != "Archive"
            run.label = RUN_STAGES[min(self.step, 4)][0]
            if native:
                run.label = "Run (F5)"
            run.disabled = not self.project.system
            self.workspace_screen.query_one("#export-matrices").display = show_report and bool(
                self.job and (self.job.directory / "smatrix.ptsm").is_file()
            )
            if show_report:
                self.show_report()
        finally:
            self._rendering = False

    async def _update_context(self, *, force: bool) -> None:
        """Retain view selectors and update only their labels or options."""
        definitions = []
        if self.step == 1 and self.project.native is None:
            options = [(self.monomer_label(side), side) for side, kind in zip(("X", "Y"), SYSTEMS[self.project.system].kinds, strict=True) if kind]
            if self.side not in [side for _, side in options]:
                self.side = "X"
            definitions = [
                ("monomer-side", options, self.side),
                ("monomer-view", [("Parameters", "parameters"), ("Energy levels", "levels")], self.monoview),
            ]
        elif self.step == 5:
            reports = self.job.artifacts().get("reports", {}) if self.job else {}
            options = [(label, label) for label in reports] or [("No computed reports yet", "")]
            if self._report_label not in reports:
                self._report_label = (
                    "Field scan" if "Field scan" in reports else next((label for label in reports if label.startswith("S matrix")), options[0][1])
                )
            definitions = [("report-choice", options, self._report_label)]
        context = self.workspace_screen.query_one("#context", Horizontal)
        if force or tuple(child.id for child in context.children) != tuple(identifier for identifier, *_ in definitions):
            await context.remove_children()
            self._context_options = {}
            await context.mount(*[Select(options, value=value, allow_blank=False, id=identifier) for identifier, options, value in definitions])
        for identifier, options, value in definitions:
            control = context.query_one(f"#{identifier}", Select)
            with control.prevent(Select.Changed):
                if identifier in self._context_options and self._context_options[identifier] != options:
                    control.set_options(options)
                if control.value != value:
                    control.value = value
            self._context_options[identifier] = options

    async def _show_home(self, form: VerticalScroll) -> None:
        """Offer a ready example, an existing file or a blank system without loading a model."""
        self._fields = {}
        self._form_key = None
        await form.remove_children()
        available = examples()
        items = [Static("PyTICC", id="welcome-title"), Static("Quantum scattering calculations", id="welcome-caption")]
        if "ArHF" in available:
            items.append(Button("Open Ar + HF example", id="start-arhf"))
            items.append(Static("Review the input, then press F5 to run.", classes="welcome-note"))
        if available:
            items.append(Select([(name, name) for name in available], prompt="Browse examples", id="start-examples", compact=True))
        items.extend(
            [
                Button("Open file…    Ctrl+O", id="start-open"),
                Static("Calculation input, saved project or S matrix", classes="welcome-note"),
                Static("Start from scratch", id="start-title"),
                Select([(name, name) for name in MODELS], prompt="Choose a collision system", id="field-project-system", compact=True),
            ]
        )
        items.append(Static("Ctrl+Q  Quit", id="welcome-quit"))
        await form.mount(Vertical(*items, id="welcome"))
        form.scroll_home(animate=False)
        form.query_one(Button).focus()

    async def _update_form(self, show_report: bool, *, force: bool) -> None:
        """Add or remove dependent fields without rebuilding unaffected rows."""
        form = self.workspace_screen.query_one("#form", VerticalScroll)
        if not self.project.system and self.step == 0:
            await self._show_home(form)
            return
        key = (geometry(self.project.system) if self.step == 0 else self.project.system, self.step, self.side if self.step == 1 else "", show_report)
        if force or key != self._form_key:
            await form.remove_children()
            self._form_key = key
            if not show_report:
                await form.mount(Static("", id="form-notes", classes="form-note", markup=False))
        definitions = [] if show_report else fields(self.project, self.step, self.side)
        if self.step in (1, 2) and not self._details and self.project.native is None:
            definitions = [
                item
                for item in definitions
                if (item.key != "extra" and not item.key.endswith("_plugins")) or self.project.get(item.section, item.key).strip() not in ("", "{}")
            ]
        if self.step == 0 and not self._details and self.project.system != "Archive":
            if self.project.native is not None:
                definitions = [item for item in definitions if item.section == "params" and item.group == "System"]
            else:
                optional = {"name", "workdir", "lapack", "data_files", "kwargs"}
                definitions = [item for item in definitions if item.key not in optional]
                definitions = [replace(item, hint="") if item.key in ("system", "workspace", "directory") else item for item in definitions]
        self._fields = {}
        group = ""
        for definition in definitions:
            heading = definition.group if definition.group != group else ""
            group = definition.group
            self._fields[control_id(definition)] = replace(definition, group=heading)
        if show_report:
            return
        notes = form.query_one("#form-notes", Static)
        text = "\n".join(self._form_notes())
        notes.update(text)
        notes.display = bool(text)
        rows = {control_id(row.definition): row for row in form.query(FieldRow)}
        for identifier, row in rows.items():
            if identifier not in self._fields:
                await row.remove()
        previous = notes
        for index, (identifier, definition) in enumerate(self._fields.items(), 1):
            row = rows.get(identifier)
            if row is None:
                row = FieldRow(definition, self.project)
                await form.mount(row, after=previous)
            else:
                row.sync(definition)
                if form.children[index] is not row:
                    form.move_child(row, after=previous)
            previous = row

    def _form_notes(self) -> Iterator[str]:
        """Return explanatory text for the current parameters."""
        if self.step == 6:
            yield "Choose a .ptsm archive, pick States… and Analyze. Open Results to view or export the CSV."
        elif self.project.system == "Archive":
            yield "Offline archive. Open another input or use Post-process to compute observables."
        elif self.project.native is not None:
            if self.step == 0:
                system = self.project.system
                title = " · ".join(filter(None, (geometry(system), model_name(system))))
                yield f"{self.project.name}  ·  {title}    F5 runs the full calculation."
                if not self._details:
                    yield f"Results: {self.project.get('output', 'directory')}    More settings for paths and PES."
                yield "Only run trusted inputs and plugins."
            elif not self._fields:
                yield "No parameters in this section. Use TOML… to add optional settings."
            else:
                yield "Edit arrays in TOML syntax. Use TOML… for additional settings."
        elif self.step == 0:
            if not self.project.system:
                yield "Open an input or choose Examples… for current PyTICC systems. Select a system below for staged preparation."
            elif self.project.system.endswith("_hyperfine"):
                yield "Set the nuclear spins and hyperfine constants on Monomers for each partner with nuclear spin."
        elif self.step == 1:
            yield f"{self.monomer_label(self.side)} / {self.project.get(f'monomer_{self.side}', 'kind')}"
        elif self.step == 3 and self.project.system == "A+BC_Delves":
            yield "Delves surfaces are built during propagation. Use 'rho_min' for the first boundary."
        elif self.step == 4:
            if self.project.get("energy", "source") == "python":
                yield "Python-generated values are preserved when applied. Use Python... to edit or preview."
            if self.project.get("energy", "kind") == "collision":
                yield "Etot = Ecoll + E_int"
                if self.project.get("energy", "reference") == "selected":
                    from .cache import basis_key

                    if self.project.get("energy", "entrance_key").partition(":")[0] == basis_key(self.project):
                        yield self.project.get("energy", "entrance_label") or "Entrance channel selected."
                    else:
                        yield "Build channels and choose Entrance… for the current basis."

    def monomer_label(self, side: str) -> str:
        """Name both the actual species and its X/Y arrangement role."""
        values = self.project.sections[f"monomer_{side}"]
        atoms = element_values(self.project, side)
        species = (f"{atoms[0]}2" if len(atoms) == 2 and atoms[0] == atoms[1] else "".join(atoms)) if all(atoms) else "Not set"
        name = values.get("label") or species
        return f"{side}: {name} ({SYSTEMS[self.project.system].labels[0 if side == 'X' else 1]})"

    def _available(self, step: int) -> bool:
        if self.project.system == "Archive":
            return step in (0, 5, 6)
        if self.project.system == "ABC":
            return step in (0, 1, 5, 6)
        return step == 0 or bool(self.project.system)

    async def action_step(self, step: int) -> None:
        """Navigate without discarding either monomer's parameter values."""
        if not self._available(step):
            self.notify("This step is unavailable for the current project.", severity="warning")
            return
        if step == 6 and self.step != 6 and self.job and self.project.system != "Archive":
            archive = self.job.directory / "smatrix.ptsm"
            if archive.is_file():
                self.project.set("analysis", "archive", str(archive))
            elif not self.project.get("analysis", "archive"):
                self.project.set("analysis", "archive", self.job.artifacts().get("archive", ""))
        self.step = step
        self._report_page = 0
        await self.render_workspace()

    @on(Button.Pressed)
    async def pressed(self, event: Button.Pressed) -> None:
        """Dispatch visible mouse actions through the same keyboard operations."""
        identifier = event.button.id or ""
        if identifier.startswith(("step-", "small-step-")):
            await self.action_step(int(identifier.rsplit("-", 1)[1]))
        elif identifier == "start-arhf":
            self._open_path(examples()["ArHF"])
        elif identifier == "operator":
            self.capture_inputs()

            def attached(path: str | None) -> None:
                if path:
                    self._fields = {}
                    self._form_key = None
                    self.dirty = True
                    self.notify(f"Attached {path}. Ctrl+S saves the project.")
                    self.run_worker(self.render_workspace())

            self.push_screen(OperatorEditor(self.project, targets(self.project, self.step, self.side)), attached)
        elif identifier == "details":
            self._details = not self._details
            await self.render_workspace()
        elif identifier == "new-project":
            await self.action_new()
        elif identifier in ("open-project", "start-open"):
            self.action_open()
        elif identifier.startswith("browse-"):
            key = "field-" + identifier.removeprefix("browse-")
            self.browse_field(self._fields[key])
        elif identifier == "examples":
            self.push_screen(ExamplePicker(), self._open_path)
        elif identifier in ("edit-input", "save-input"):
            self._native_input(identifier == "save-input")
        elif identifier == "states":
            self.capture_inputs()
            path = self.project.path(self.project.get("analysis", "archive"))
            final = self.project.get("analysis", "final") if "field-analysis-final" in self._fields else None
            self.push_screen(StatePicker(path, self.project.get("analysis", "initial"), final), self._apply_states)
        elif identifier == "analyze":
            self.start("analysis")
        elif identifier == "run-stage":
            if self.project.native is not None:
                self.start("all")
            elif self.step == 0:
                self.capture_inputs()
                if self._project_ready():
                    await self.action_step(1)
            else:
                self.start(RUN_STAGES[self.step][1])
        elif identifier == "edit-energies":
            field = self._energy_field()
            self.push_screen(EnergyEditor(self.project, energy_key=field.label if field else ""), self.apply_energy_grid)
        elif identifier == "select-entrance":
            artifacts = self.job.artifacts() if self.job else {}
            if not artifacts.get("channels"):
                self.notify("Build channels first.", severity="warning")
            else:
                from .cache import basis_key

                if artifacts.get("basis_key") != basis_key(self.project):
                    self.notify("Build channels for the current basis first.", severity="warning")
                    return
                self.push_screen(EntrancePicker(artifacts), self.apply_entrance)
        elif identifier == "tasks":
            jobs = recent_jobs(self.project)
            if jobs:
                self.push_screen(JobPicker(jobs), self.select_job)
            else:
                self.notify("No saved tasks in this result directory.")
        elif identifier in ("export-report", "export-matrices"):
            self.export(identifier == "export-matrices")
        elif identifier in ("report-previous", "report-next"):
            self._report_page = max(0, self._report_page + (-1 if identifier == "report-previous" else 1))
            self.show_report()

    @on(Input.Changed)
    def input_changed(self, event: Input.Changed) -> None:
        """Keep typed form values in the project as they are edited."""
        if self._rendering or event.input.id not in self._fields:
            return
        if event.value != event.input.value:
            return
        if not event.input.is_attached or event.input is not self.workspace_screen.query_one(f"#{event.input.id}", Input):
            return
        self._set_field(self._fields[event.input.id], event.value)

    def _set_field(self, field: Field, value: str) -> bool:
        """Apply one changed input and retain a consistent dirty flag."""
        if self.project.get(field.section, field.key) == value:
            return False
        if field.section == "project" and field.key == "geometry":
            options = MODELS[value]
            self.change_system(options.get(model_name(self.project.system), next(iter(options.values()))))
        elif field.section == "project" and field.key == "model":
            self.change_system(MODELS[geometry(self.project.system)][value])
        else:
            self.project.set(field.section, field.key, value)
        self.dirty = True
        return True

    def capture_inputs(self) -> None:
        """Flush live edits before navigation can remove their widgets."""
        for control in self.workspace_screen.query(Select):
            if control.value is not Select.NULL:
                if control.id == "monomer-side":
                    self.side = str(control.value)
                elif control.id == "monomer-view":
                    self.monoview = str(control.value)
        for control in self.workspace_screen.query(Input):
            if control.id in self._fields:
                self._set_field(self._fields[control.id], control.value)

    @on(Select.Changed)
    async def selection_changed(self, event: Select.Changed) -> None:
        """Switch systems and views, or update explicit element choices."""
        if self._rendering or not self.is_running or not event.select.is_attached:
            return
        if event.value != event.select.value:
            return
        identifier = event.select.id or ""
        if event.value is Select.NULL and identifier in ("monomer-side", "monomer-view", "report-choice"):
            return
        if identifier == "start-examples" and event.value is not Select.NULL:
            self._open_path(examples()[str(event.value)])
            return
        if identifier == "field-project-system" and not self.project.system and event.value is not Select.NULL:
            if self.project.workspace is None:
                self.project.workspace = Path.cwd()
            if not self.project.get("output", "directory"):
                self.project.set("output", "directory", "results")
            self.change_system(next(iter(MODELS[str(event.value)].values())))
            self.dirty = True
            await self.render_workspace()
            return
        if identifier == "monomer-side":
            if str(event.value) == self.side:
                return
            self.side = str(event.value)
            await self.render_workspace()
        elif identifier == "monomer-view":
            if str(event.value) == self.monoview:
                return
            self.monoview = str(event.value)
            await self.render_workspace()
        elif identifier == "report-choice":
            self._report_label = str(event.value)
            self._report_page = 0
            self.show_report()
        elif identifier.startswith("element-"):
            _, side, position = identifier.split("-")
            value = "" if event.value is Select.NULL else str(event.value)
            if value == element_values(self.project, side)[int(position)]:
                return

            def set_element(value: str | None) -> None:
                if value is not None:
                    atoms = element_values(self.project, side)
                    atoms[int(position)] = value
                    self.project.set(f"monomer_{side}", "elements", repr(atoms))
                    self.dirty = True
                self.run_worker(self.render_workspace())

            if event.value == "Custom...":
                self.push_screen(
                    TextPrompt(
                        "Element / isotope label",
                        "",
                        placeholder="e.g. 15N",
                        hint="Enter a label without quotes. Supply this isotope's mass in the ordered Atomic masses list.",
                    ),
                    set_element,
                )
            else:
                set_element(value)
        elif identifier in self._fields:
            value = "" if event.value is Select.NULL else str(event.value)
            if self._fields[identifier].section in ("params", "analysis") and not value:
                return
            if self._set_field(self._fields[identifier], value):
                await self.render_workspace()

    def change_system(self, value: str) -> None:
        """Retain compatible monomers and reset fields belonging to another type."""
        if value != self.project.system:
            if self.project.get("monomer_X", "kind") == "Atom":
                for key in ("field_plugins", "zeeman", "m_values", "atom_structure"):
                    self.project.set("monomer_X", key, "")
            for key in ("strength", "field_unit", "reflection_symmetry", "interaction_plugins"):
                self.project.set("channels", key, "")
        self.project.system = value
        if not value:
            self._details = False
            self.step = 0
            return
        self.project.set("pes", "representation", "scalar")
        for side, kind in zip(("X", "Y"), SYSTEMS[value].kinds, strict=True):
            section = f"monomer_{side}"
            previous = self.project.get(section, "kind")
            if kind and previous != kind:
                old = self.project.sections.get(section, {})
                updated = new_monomer(kind, side)
                if previous in ("Atom", "FS atom", "HFS atom") and kind in ("FS atom", "HFS atom", "Atom"):
                    for key in (
                        "elements",
                        "label",
                        "masses_amu",
                        "L",
                        "S",
                        "atom_parity",
                        "j_levels",
                        "level_energies",
                        "level_unit",
                        "structureless",
                    ):
                        updated[key] = old.get(key, "")
                elif previous.lower().endswith("diatom") and kind.lower().endswith("diatom"):
                    for key in (
                        "elements",
                        "label",
                        "masses_amu",
                        "r",
                        "n_dvr",
                        "n_podvr",
                        "vmax",
                        "jmax",
                        "j_values",
                        "Lambda",
                        "S",
                        "reflection_parity",
                        "constants",
                    ):
                        updated[key] = old.get(key, "")
                self.project.sections[section] = updated
        self.project.sections["quadrature"] = {key: self.project.get("quadrature", key) for key in SYSTEMS[value].quadrature}
        self.project.set("energy", "entrance_key", "")
        if value.endswith(("_electric", "_magnetic")):
            self.project.set("channels", "approx", "exact")
        elif value == "A+BC_Delves":
            self.project.set("pes", "representation", "total")
            self.project.set("channels", "approx", "exact")
        elif value == "A+BC_diabatic":
            self.project.set("pes", "representation", "diabatic")
            self.project.set("channels", "approx", "exact")
        elif value == "A+BC_fine_structure":
            self.project.set("pes", "representation", "lambda")
        elif value.startswith("A+B_"):
            self.project.set("pes", "loader", "python")
        elif value == "A+BC_both_fs":
            self.project.set("pes", "representation", "lambda")

    def browse_field(self, field: Field) -> None:
        """Return selected paths directly to their corresponding scientific fields."""
        self.capture_inputs()
        value = self.project.get(field.section, field.key)
        if field.key == "sources":
            value = "."
        if field.key == "factory":
            value = value.rpartition(":")[0] or str(self.project.base_dir)
        base = self.project.base_dir
        if field.section == "pes" and field.key in ("sources", "wrapper", "manifest", "workdir"):
            base = self.project.path(self.project.get("pes", "directory"))
        initial = base / (value or ".")

        def selected(path: Path | None) -> None:
            if path:
                self.capture_inputs()
                if field.key == "sources":
                    text = self.project.get("pes", "sources")
                    try:
                        files = literal(text) if text.strip() else []
                        if not isinstance(files, list | tuple) or any(not isinstance(name, str) or not name.strip() for name in files):
                            raise ValueError("Use a list of filenames, e.g. ['arnopes.f'].")
                    except ValueError as error:
                        self.notify(str(error), title="Fortran source files", severity="error")
                        return
                    value = repr([*files, str(path)])
                elif field.key == "factory":
                    value = str(path) + ":" + (self.project.get("pes", "factory").rpartition(":")[2] or "make_pes")
                else:
                    value = str(path)
                self._set_field(field, value)
                for control in self.workspace_screen.query(Input).filter(f"#{control_id(field)}"):
                    control.value = value
                self.run_worker(self.render_workspace())

        self.push_screen(PathPicker(initial, directory=field.directory, title=field.label, base=base), selected)

    def _energy_field(self) -> Field | None:
        keys = ("energies_cm", "collision_energies_cm", "energies_eV")
        return next((f for f in self._fields.values() if f.section == "params" and f.label in keys), None)

    def apply_energy_grid(self, grid: EnergyGrid | None) -> None:
        """Persist Python source and the exact applied generated array."""
        if grid:
            if grid.values is not None:
                field = self._energy_field()
                if field is None:
                    return
                self.project.set("generator", field.label, grid.code)
                self.workspace_screen.query_one(f"#{control_id(field)}", Input).value = repr(grid.values)
            else:
                for key, value in (("code", grid.code), ("source", "python"), ("frozen_file", str(grid.file)), ("frozen_code_hash", grid.code_hash)):
                    self.project.set("energy", key, value)
            self.dirty = True
            self.notify(f"Applied {grid.count} energies.")
            self.run_worker(self.render_workspace())

    def apply_entrance(self, value: tuple[str, str] | None) -> None:
        """Retain a checked channel identity for collision-energy conversion."""
        if value:
            self.project.set("energy", "reference", "selected")
            self.project.set("energy", "entrance_key", value[0])
            self.project.set("energy", "entrance_label", value[1])
            self.dirty = True
            self.notify("Entrance state selected.")
            self.run_worker(self.render_workspace())

    def _project_ready(self) -> bool:
        """Require shared setup before leaving the first page or launching work."""
        for valid, message in (
            (
                self.project.system in SYSTEMS or self.project.native is not None or self.project.system == "Archive",
                "Select a system in Project / PES first.",
            ),
            (self.project.workspace is not None, "Choose a workspace in Project / PES first."),
            (bool(self.project.get("output", "directory").strip()), "Choose a result directory in Project / PES first."),
        ):
            if not valid:
                self.notify(message, severity="warning")
                return False
        return True

    def start(self, target: str) -> None:
        """Start a real computation without blocking the terminal event loop."""
        self.capture_inputs()
        if not self._project_ready():
            return
        active = self._active_job
        if not active or active.status().get("status") not in ("running", "queued"):
            active = next((job for job in recent_jobs(self.project) if job.status().get("status") in ("running", "queued")), None)
        if active:
            self.job = active
            self.notify("A task is running. Stop it or wait for completion.", severity="warning")
            return
        if target == "analysis":
            if not self.project.get("analysis", "archive").strip() or not self.project.get("analysis", "initial").strip():
                self.notify("Choose an archive and an initial state first.", severity="warning")
                return
        try:
            self.job = start_job(self.project, target)
            self.workspace_screen.query_one("#console").remove_class("idle")
            self._report_page = 0
            self._report_label = ""
            if self.step == 5:
                self.run_worker(self.render_workspace())
            self._active_job = self.job
            self._last_artifacts = ""
            self._last_status = ""
            self.workspace_screen.query_one("#log", RichLog).clear()
            self.workspace_screen.query_one("#status", Static).update(f"Starting {self.job.title}")
        except Exception as error:
            self.notify(str(error), severity="error")

    def action_run_all(self) -> None:
        """Run the full selected workflow with the current configuration snapshot."""
        self.start("analysis" if self.step == 6 or self.project.system == "Archive" else "all")

    def action_stop(self) -> None:
        """Request cleanup, then force-stop a worker if it has not exited."""
        job = self._active_job or self.job
        if job:
            job.cancel()
            self.set_timer(3, lambda: job.cancel(force=True) if job.status().get("status") in ("running", "queued") else None)

    async def poll_job(self) -> None:
        """Display actual stage events and synchronized numerical progress."""
        if not self.job or not self.is_running or not self.screen_stack or not self.workspace_screen.query("#headline"):
            return
        state = self.job.status()
        for event in self.job.events():
            self.workspace_screen.query_one("#log", RichLog).write(f"{event.get('level', event['kind']).upper()}  {event['text']}")
        status = state.get("status", "unknown")
        completed, total = state.get("completed"), state.get("total")
        detail = state.get("detail", "")
        counter = f" / {completed}/{total}" if total else ""
        coordinate = f" / R,rho={state['coordinate']:.6f} bohr" if state.get("coordinate") is not None else ""
        error = f" / {state['error']}" if state.get("error") else ""
        elapsed = state.get("elapsed_seconds", 0.0)
        if status == "running" and state.get("started_at"):
            elapsed = max(elapsed, (datetime.now(UTC) - datetime.fromisoformat(state["started_at"])).total_seconds())
        self.workspace_screen.query_one("#status", Static).update(f"{status.upper()} / {detail}{counter}{coordinate} / {elapsed:.1f}s{error}")
        progress = self.workspace_screen.query_one("#progress", ProgressBar)
        progress.total = total if total else (1 if status in ("complete", "failed", "cancelled") else None)
        progress.progress = completed or (1 if status == "complete" else 0)
        artifact_path = self.job.directory / "artifacts.toml"
        stamp = str(artifact_path.stat().st_mtime_ns) if artifact_path.exists() else ""
        if stamp != self._last_artifacts:
            self._last_artifacts = stamp
            if self.step == 5 or self.step == 1 and self.monoview == "levels":
                await self.render_workspace()
        if status != self._last_status:
            self._last_status = status
            if status == "failed":
                self.notify(state.get("error") or "Calculation failed; see run.log and error.txt.", severity="error", timeout=12)
            elif status == "complete":
                if self.job is self._active_job and self.step == 6 and state.get("target") == "analysis" and self.screen is self.workspace_screen:
                    await self.action_step(5)
                self.notify(f"Completed · {self.job.title}")

    def select_job(self, job: Job | None) -> None:
        """Inspect persisted task artifacts without relabeling them as current inputs."""
        if job:
            self.job = job
            self._last_artifacts = ""
            self._last_status = ""
            self._report_page = 0
            self.workspace_screen.query_one("#log", RichLog).clear()
            self.run_worker(self.action_step(5))

    def show_report(self) -> None:
        """Show original report text with paging for large scattering tables."""
        label = f"Monomer {self.side} levels" if self.step == 1 else self._report_label
        artifacts = self.job.artifacts() if self.job else {}
        filename = artifacts.get("reports", {}).get(label)
        reader = self.workspace_screen.query_one("#report", TextArea)
        self._report_file = None
        if not filename or not self.job:
            reader.load_text(
                f"{self.monomer_label(self.side) if self.step == 1 else 'Results'}\n\nNo computed report yet. Run the relevant preparation stage."
            )
            return
        path = self.job.directory / filename
        if Path(filename).name != filename or not path.is_file():
            reader.load_text("The saved report is unavailable.")
            return
        self._report_file = path
        page_size = 1500
        start = self._report_page * page_size
        with path.open(encoding="utf-8") as stream:
            lines = list(islice(stream, start, start + page_size + 1))
        self.workspace_screen.query_one("#report-next", Button).disabled = len(lines) <= page_size
        self.workspace_screen.query_one("#report-previous", Button).disabled = self._report_page == 0
        reader.load_text("".join(lines[:page_size]))
        self.workspace_screen.query_one("#section-title", Static).update(f"{label} · {self.job.title} · p. {self._report_page + 1}")

    def export(self, matrices: bool) -> None:
        """Export unchanged reports or a complex matrix archive with its channel metadata."""
        if not self.job:
            self.notify("No computed result to export.")
            return
        source = self.job.directory / "smatrix.ptsm" if matrices else self._report_file
        if not source or not source.is_file():
            self.notify("This artifact is not available yet.")
            return

        def selected(path: Path | None) -> None:
            if path:
                try:
                    if not path.exists() or not source.samefile(path):
                        shutil.copyfile(source, path)
                    self.notify(f"Saved {path}")
                except OSError as error:
                    self.notify(str(error), severity="error")

        self.push_screen(
            PathPicker(
                self.project.base_dir / source.name,
                save=True,
                title="Export S matrices (.ptsm)" if matrices else "Export report",
                base=self.project.base_dir,
                suffix=source.suffix,
            ),
            selected,
        )

    def action_save(self) -> None:
        """Save the explicit project configuration and Python generator source."""
        self.capture_inputs()
        if not self.project.source:
            self.action_save_as()
            return
        try:
            save_project(self.project, self.project.source)
            self.dirty = False
            self.notify(f"Saved {self.project.source}")
            self.run_worker(self.render_workspace())
        except (OSError, ValueError) as error:
            self.notify(str(error), severity="error")

    def action_save_as(self) -> None:
        """Choose a new TOML project filename."""

        def selected(path: Path | None) -> None:
            if path:
                try:
                    save_project(self.project, path)
                    self.dirty = False
                    self.notify(f"Saved {path}")
                    self.run_worker(self.render_workspace())
                except (OSError, ValueError) as error:
                    self.notify(str(error), severity="error")

        self.push_screen(
            PathPicker(
                self.project.source or self.project.base_dir / "pyticc-ui.toml",
                save=True,
                title="Save project",
                base=self.project.base_dir,
                suffix=".toml",
            ),
            selected,
        )

    async def replace_project(self, project: Project) -> None:
        """Load or clear all inputs and views without capturing controls from the previous project."""
        async with self._render_lock:
            self._fields = {}
            self.project = project
            self._details = False
            self.dirty = False
            self.step, self.side, self.monoview = (6 if project.system == "Archive" else 0), "X", "parameters"
            self.job = next(iter(recent_jobs(project)), None)
            self._last_artifacts = self._last_status = self._report_label = ""
            self._report_page = 0
            self._report_file = None
            self.workspace_screen.query_one("#log", RichLog).clear()
            self.workspace_screen.query_one("#report", TextArea).load_text("")
            self.workspace_screen.query_one("#status", Static).update("Ready")
            self.workspace_screen.query_one("#progress", ProgressBar).update(total=1, progress=0)
            await self._update_workspace(capture=False)

    async def action_new(self) -> None:
        """Start a new project with every calculation input unset."""
        await self.replace_project(new_project())

    def _open_path(self, path: Path | None) -> None:
        if path:
            try:
                self.run_worker(self.replace_project(load_project(path)))
            except Exception as error:
                self.notify(str(error), severity="error")

    def action_open(self) -> None:
        """Open a saved project, calculation or offline S-matrix archive."""
        self.push_screen(PathPicker(self.project.base_dir, title="Open project / input.toml / .ptsm", base=self.project.base_dir), self._open_path)

    def _apply_states(self, states: tuple[str, str] | None) -> None:
        if states:
            for key, value in zip(("initial", "final"), states, strict=True):
                self.project.set("analysis", key, value)
                for control in self.workspace_screen.query(f"#field-analysis-{key}").results(Input):
                    control.value = value
            self.dirty = True

    def _native_input(self, export: bool) -> None:
        self.capture_inputs()
        try:
            data = edited_input(self.project)
        except ValueError as error:
            self.notify(str(error), severity="error")
            return

        def save(path: Path | None) -> None:
            if path:
                try:
                    write_toml(path, data)
                    self.notify(f"Saved {path}")
                except (OSError, ValueError) as error:
                    self.notify(str(error), severity="error")

        def apply(data: dict[str, Any] | None) -> None:
            if data is not None:
                self.project.native = data
                self.project.system = system_name(data)
                self.project.sections.pop("params", None)
                self._fields = {}
                self._form_key = None
                if not self._available(self.step):
                    self.step = 0
                self.dirty = True
                self.run_worker(self.render_workspace())

        if export:
            self.push_screen(
                PathPicker(
                    self.project.base_dir / "input-copy.toml",
                    save=True,
                    suffix=".toml",
                    title="Export PyTICC input",
                    base=self.project.base_dir,
                    hint="Relative paths are unchanged. Save in the input base directory to preserve them.",
                ),
                save,
            )
        else:
            self.push_screen(InputEditor(data), apply)

    def action_help(self) -> None:
        """Explain supported terminal interactions and the configured workflow."""
        self.notify(
            "Mouse: select, edit, browse and scroll. Ctrl+N: new. Ctrl+O: open. Ctrl+S: save. Alt+1..7: steps. F5: run or analyze. F6: stop.",
            title="PyTICC",
            timeout=15,
        )
