"""Build and attach tensor plugins without executing callbacks in the editor."""

from __future__ import annotations

import asyncio
import keyword
import re
import tomllib
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Select, Static

from .config import Project
from .dialogs import TextPrompt
from .monomers import plugin_entries
from .native import _display, edited_input
from .schema import geometry


@dataclass(frozen=True)
class Target:
    """One operator basis and its input table."""

    label: str
    basis: str
    section: str
    key: str
    native_path: tuple[str, ...]


def targets(project: Project, step: int, side: str) -> list[Target]:
    """Offer only extension points supported by the selected calculation."""
    pair = geometry(project.system)
    if step not in (1, 2) or pair not in ("A+B", "A+BC", "AB+CD") or project.system == pair or project.system.endswith(("_Delves", "_diabatic")):
        return []
    data = project.native or {}
    spin = "fine_structure" if "fine_structure" in data and "spin" not in data else "spin"
    table = data.get(spin, {})
    field = project.system.partition("_")[2]
    hfs = any(isinstance(v, dict) and "I" in v for v in table.values()) if data else field == "hyperfine"
    if not data and field in ("electric", "magnetic"):
        from .config import literal

        for section, key in (("monomer_X", "atom_structure"), ("monomer_X", "extra"), ("monomer_Y", "extra")):
            try:
                values = literal(project.get(section, key).strip() or "{}")
            except ValueError:
                continue
            if isinstance(values, dict) and values.get("I") is not None:
                hfs = True
    if step == 2:
        basis = {"A+B": "AtomAtom", "A+BC": "AtomDiatom", "AB+CD": "DiatomDiatom"}[pair]
        return [Target("X + Y interaction", basis + ("_HFS" if hfs else "_FS"), "channels", "interaction_plugins", (spin, "interaction", "plugins"))]
    result = []
    for partner in "XY" if project.native is not None else side:
        section = "monomer_" + partner
        if partner == "Y" and (project.get(section, "reuse_X") == "True" or data.get("molecule_exchange")):
            continue
        atom = pair == "A+B" or (pair == "A+BC" and partner == "X")
        name = ("atom" if atom else "diatom") + ("_" + partner if pair != "A+BC" else "")
        if field in ("electric", "magnetic"):
            result.append(Target(f"{partner} · {field.title()} field", field.title(), section, "field_plugins", (field, "plugins_" + partner)))
        kind = project.get(section, "kind")
        if project.native is not None:
            if name not in table:
                continue
            nuclear = "I" in table[name]
        else:
            if (
                kind not in ("FS atom", "HFS atom", "FS diatom", "HFS diatom", "Electric diatom", "Magnetic diatom")
                or project.get(section, "structureless") == "True"
            ):
                continue
            nuclear = kind.startswith("HFS")
        path = (spin, name, "plugins")
        label = f"{partner} · {'Atom' if atom else 'Diatom'}"
        result.append(Target(label + " · Fine structure", "Atom_FS" if atom else "HundCaseA", section, "spin_plugins", path))
        if nuclear:
            result.append(Target(label + " · Hyperfine", "Atom_HFS" if atom else "HundCaseA_HFS", section, "spin_plugins", path))
    if pair == "A+BC" and project.native is not None:
        result.sort(key=lambda item: item.section != "monomer_Y")
    return result


def symbol_groups(basis: str, atom: bool = False) -> list[tuple[str, list[str]]]:
    """Use the same angular momenta and tensor names as the notebook guide."""
    from pyticc.tensor.guide import _symbols
    from pyticc.tensor.registry import BASES, PAIRS

    groups = [
        ("Arithmetic", ["+", "-", "*", "/", "**", "(", ")", ","]),
        ("Numbers", list("0123456789.")),
    ]
    if basis in ("Electric", "Magnetic"):
        electric = basis == "Electric"
        groups.append(("Coefficients", ["mu", "a", "c", "d"] if electric else ["g", "a", "d"]))
        groups.append(("Field", ["E", "Fz"] if electric else ["B", "Fz", "Sz", "Lz", "I1z", "I2z"]))
        groups.append(("Tensors", (["C("] if electric and not atom else []) + ["T("]))
        return groups

    key = BASES[basis]
    symbols = [name for name, *_ in _symbols(key) if not name.startswith(("T(", "E("))]
    if key in PAIRS:
        groups.append(("Radial", ["xi(R)", "a(R)", "b(R)", "v(R)", "d(R)"]))
        if PAIRS[key] == ("diatom", "diatom"):
            symbols.extend(["mu_X", "mu_Y"])
        groups.extend((f"Monomer {side}", [name for name in symbols if name.endswith("_" + side)]) for side in "XY")
        groups.append(("Relative", ["L", "C(2,R)"]))
        if key == "atom_diatom_fs":
            groups.append(("Surface", ["g(R,r,theta)", "[0]"]))
    else:
        names = {
            "atom_fs": ["A", "B"],
            "hund_a": ["A", "B", "D", "H", "gamma", "lambda_ss", "p_D"],
            "atom_hfs": ["a", "b"],
            "diatom_hfs": ["b_F", "c", "eQ"],
        }
        groups.append(("Coefficients", names[key]))
        groups.append(("Operators", symbols[:9]))
        if len(symbols) > 9:
            groups.append(("Tensors", symbols[9:]))
        if key == "hund_a":
            groups.append(("Components", ["E(", "[0]", "[+2]", "[-2]"]))
    groups.append(("Functions", ["dot(", "T(", "sqrt(", "anti(", "comm(", "hc(", "dagger(", "@"]))
    return groups


def _symbol_button(token: str, identifier: str) -> Button:
    labels = {"-": "−", "*": "×", "/": "÷", "**": "^"}
    button = Button(Content(labels.get(token, token)), name=token, id=identifier, classes="op-key")
    button.active_effect_duration = 0
    return button


def _inline(value: Any) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(_display(k, quoted=True) + "=" + _inline(v) for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(_inline, value)) + "]"
    return _display(value, quoted=True)


def attach(project: Project, target: Target, entry: dict[str, Any]) -> None:
    """Append to the editable input and preserve existing plugins and edits."""
    if project.native is None:
        entries = plugin_entries(project.get(target.section, target.key))
        project.set(target.section, target.key, _inline([*entries, entry]))
        return
    data = edited_input(project)
    table = data
    for part in target.native_path[:-1]:
        table = table.setdefault(part, {})
    key = target.native_path[-1]
    table.setdefault(key, []).append(entry)
    if data.get("molecule_exchange"):
        if key == "plugins_X":
            table.setdefault("plugins_Y", []).append(deepcopy(entry))
        elif target.native_path[-2] in ("atom_X", "diatom_X"):
            peer = target.native_path[-2].replace("_X", "_Y")
            data[target.native_path[0]].setdefault(peer, {}).setdefault("plugins", []).append(deepcopy(entry))
    project.native = data
    project.sections.pop("params", None)


class OperatorEditor(ModalScreen[str | None]):
    """Compose an expression, derive its coefficients and export a reusable plugin."""

    VERTICAL_BREAKPOINTS = [(0, "short"), (29, "tall")]
    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, project: Project, choices: list[Target]) -> None:
        super().__init__()
        self.project = project
        self.choices = choices
        self.custom_symbols: dict[str, list[str]] = {}
        self.model = None
        self.source = None
        self.busy = False

    @property
    def target(self) -> Target:
        """Return the currently selected basis."""
        return self.choices[int(self.query_one("#op-target", Select).value)]

    def compose(self) -> ComposeResult:
        """Combine mouse input with a directly editable tensor expression."""
        with Vertical(classes="dialog", id="operator-dialog"):
            yield Static("Custom operator", classes="dialog-title")
            with VerticalScroll(id="operator-form"):
                yield Select([(t.label, i) for i, t in enumerate(self.choices)], value=0, allow_blank=False, id="op-target", compact=True)
                yield Input(placeholder="Click symbols below or type a formula", id="op-expression", select_on_focus=False, compact=True)
                yield Vertical(id="op-palette")
                yield Static("Energy unit for coefficients (fields in atomic units)", classes="form-note")
                yield Select(
                    [(x, x) for x in ("au", "cm-1", "MHz", "Hz", "kHz", "GHz", "K", "eV", "kcal/mol")],
                    value="au",
                    allow_blank=False,
                    id="op-unit",
                    compact=True,
                )
                yield Vertical(id="op-values")
                yield Static("New plugin directory, relative to the input base or workspace", classes="form-note")
                yield Input(placeholder="operators/my_term", id="op-path", compact=True)
            yield Static("", id="op-message", markup=False)
            with Horizontal(classes="dialog-actions"):
                yield Button("Derive", id="op-derive")
                yield Button("Export + use", id="op-use", disabled=True)
                yield Button("Cancel", id="op-cancel")

    @on(Select.Changed, "#op-target")
    async def change_target(self) -> None:
        """Show individual symbols for the selected basis."""
        atom = geometry(self.project.system) == "A+B" or (geometry(self.project.system) == "A+BC" and self.target.section == "monomer_X")
        palette = self.query_one("#op-palette", Vertical)
        await palette.remove_children()
        rows = []
        for i, (title, tokens) in enumerate(symbol_groups(self.target.basis, atom)):
            buttons = [_symbol_button(token, f"op-key-{i}-{j}") for j, token in enumerate(tokens)]
            if title in ("Coefficients", "Radial"):
                for j, token in enumerate(self.custom_symbols.get(self.target.basis, [])):
                    buttons.append(_symbol_button(token, f"op-custom-{j}"))
                buttons.append(Button("+", id="op-add", name=title, tooltip="Add a radial function" if title == "Radial" else "Add a coefficient"))
            rows.append(Horizontal(Static(title), *buttons, classes="op-group"))
        await palette.mount(*rows)
        self.query_one("#op-expression", Input).value = ""
        base = f"operators/{self.target.basis}_{self.target.section.removeprefix('monomer_')}"
        path = base
        index = 1
        while self.project.path(path).exists():
            index += 1
            path = f"{base}_{index}"
        self.query_one("#op-path", Input).value = path
        self.query_one("#op-unit", Select).value = "au"
        self.query_one("#op-message", Static).update(f"{self.target.basis} · Derive to enter coefficients.")
        await self.query_one("#op-values").remove_children()
        self.query_one("#op-use", Button).disabled = True

    @on(Button.Pressed, "#op-add")
    def add_symbol(self, event: Button.Pressed) -> None:
        """Create a reusable symbol without changing the current expression."""
        from pyticc.tensor.syntax import _RADIAL_RESERVED, _RESERVED

        add = event.button
        radial = add.name == "Radial"
        basis = self.target.basis
        reserved = _RADIAL_RESERVED if radial else _RESERVED
        if basis in ("Electric", "Magnetic"):
            reserved = {"E", "B", "Fz", "Lz", "Sz", "I1z", "I2z", "C", "T"}

        async def register(name: str | None) -> None:
            if not name:
                return
            if radial:
                name = name.removesuffix("(R)").strip()
            if not re.fullmatch("[A-Za-z][A-Za-z0-9_]*", name) or keyword.iskeyword(name) or name in reserved or name == "unit":
                self.query_one("#op-message", Static).update("Invalid or reserved name. Start with a letter and use letters, digits or underscores.")
                return
            token = f"{name}(R)" if radial else name
            for key in self.query(".op-key"):
                if key.name == token:
                    key.focus()
                    return
            symbols = self.custom_symbols.setdefault(basis, [])
            key = _symbol_button(token, f"op-custom-{len(symbols)}")
            await add.parent.mount(key, before=add)
            symbols.append(token)
            self.query_one("#op-message", Static).update(f"Click {token} to insert it at the cursor.")
            key.focus()

        prompt = TextPrompt(
            "Radial function name" if radial else "Coefficient name",
            "",
            placeholder="my_so" if radial else "dip_HF",
            hint="The editor adds (R) automatically." if radial else "Use a letter first, then letters, digits or underscores.",
        )
        self.app.push_screen(prompt, register)

    @on(Button.Pressed, ".op-key")
    def insert_symbol(self, event: Button.Pressed) -> None:
        """Replace the selection or insert at the last caret position."""
        box = self.query_one("#op-expression", Input)
        start, end = sorted(box.selection)
        box.replace(event.button.name or "", start, end)
        box.focus(scroll_visible=False)

    @on(Input.Changed, "#op-expression")
    def invalidate(self) -> None:
        """Require a new derivation after editing the expression."""
        self.query_one("#op-use", Button).disabled = True
        self.query_one("#op-values").display = False
        self.query_one("#op-message", Static).update(f"{self.target.basis} · Derive to enter coefficients.")

    @on(Button.Pressed, "#op-derive")
    @on(Button.Pressed, "#op-use")
    async def process(self, event: Button.Pressed) -> None:
        """Check the formula and bind inputs before publishing generated code."""
        from pyticc.tensor import derive

        if self.busy:
            return
        self.busy = True
        message = self.query_one("#op-message", Static)
        target = self.target
        expr = self.query_one("#op-expression", Input).value.strip()
        try:
            if not expr:
                raise ValueError("Enter an expression first.")
            if event.button.id == "op-derive":
                message.update("Deriving…")
                model = await asyncio.to_thread(derive, target.basis, expr)
                if target.basis == "Electric" and target.section == "monomer_X" and geometry(self.project.system) == "A+BC":
                    if any(factor.tensor == "C" for factor in model.factors):
                        raise ValueError("C(k) requires a diatom. Choose Y or supply an atomic reduced tensor.")
                box = self.query_one("#op-values", Vertical)
                await box.remove_children()
                for i, (name, kind) in enumerate(model.parameters.items()):
                    hint = {"constant": "number", "reduced": "matrix [[...]]", "radial": "file.py:function", "quadrature": "file.py:function"}[kind]
                    await box.mount(Static(f"{name}  ·  {kind}", markup=False), Input(placeholder=hint, id=f"op-value-{i}", compact=True))
                box.display = True
                self.source = (target, expr)
                self.model = model
                self.query_one("#op-use", Button).disabled = False
                message.update(f"{target.basis} · Check coefficients before adding to existing terms.")
                self.query_one("#op-value-0" if model.parameters else "#op-path", Input).focus()
                return
            if self.source != (target, expr):
                raise ValueError("Derive the current expression first.")
            path = self.query_one("#op-path", Input).value.strip()
            if not path or self.project.path(path).exists():
                raise ValueError("Enter a new plugin directory. Existing paths are preserved.")
            unit = str(self.query_one("#op-unit", Select).value)
            params = {}
            check = {}
            for i, (name, kind) in enumerate(self.model.parameters.items()):
                raw = self.query_one(f"#op-value-{i}", Input).value.strip()
                if kind in ("radial", "quadrature"):
                    file, _, callback = raw.rpartition(":")
                    if not callback.isidentifier() or not self.project.path(file).is_file():
                        raise ValueError(f"{name}: enter an existing file.py:function")
                    params[name] = raw
                    check[name] = lambda *args: 0.0
                else:
                    if not raw:
                        raise ValueError(f"Enter {name}.")
                    params[name] = check[name] = tomllib.loads("value = " + raw)["value"]
            if "unit" in params:
                raise ValueError("The parameter name unit is reserved. Rename it in the expression.")
            self.model.bind(check, unit=unit)
            message.update("Validating and exporting…")
            draft = deepcopy(self.project)
            attach(draft, target, {"path": path, "parameters": {**params, "unit": unit}})
            await asyncio.to_thread(self.model.export, self.project.path(path))
            self.project.native = draft.native
            self.project.sections = draft.sections
            self.dismiss(path)
        except Exception as error:
            message.update(str(error))
        finally:
            self.busy = False

    @on(Button.Pressed, "#op-cancel")
    def action_cancel(self) -> None:
        """Close without publishing a plugin."""
        if not self.busy:
            self.dismiss(None)
