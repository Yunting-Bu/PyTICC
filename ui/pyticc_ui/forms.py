"""Compact typed form rows with element and filesystem controls."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.events import DescendantFocus
from textual.widgets import Button, Input, Label, Select, Static

from .config import Project, literal
from .schema import Field

ELEMENTS = ("H", "D", "He", "Li", "B", "C", "N", "O", "F", "S", "Cl", "Ar", "K", "Rb")


def control_id(field: Field) -> str:
    """Return a stable widget identifier for a project field."""
    return f"field-{field.section}-{field.key}"


def element_values(project: Project, side: str) -> list[str]:
    """Return chosen element labels or empty slots for the monomer's atom count."""
    values = project.sections[f"monomer_{side}"]
    if values["elements"].strip():
        return list(literal(values["elements"]))
    count = 1 if values["kind"] in ("Atom", "FS atom", "HFS atom") else 3 if values["kind"] in ("Triatom", "Delves") else 2
    return [""] * count


class FieldRow(Vertical):
    """One plain terminal row with a label, value and optional picker."""

    def __init__(self, definition: Field, project: Project) -> None:
        super().__init__(classes="field-row")
        self.definition, self.project = definition, project
        self._symbols = element_values(project, definition.section[-1]) if definition.key == "elements" else []

    def compose(self) -> ComposeResult:
        """Build mouse-accessible controls without importing the scientific runtime."""
        field = self.definition
        value = self.project.get(field.section, field.key)
        if field.group:
            yield Static(field.group, markup=False, classes="table-heading")
        with Horizontal(classes="field-input"):
            yield Label(field.label, classes="field-label", markup=False)
            if field.key == "elements":
                side = field.section[-1]
                with Horizontal(classes="element-controls"):
                    for index, symbol in enumerate(element_values(self.project, side)):
                        options = (*ELEMENTS, *((symbol,) if symbol and symbol not in ELEMENTS else ()), "Custom...")
                        yield Select(
                            [(name, name) for name in options],
                            value=symbol or Select.NULL,
                            allow_blank=True,
                            prompt="Select element",
                            id=f"element-{side}-{index}",
                            compact=True,
                            classes="field-control element-select",
                        )
            elif field.choices:
                yield Select(
                    [(name, name) for name in field.choices],
                    value=value if value in field.choices else Select.NULL,
                    allow_blank=field.section not in ("analysis", "params", "project"),
                    prompt=field.placeholder or "Select...",
                    id=control_id(field),
                    classes="field-control",
                    compact=True,
                )
            else:
                yield Input(value, placeholder=field.placeholder, id=control_id(field), classes="field-control", compact=True)
            if field.path:
                yield Button("Add..." if field.key == "sources" else "Browse...", id=f"browse-{field.section}-{field.key}", classes="browse-button")
        if field.hint:
            yield Static(field.hint, id=f"hint-{field.section}-{field.key}", classes="field-hint", markup=False)

    def sync(self, definition: Field) -> None:
        """Update values and help while retaining the controls, focus and cursor."""
        if definition != self.definition:
            self.query_one(".field-label", Label).update(definition.label)
            for hint in self.query(".field-hint").results(Static):
                hint.update(definition.hint)
        self.definition = definition
        value = self.project.get(definition.section, definition.key)
        if definition.key == "elements":
            symbols = element_values(self.project, definition.section[-1])
            for index, (control, symbol) in enumerate(zip(self.query(".element-select"), symbols, strict=True)):
                with control.prevent(Select.Changed):
                    if symbol and symbol not in ELEMENTS and symbol != self._symbols[index]:
                        control.set_options([(name, name) for name in (*ELEMENTS, symbol, "Custom...")])
                    if control.value != (symbol or Select.NULL):
                        control.value = symbol or Select.NULL
            self._symbols = symbols
        elif definition.choices:
            control = self.query_one(Select)
            control.prompt = definition.placeholder
            target = value if value in definition.choices else Select.NULL
            if control.value != target:
                with control.prevent(Select.Changed):
                    control.value = target
        else:
            control = self.query_one(Input)
            control.placeholder = definition.placeholder
            if control.value != value:
                with control.prevent(Input.Changed):
                    control.value = value

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        """Keep the focused input and its explanation in view together."""
        self.scroll_visible(animate=False)
