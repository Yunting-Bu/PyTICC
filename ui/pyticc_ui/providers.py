"""Explicit Python factories and Fortran PES loading."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Project, literal


@dataclass
class PotentialBundle:
    """PES objects and optional prepared monomers owned by one worker.

    Members:
        values: dict - potential, monomer_X/Y callables and optional monomers.
        resources: list - objects whose close methods release compiled workers.
    """

    values: dict[str, Any]
    resources: list[Any] = field(default_factory=list)

    def close(self) -> None:
        """Release each distinct resource exactly once."""
        seen: set[int] = set()
        for value in reversed(self.resources):
            if id(value) not in seen and callable(getattr(value, "close", None)):
                seen.add(id(value))
                value.close()

    @property
    def potential(self) -> Any:
        """Return the explicitly supplied interaction or total PES."""
        return self.values["potential"]


def import_symbol(specification: str, workspace: Path) -> Any:
    """Resolve module:function or /path/file.py:function without executing shell text."""
    module_name, separator, attribute = specification.rpartition(":")
    if not separator or not attribute:
        raise ValueError("Use module:function or /path/file.py:function")
    if str(workspace) not in sys.path:
        sys.path.insert(0, str(workspace))
    file_path = Path(module_name).expanduser()
    if not file_path.is_absolute():
        file_path = workspace / file_path
    if module_name.endswith(".py") or file_path.is_file():
        file_path = file_path.resolve()
        name = f"_pyticc_ui_provider_{abs(hash(str(file_path)))}"
        specification_object = importlib.util.spec_from_file_location(name, file_path)
        if specification_object is None or specification_object.loader is None:
            raise ValueError(f"Cannot load Python provider {file_path}")
        module = importlib.util.module_from_spec(specification_object)
        sys.modules[name] = module
        if str(file_path.parent) not in sys.path:
            sys.path.insert(0, str(file_path.parent))
        specification_object.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    value: Any = module
    for name in attribute.split("."):
        value = getattr(value, name)
    return value


def load_potential(project: Project) -> PotentialBundle:
    """Load a concrete PES or a Python factory's explicit bundle."""
    import pyticc as ticc

    loader = project.get("pes", "loader")
    if loader == "python":
        factory = import_symbol(project.get("pes", "factory"), project.base_dir)
        kwargs = literal(project.get("pes", "kwargs").strip() or "{}")
        if not isinstance(kwargs, dict):
            raise ValueError("PES factory keyword arguments must be a dictionary")
        returned = factory(**kwargs)
        values = dict(returned) if isinstance(returned, dict) else {"potential": returned}
        if "potential" not in values:
            raise ValueError("A PES factory bundle must contain 'potential'")
        resources = list(values.get("resources", ())) + list(values.values())
        return PotentialBundle(values, resources)
    directory = project.path(project.get("pes", "directory"))
    representation = project.get("pes", "representation")
    functions = {
        "scalar": ticc.load_fortran_pes,
        "diabatic": ticc.load_fortran_diabatic_pes,
        "lambda": ticc.load_fortran_lambda_pes,
        "total": ticc.load_fortran_total_pes,
    }
    if representation not in functions:
        raise ValueError("Spin-resolved surfaces require a Python factory returning the corresponding PyTICC PES object")
    if loader == "manifest":
        sources: Any = directory / project.get("pes", "manifest")
        wrapper = None
    elif loader == "sources":
        names = literal(project.get("pes", "sources"))
        if not isinstance(names, list | tuple) or not names:
            raise ValueError("Fortran sources must be a nonempty list of filenames")
        sources = [directory / name for name in names]
        wrapper = directory / project.get("pes", "wrapper")
    else:
        raise ValueError(f"Unknown PES loader: {loader}")
    kwargs = {
        "workdir": directory / (project.get("pes", "workdir").strip() or "."),
        "lapack": literal(project.get("pes", "lapack").strip() or "False"),
    }
    if representation == "diabatic":
        kwargs["n_state"] = literal(project.get("pes", "n_state", "2"))
    potential = functions[representation](sources, wrapper, **kwargs)
    return PotentialBundle({"potential": potential}, [potential])


def monomer_potential(project: Project, bundle: PotentialBundle, side: str) -> Any:
    """Use the supplied isolated-molecule potential unless explicitly overridden.

    Inputs:
        project: Project - blank potential selects the corresponding PES component.
        bundle: PotentialBundle - loaded interaction and isolated-molecule potentials.
        side: str - X or Y monomer; a diabatic molecule uses monomer_values.
    Returns:
        Callable isolated-molecule potential supplied by the selected provider.
    """
    specification = project.get(f"monomer_{side}", "potential").strip()
    automatic = not specification or specification.lower() == "auto"
    if automatic:
        name = "monomer_values" if project.get(f"monomer_{side}", "kind") == "Diabatic diatom" else f"monomer_{side}"
        specification = f"pes.{name}"
    if specification.startswith("pes."):
        name = specification.removeprefix("pes.")
        value = bundle.values.get(name, getattr(bundle.potential, name, None))
    elif specification in bundle.values:
        value = bundle.values[specification]
    else:
        value = import_symbol(specification, project.base_dir)
    if not callable(value):
        if automatic:
            raise ValueError(
                f"Monomer {side}: the selected PES does not provide an isolated-molecule potential. "
                "Supply one through Monomer potential or the PES provider."
            )
        raise ValueError(
            f"Monomer {side} needs a callable potential: {specification}. Supply it in the PES factory bundle or select a Python callable."
        )
    return value
