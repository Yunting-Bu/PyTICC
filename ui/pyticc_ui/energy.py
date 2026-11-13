"""Python/NumPy energy generation and explicit threshold references."""

from __future__ import annotations

import argparse
import hashlib
import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .config import Project, literal, write_json


def generate_values(project: Project) -> np.ndarray:
    """Generate a finite one-dimensional array in the explicitly selected unit.

    Python mode executes user-authored code in this worker process with NumPy
    available as np. The result is assigned to energies, or supplied as one
    expression. This is an ordinary local Python execution environment.
    """
    source = project.get("energy", "source")
    if source == "values":
        values = literal(project.get("energy", "values"))
    elif source == "file":
        path = project.path(project.get("energy", "file"))
        values = np.load(path, allow_pickle=False) if path.suffix == ".npy" else np.loadtxt(path, ndmin=1)
    elif source == "python":
        code = project.get("energy", "code")
        frozen = project.get("energy", "frozen_file")
        if frozen and project.get("energy", "frozen_code_hash") == hashlib.sha256(code.encode()).hexdigest():
            path = project.path(frozen)
            if not path.is_file():
                raise ValueError("The applied energy array is missing. Open Python... and preview/apply again.")
            values = np.load(path, allow_pickle=False)
        else:
            namespace: dict[str, Any] = {"np": np, "__name__": "__pyticc_energy__"}
            try:
                expression = compile(code, "<energy generator>", "eval")
            except SyntaxError:
                exec(compile(code, "<energy generator>", "exec"), namespace)
                if "energies" not in namespace:
                    raise ValueError("Assign the generated one-dimensional array to 'energies'") from None
                values = namespace["energies"]
            else:
                values = eval(expression, namespace)
    else:
        raise ValueError(f"Unknown energy source: {source}")
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not result.size or not np.all(np.isfinite(result)):
        raise ValueError("Energies must be a nonempty, finite, one-dimensional numeric array")
    if project.get("energy", "kind") == "collision" and np.any(result < 0):
        raise ValueError("Collision energies cannot be negative")
    return result


def summary(values: np.ndarray, unit: str) -> dict[str, Any]:
    """Return small preview metadata without retaining the full array in the UI."""
    return {
        "count": int(values.size),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "unit": unit,
        "first": values[:6].tolist(),
        "last": values[-6:].tolist(),
        "unique": int(np.unique(values).size),
    }


def total_energies(project: Project, reference: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    r"""Convert the selected energy array to PyTICC total energies.

    Formula:
        E_tot[i] = c_unit E_input[i] + E_ref for collision-energy input;
        E_tot[i] = c_unit E_input[i] for total-energy input,
        i=0,...,n_energy-1. c_unit is PyTICC's selected-unit-to-Hartree
        conversion. E_ref is the entrance threshold in Hartree relative to
        the same monomer zeros as the channel basis. No J/P-dependent
        threshold subtraction is applied.

    Returns:
        input_values: ndarray - selected-unit values, shape (n_energy,).
        energies: ndarray - total energies in Hartree, shape (n_energy,).
    """
    from pyticc.constants import energy_to_au

    values = generate_values(project)
    energies = values * energy_to_au(1.0, project.get("energy", "unit"))
    if project.get("energy", "kind") == "collision":
        if not np.isfinite(reference):
            raise ValueError("The entrance threshold must be finite")
        energies = energies + reference
    return values, energies


def main() -> None:
    """Generate a preview in a separate process and write a small JSON response."""
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        project = Project.from_dict(json.loads(args.project.read_text(encoding="utf-8")))
        values = generate_values(project)
        np.save(args.output.with_suffix(".npy"), values, allow_pickle=False)
        write_json(args.output, {"status": "complete", **summary(values, project.get("energy", "unit"))})
    except Exception as error:
        write_json(args.output, {"status": "failed", "error": str(error), "traceback": traceback.format_exc()})
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
