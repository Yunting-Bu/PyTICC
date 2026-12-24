"""Core text reports and lossless scattering-result archives."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import tomli_w

from .config import Project
from .monomers import species_name
from .schema import SYSTEMS


def format_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Format a plain text table with the existing report alignment."""
    text = [[str(value) for value in row] for row in rows]
    widths = [max([len(header), *[len(row[index]) for row in text]]) for index, header in enumerate(headers)]

    def line(row: list[Any]) -> str:
        return "  ".join(str(value).rjust(width) for value, width in zip(row, widths, strict=True))

    return "\n".join([line(headers), "  ".join("-" * width for width in widths), *[line(row) for row in text]])


def relative_levels(monomer: Any, block: Any) -> np.ndarray:
    r"""Return a block's energies relative to its physical monomer zero.

    Formula:
        e_tau = E_tau - E_zero for ordinary eigenblocks.
        e_tau = (E_ref - E_zero) + delta_E_tau for hyperfine blocks,
        tau=0,...,n_level-1. All energies are in Hartree. E_ref is only a
        numerical offset; subtracting the physical E_zero first preserves
        the small hyperfine eigenvalues delta_E_tau.
    """
    if hasattr(block, "two_m"):
        return block.relative_energies
    if hasattr(block, "relative_energies"):
        return (block.reference_energy - monomer.energy_zero) + np.asarray(block.relative_energies)
    return np.asarray(block.energies) - monomer.energy_zero


def level_report(monomer: Any) -> str:
    """Use PyTICC's level formatters and explicit adapters for other monomer types."""
    from pyticc import AU2CM, Electric, Magnetic, Triatom, report
    from pyticc.basis.monomer import AtomSpec, DiabaticDiatom, DiatomBasis
    from pyticc.spin import Monomer

    if isinstance(monomer, DiatomBasis | DiabaticDiatom | Triatom):
        return report.rovib_levels(monomer)
    if isinstance(monomer, Monomer):
        return report.rovib_levels(monomer)
    if isinstance(monomer, Electric | Magnetic):
        magnetic = isinstance(monomer, Magnetic)
        return format_table(
            ["m", *(["parity"] if magnetic else []), "alpha", "E_int/cm-1"],
            [
                [b.m, *([b.parity] if magnetic else []), i, f"{energy * AU2CM:.8f}"]
                for b in monomer.blocks
                for i, energy in enumerate(b.relative_energies)
            ],
        )
    if isinstance(monomer, AtomSpec):
        return format_table(["j", "E_int/cm-1"], [[0, "0.00000000"]])
    if hasattr(monomer, "mis_iter"):
        states = sorted(monomer.mis_iter(float("inf")), key=lambda state: state.Eint)
        keys = [key for key in ("electronic_state", "v", "t", "j") if any(getattr(state, key, None) is not None for state in states)]
        return format_table([*keys, "E_int/cm-1"], [[*[getattr(state, key, None) for key in keys], f"{state.Eint * AU2CM:.8f}"] for state in states])
    return "Delves arrangement levels are available after channel preparation."


def lowest_level(monomer: Any) -> float:
    """Return the lowest prepared physical monomer threshold, independent of J/P."""
    if hasattr(monomer, "mis_iter"):
        return min(float(state.Eint) for state in monomer.mis_iter(float("inf")))
    if hasattr(monomer, "blocks"):
        return min(float(np.min(relative_levels(monomer, block))) for block in monomer.blocks)
    if hasattr(monomer, "energies"):
        return float(np.min(monomer.energies))
    if hasattr(monomer, "thresholds"):
        return float(np.min(monomer.thresholds))
    raise ValueError("Select an explicit entrance state for this monomer representation")


def entrance_cells(record: dict[str, Any], system: str) -> dict[str, str]:
    """Show physical quantum numbers and a one-based channel number, leaving the stored key intact."""
    from pyticc.constants import AU2CM

    state = record["identity"]
    cells = {}
    single = system in ("A+BC", "A+BCD", "A+BC_diabatic", "A+BC_fine_structure")
    plain = system in ("A+BC", "AB+CD")
    angular = "f" if system.endswith("hyperfine") else "j"

    def number(key: str) -> float | None:
        if "two_" + key in state:
            return state["two_" + key] / 2
        return state.get(key)

    for side in ("X", "Y"):
        if side == "X" and single:
            continue
        suffix = "_" + side
        block = state.get(side, state.get("mis" + suffix, {}))
        for key, label in (("electronic_state", "state"), ("v", "v"), ("t", "t")):
            if key in block:
                cells[label + suffix] = str(block[key])
        if "j" in block or "f" in block:
            cells[angular + suffix] = f"{block.get('j', block.get('f')):g}"
        if not plain:
            for key, label in (("tau", "τ"), ("epsilon", "ε")):
                if key in block:
                    cells[label + suffix] = str(block[key])
        for key, label in (("m", "m"), ("parity", "ε"), ("alpha", "α")):
            value = number(key + suffix)
            if value is not None:
                cells[label + suffix] = f"{value:g}"
    for key, label in (
        ("arrangement", "a"),
        ("v", "v"),
        ("j", "j"),
        ("fXY", angular + "_XY"),
        ("j_couple", "j_XY"),
        ("K", "K"),
        ("l", "l"),
        ("m_l", "m_l"),
    ):
        value = number(key)
        if value is not None and not (label.endswith("_XY") and single):
            cells[label] = f"{value:g}"
    threshold = record["threshold"] * AU2CM
    if single:
        cells = {key.removesuffix("_Y"): value for key, value in cells.items()}
    precise = system.endswith("hyperfine") or system.endswith(("_magnetic", "_electric")) or 0 < abs(threshold) < 1e-5
    energy = f"{threshold:.12f}".rstrip("0").rstrip(".") if precise else f"{threshold:.6f}"
    return {"n": str(record["index"] + 1), "E_int (cm⁻¹)": energy, **cells}


def channel_records(basis: Any) -> list[dict[str, Any]]:
    """Store channel identities and thresholds without serializing Python objects."""

    def scalar_fields(value: Any) -> dict[str, Any]:
        if not dataclasses.is_dataclass(value):
            return {}
        result: dict[str, Any] = {}
        for item in dataclasses.fields(value):
            if item.name in ("E_int", "Eint"):
                continue
            data = getattr(value, item.name)
            if isinstance(data, np.generic):
                data = data.item()
            if isinstance(data, str | int | float | bool):
                if item.name.startswith("two_"):
                    result[item.name[4:]] = data / 2
                else:
                    result[item.name] = data
            elif dataclasses.is_dataclass(data):
                result[item.name] = scalar_fields(data)
        return result

    thresholds = getattr(basis, "energies", None)
    if thresholds is None:
        thresholds = getattr(basis, "E_int", None)
    if thresholds is None:
        thresholds = np.asarray([channel.E_int for channel in basis])
    records = []
    qns = getattr(basis, "qns", None)
    for index, energy in enumerate(thresholds):
        if qns is not None:
            identity = dict(zip(("arrangement", "v", "j", "K"), map(int, qns[index]), strict=True))
        else:
            channel = basis[index]
            identity = scalar_fields(channel)
            for side in ("X", "Y"):
                monomer = getattr(basis, f"monomer_{side}", None)
                if side == "X" and monomer is None:
                    monomer = getattr(basis, "atom", None)
                if side == "Y" and monomer is None:
                    monomer = getattr(basis, "monomer", None)
                block_index = getattr(channel, f"block_{side}", getattr(channel, "block", None) if side == "Y" else None)
                level_index = getattr(channel, f"level_{side}", None)
                if block_index is not None and monomer is not None:
                    block = monomer.blocks[block_index]
                    angular = {"f": block.two_f / 2} if hasattr(block, "two_f") else {"j": block.two_j / 2}
                    identity[side] = {
                        **({"v": block.v} if block.v is not None else {}),
                        **angular,
                        "epsilon": block.parity,
                        "tau": getattr(channel, f"tau_{side}", getattr(channel, "tau", None)),
                    }
                elif level_index is not None and monomer is not None:
                    identity[side] = {"j": monomer.j_levels[level_index] / 2, "epsilon": monomer.atom_parity}
        records.append(
            {"index": index, "threshold": float(energy), "identity": identity, "key": hashlib.sha256(tomli_w.dumps(identity).encode()).hexdigest()}
        )
    return records


def save_monomer_reports(project: Project, monomers: dict[str, Any], directory: Path) -> dict[str, str]:
    """Write separately named X/Y energy-level reports with explicit zeros."""
    reports = {}
    for side, monomer in monomers.items():
        label = f"Monomer {side}: {species_name(project, side)} ({SYSTEMS[project.system].labels[0 if side == 'X' else 1]})"
        zero = getattr(monomer, "energy_zero", 0.0)
        text = f"{label}\nType: {type(monomer).__name__}\nPhysical energy zero: {zero:.16E} Hartree\n\n{level_report(monomer)}"
        filename = f"levels_{side}.txt"
        (directory / filename).write_text(text, encoding="utf-8")
        reports[f"Monomer {side} levels"] = filename
    return reports


def save_text_report(directory: Path, label: str, filename: str, text: str, reports: dict[str, str]) -> None:
    """Save the unchanged core report text and a matching CSV when tabular."""
    (directory / filename).write_text(text, encoding="utf-8")
    reports[label] = filename
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if index and line.strip() and set(line) <= {"-", " "}:
            headers = lines[index - 1].split()
            rows = [row.split() for row in lines[index + 1 :] if row.strip()]
            if all(len(row) == len(headers) for row in rows):
                with (directory / Path(filename).with_suffix(".csv")).open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(headers)
                    writer.writerows(rows)
            break


def save_result(result: Any, directory: Path, reports: dict[str, str]) -> dict[str, Any]:
    """Archive complex matrices by energy and approximation block and reuse core reports."""
    from pyticc import FieldScanResult, Triatom, postprocess, report
    from pyticc.result import CoupledStatesResult

    metadata = {"result_type": type(result).__name__}
    if isinstance(result, Triatom):
        save_text_report(directory, "Triatom levels", "levels.txt", report.rovib_levels(result), reports)
        return metadata
    archive = postprocess.save_smatrix(directory / "smatrix.ptsm", result)
    metadata["archive"] = archive.name
    if isinstance(result, FieldScanResult):
        save_text_report(directory, "Field scan", "field_scan.txt", report.field_scan(result), reports)
    else:
        if "Channels" not in reports:
            save_text_report(directory, "Channels", "channels.txt", report.channels(result.basis), reports)
        if "Open / closed channels" not in reports:
            save_text_report(directory, "Open / closed channels", "open_closed.txt", report.open_closed(result.basis, result.Etot), reports)
    if isinstance(result, CoupledStatesResult):
        save_text_report(directory, "K blocks", "k_blocks.txt", report.k_blocks(result.blocks), reports)
        for i, block in enumerate(result.blocks):
            save_text_report(
                directory,
                f"S matrix / block {i} (K={block.block.center_K:g})",
                f"smatrix_block_{i}.txt",
                report.smatrix(result, block_index=i),
                reports,
            )
    else:
        save_text_report(directory, "S matrix", "smatrix.txt", report.smatrix(result), reports)
    return metadata
