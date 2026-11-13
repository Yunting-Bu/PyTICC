"""Core text reports and lossless scattering-result archives."""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import Project, write_json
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
    if hasattr(block, "relative_energies"):
        return (block.reference_energy - monomer.energy_zero) + np.asarray(block.relative_energies)
    return np.asarray(block.energies) - monomer.energy_zero


def level_report(monomer: Any) -> str:
    """Use PyTICC's level formatters and explicit adapters for other monomer types."""
    from pyticc import report
    from pyticc.basis.monomer import AtomSpec, DiabaticDiatomBasis, DiatomBasis, DiatomElectricBasis
    from pyticc.constants import AU2CM
    from pyticc.fine_structure import FSAtomBasis, FSMonomerBasis
    from pyticc.hyperfine_structure import HFSMonomerBasis

    if isinstance(monomer, DiatomBasis | DiabaticDiatomBasis):
        return report.rovib_levels(monomer)
    if isinstance(monomer, FSMonomerBasis):
        return report.fine_structure_levels(monomer)
    if isinstance(monomer, AtomSpec):
        return format_table(["j", "E_int/cm-1"], [[0, "0.00000000"]])
    if isinstance(monomer, FSAtomBasis):
        return format_table(
            ["j", "E_int/cm-1"], [[j / 2, f"{energy * AU2CM:.8f}"] for j, energy in zip(monomer.two_j_levels, monomer.thresholds, strict=True)]
        )
    if isinstance(monomer, DiatomElectricBasis):
        return format_table(
            ["m", "alpha", "E_int/cm-1"],
            [
                [block.m, index, f"{energy * AU2CM:.8f}"]
                for block in monomer.blocks
                for index, energy in enumerate(monomer.relative_energies(block.m))
            ],
        )
    if isinstance(monomer, HFSMonomerBasis):
        return format_table(
            ["v", "f", "tau", "epsilon", "E_int/cm-1"],
            [
                [block.v, block.two_f / 2, index, block.parity, f"{energy * AU2CM:.8f}"]
                for block in monomer.blocks
                for index, energy in enumerate(relative_levels(monomer, block))
            ],
        )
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
            if data is None or isinstance(data, str | int | float | bool):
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
                        "v": block.v,
                        **angular,
                        "epsilon": block.parity,
                        "tau": getattr(channel, f"tau_{side}", getattr(channel, "tau", None)),
                    }
                elif level_index is not None and monomer is not None:
                    identity[side] = {"j": monomer.two_j_levels[level_index] / 2, "epsilon": monomer.atom_parity}
        records.append(
            {"index": index, "threshold": float(energy), "identity": identity, "key": json.dumps(identity, sort_keys=True, separators=(",", ":"))}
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
    from pyticc import report
    from pyticc.result import CoupledStatesResult

    arrays: dict[str, np.ndarray] = (
        {"Etot": np.asarray(result.Etot), "Y_propagated": np.asarray(result.Y_propagated)}
        if hasattr(result, "Y_propagated")
        else {"Etot": np.asarray(result.Etot)}
    )
    matrices = []
    blocks = []
    if isinstance(result, CoupledStatesResult):
        for block_index, block in enumerate(result.blocks):
            blocks.append(dataclasses.asdict(block.block))
            arrays[f"L_block_{block_index}"] = np.asarray(block.L)
            arrays[f"B_block_{block_index}"] = np.asarray(block.Bmat)
            arrays[f"Y_BF_block_{block_index}"] = np.asarray(block.Y_BF)
            arrays[f"channel_indices_block_{block_index}"] = np.asarray(block.block.channel_indices, dtype=np.int64)
            for energy_index, (matrix, indices) in enumerate(zip(block.Smat_asymptotic, block.open_channel_indices, strict=True)):
                key = f"S_block_{block_index}_energy_{energy_index}"
                arrays[key] = matrix
                arrays[f"open_{key}"] = indices
                matrices.append({"key": key, "block": block_index, "energy_index": energy_index, "shape": list(matrix.shape)})
            save_text_report(
                directory,
                f"S matrix / block {block_index}",
                f"smatrix_block_{block_index}.txt",
                scattering_report(result, block_index),
                reports,
            )
        save_text_report(directory, "K blocks", "k_blocks.txt", report.k_blocks(result.blocks), reports)
    else:
        for name in ("L", "asymptotic_transform", "radial_points"):
            if hasattr(result, name):
                arrays[name] = np.asarray(getattr(result, name))
        if hasattr(result, "rho_final"):
            arrays["Y_asymptotic"] = np.asarray(result.Y_asymptotic)
        for energy_index, (matrix, indices) in enumerate(zip(result.Smat, result.open_channel_indices, strict=True)):
            key = f"S_energy_{energy_index}"
            arrays[key] = matrix
            arrays[f"open_{key}"] = indices
            matrices.append({"key": key, "block": None, "energy_index": energy_index, "shape": list(matrix.shape)})
        save_text_report(directory, "S matrix", "smatrix.txt", scattering_report(result), reports)
    np.savez(directory / "smatrix.npz", **arrays)
    metadata = {
        "version": 1,
        "result_type": type(result).__name__,
        "energy_unit": "Hartree",
        "S_index_order": "outgoing,incoming",
        "matrices": matrices,
        "blocks": blocks,
        "channels": channel_records(result.basis),
        "reports": reports,
    }
    for name in ("rho_final", "surface_rho", "energy_zero"):
        if hasattr(result, name):
            metadata[name] = float(getattr(result, name))
    write_json(directory / "result.json", metadata)
    return metadata


def scattering_report(result: Any, block_index: int | None = None) -> str:
    """Reuse core S reports, with t/j columns for its unformatted triatomic case."""
    from pyticc import report
    from pyticc.constants import AU2CM
    from pyticc.result import CoupledStatesResult

    if result.basis.n_channel == 0:
        return "No allowed channels in this symmetry / exchange block. S matrices have shape (0, 0)."
    if hasattr(result.basis, "qns") or not any(getattr(getattr(channel, "mis_Y", None), "t", None) is not None for channel in result.basis):
        return report.smatrix(result, block_index=block_index)
    if isinstance(result, CoupledStatesResult):
        block = result.blocks[block_index or 0]
        matrices, indices = block.Smat_asymptotic, block.open_channel_indices
        positions = {int(global_index): local for local, global_index in enumerate(block.block.channel_indices)}
        momenta = tuple(np.asarray([block.L[positions[int(index)]] for index in opened]) for opened in indices)
    else:
        matrices, indices = result.Smat, result.open_channel_indices
        momenta = tuple(result.L[opened] for opened in indices)
    rows = []
    for energy_index, (matrix, opened, angular) in enumerate(zip(matrices, indices, momenta, strict=True)):
        for incoming, initial_index in enumerate(opened):
            initial = result.basis[int(initial_index)].mis_Y
            for outgoing, final_index in enumerate(opened):
                final = result.basis[int(final_index)].mis_Y
                value = matrix[outgoing, incoming]
                rows.append(
                    [
                        f"{result.Etot[energy_index] * AU2CM:.8f}",
                        initial.t,
                        initial.j,
                        f"{angular[incoming]:g}",
                        final.t,
                        final.j,
                        f"{angular[outgoing]:g}",
                        f"{value.real:.16E}",
                        f"{value.imag:.16E}",
                    ]
                )
    return format_table(["Etot/cm-1", "t", "j", "L", "t'", "j'", "L'", "Re(S)", "Im(S)"], rows)
