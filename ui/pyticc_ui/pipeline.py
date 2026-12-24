"""The same prepare/build/grid/solve sequence used by Python examples."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .cache import basis_key, fingerprint
from .config import Project, literal, write_toml
from .energy import summary, total_energies
from .monomers import atomic_masses, plugin_entries, prepare_monomer, species_name
from .providers import load_potential
from .reports import channel_records, lowest_level, save_monomer_reports, save_result, save_text_report
from .schema import SYSTEMS, selection_keys, uses_exchange


def twice_angular_momentum(text: str) -> int:
    r"""Convert a physical angular momentum to its exact doubled integer.

    Formula:
        two_J = 2 J, where J is a nonnegative integer or half integer in
        units of hbar. Nonintegral values of 2 J are rejected.
    """
    value = float(literal(text))
    doubled = 2 * value
    if not np.isfinite(value) or value < 0 or not doubled.is_integer():
        raise ValueError("Total J must be a nonnegative integer or half integer")
    return int(doubled)


def build_system(project: Project, monomers: dict[str, Any], masses: dict[str, float], potential: Any) -> Any:
    """Dispatch the configured channel construction to existing public APIs."""
    import pyticc as ticc

    values = project.sections["channels"]

    def read(key: str) -> Any:
        text = values.get(key, "").strip()
        defaults = {
            "magnetic_dipole_coefficient": "0.0",
            "E_X_cut": "inf",
            "E_Y_cut": "inf",
            "K_cut": "None",
            "reduced_mass_amu": "None",
            "extra": "{}",
        }
        if not text or key in ("E_X_cut", "E_Y_cut", "K_cut") and text.lower() == "unlimited":
            text = defaults.get(key, "")
        if not text:
            raise ValueError(f"Channels: {key} is required.")
        try:
            return literal(text)
        except ValueError as error:
            raise ValueError(f"Channels, {key}: {error}") from error

    if project.system == "A+BC_Delves" and not np.isfinite(read("E_Y_cut")):
        raise ValueError("Delves requires a finite channel maximum energy in cm-1 to construct its asymptotic basis.")

    spin = "fine_structure" in project.system or project.system == "A+BC_both_fs" or project.system.endswith("_hyperfine")
    electric = project.system.endswith("_electric")
    field = electric or project.system.endswith("_magnetic")
    channel_keys = selection_keys(project.system)
    channel_kwargs = {key: read(key) for key in channel_keys}
    channel_kwargs.update(E_X_cut=read("E_X_cut") * ticc.CM2AU, E_Y_cut=read("E_Y_cut") * ticc.CM2AU)
    approximation = (
        "exact" if field or project.system.endswith("_hyperfine") or project.system in ("A+BC_Delves", "A+BC_diabatic") else values["approx"].strip()
    )
    if not approximation:
        raise ValueError("Channels: Approximation is required. Select exact, cs or nncc.")
    kwargs = {
        "channel": ticc.ChannelSpec(**channel_kwargs),
        "system_parity": None if electric else read("system_parity"),
        "approx": ticc.Approx(approximation),
        "K_delta": read("K_delta") if approximation == "nncc" else 1,
    }
    if spin:
        kwargs.update(Jtot=twice_angular_momentum(values["J"]) / 2)
        if not project.system.endswith("_hyperfine"):
            kwargs.update(dd_ele_ele_coeff=read("magnetic_dipole_coefficient"))
        if project.system == "A+BC_fine_structure" and isinstance(monomers["X"], ticc.AtomSpec):
            monomers = {**monomers, "X": ticc.prepare_atom()}
    elif field:
        kwargs.update(M=read("M"), lmax=read("lmax"))
        if electric:
            kwargs["reflection_symmetry"] = literal(values.get("reflection_symmetry", "").strip() or "0")
    else:
        doubled = twice_angular_momentum(values["J"])
        if doubled % 2:
            raise ValueError("This system requires integer total J")
        kwargs["Jtot"] = doubled // 2
    if spin or field:
        from pyticc.plugins.loader import configured_terms
        from pyticc.tensor.registry import channel_id

        entries = plugin_entries(values.get("interaction_plugins", ""))
        if entries:
            left, right = (getattr(monomers[side], "monomer", monomers[side]) for side in ("X", "Y"))
            kwargs["interaction_terms"] = configured_terms({"plugins": entries}, project.base_dir, (channel_id(left, right),))
    if uses_exchange(project):
        kwargs["molecule_exchange"] = literal(values.get("molecule_exchange", "").strip() or "0")
    if project.system == "A+BC_Delves":
        kwargs.update(jmax=read("jmax"), potential=potential)
    else:
        from pyticc.constants import AMU2AU

        override = read("reduced_mass_amu")
        mass = ticc.reduced_mass(masses["X"], masses["Y"]) if override is None else float(override) * AMU2AU
        kwargs.update(potential=potential, reduced_mass=mass)
    extra = read("extra")
    if not isinstance(extra, dict) or extra.keys() & kwargs.keys():
        raise ValueError("Additional system arguments must be a dictionary without duplicate dedicated fields")
    system = ticc.build_system(monomers["X"], monomers.get("Y"), **kwargs, **extra)
    expected_type = "spin_resolved" if spin else project.system
    if system.scattering_type.value != expected_type and not (spin and system.scattering_type.value == project.system.partition("_")[0]):
        raise ValueError(f"Prepared monomers imply {system.scattering_type.value}, but the selected system is {project.system}")
    return system


def entrance_reference(project: Project, monomers: dict[str, Any], basis: Any) -> float:
    """Resolve a physical entrance threshold without resetting it per J/P block."""
    if project.get("energy", "kind") == "total":
        return 0.0
    if project.get("energy", "reference") == "lowest":
        if project.system == "A+BC_Delves":
            raise ValueError(
                "For Delves collision energies, build channels and select an arrangement entrance state; total-energy input is also available"
            )
        return sum(lowest_level(monomer) for monomer in monomers.values())
    selected, _, identity = project.get("energy", "entrance_key").partition(":")
    if selected != basis_key(project):
        raise ValueError("The entrance selection belongs to another basis. Build channels and select the entrance again.")
    for record in channel_records(basis):
        if record["key"] == identity:
            return record["threshold"]
    raise ValueError("The selected entrance state is absent from the current basis")


def run_project(project: Project, target: str, directory: Path, stage: Callable[[str, str], None]) -> dict[str, Any]:
    """Execute explicit stages in a worker and save reviewable artifacts throughout."""
    import pyticc as ticc

    if project.native is not None:
        from .native import edited_input

        stage("input", "Running PyTICC input")
        snapshot = directory / "input.toml"
        write_toml(snapshot, edited_input(project))
        result = ticc.run(snapshot, base_dir=project.base_dir)
        stage("results", "Saving core reports")
        reports = {}
        metadata = save_result(result, directory, reports)
        artifacts = {"system": project.system, "reports": reports, "result": metadata}
        write_toml(directory / "artifacts.toml", artifacts)
        return artifacts

    if project.system not in SYSTEMS:
        raise ValueError(f"Unsupported system: {project.system}")
    reports: dict[str, str] = {}
    artifacts: dict[str, Any] = {"reports": reports, "system": project.system, "monomers": {}, "basis_key": basis_key(project)}

    def checkpoint() -> None:
        write_toml(directory / "artifacts.toml", artifacts)

    stage("pes", "Loading / compiling potential")
    bundle = load_potential(project)
    try:
        monomers, masses = {}, {}
        for side, kind in zip(("X", "Y"), SYSTEMS[project.system].kinds, strict=True):
            if not kind:
                continue
            label = f"{side}: {species_name(project, side)} ({SYSTEMS[project.system].labels[0 if side == 'X' else 1]})"
            stage("monomers", f"Preparing monomer {label}")
            if side == "Y" and literal(project.get("monomer_Y", "reuse_X").strip() or "False"):
                if SYSTEMS[project.system].kinds[0] != kind or not np.array_equal(atomic_masses(project, "X"), atomic_masses(project, "Y")):
                    raise ValueError("Sharing X's basis requires the same monomer type and ordered atomic masses for Y")
                monomers[side], masses[side] = monomers["X"], masses["X"]
            else:
                monomers[side], masses[side] = prepare_monomer(project, bundle, side)
            artifacts["monomers"][side] = {"label": label, "type": type(monomers[side]).__name__}
        reports.update(save_monomer_reports(project, monomers, directory))
        checkpoint()
        if target == "monomers":
            return artifacts
        stage("channels", "Constructing scattering channels")
        system = build_system(project, monomers, masses, bundle.potential)
        basis = system.basis
        report_basis = basis
        if project.system == "A+BC_Delves":
            from pyticc.match.delves import DelvesAsymptoticBasis

            report_basis = DelvesAsymptoticBasis(basis.qns, basis.energies, basis.s_coefficients, 0.0, np.empty((0, basis.n_channel)), np.empty(0))
        save_text_report(directory, "Channels", "channels.txt", ticc.report.channels(report_basis), reports)
        records = channel_records(basis)
        artifacts["channels"] = records
        artifacts["channel_count"] = len(records)
        if project.system == "A+BC_Delves":
            save_text_report(directory, "Arrangement levels", "arrangements.txt", ticc.report.channels(report_basis), reports)
        checkpoint()
        if target == "channels":
            return artifacts
        stage("grid", "Preparing radial and potential grids")
        boundaries = literal(project.get("grid", "boundaries"))
        half_steps = literal(project.get("grid", "half_steps"))
        problem = system
        if project.system == "A+BC_Delves":
            from pyticc.propagation.grid import build_radial_sectors
            from pyticc.scattering import delves

            boundaries = tuple(basis.rho_min if value == "rho_min" else value for value in boundaries)
            grid = build_radial_sectors(boundaries, half_steps)
            problem = delves.build_hamiltonian(system)
            artifacts["grid"] = {"kind": "Delves radial sectors", "sectors": len(grid), "potential_cache": False}
        else:
            stage("grid", "Checking PES and grid compatibility")
            key = fingerprint(project, monomers)
            cache_directory = project.path(project.get("grid", "directory"))
            archive = cache_directory / f"{key}.ptg"
            if project.get("grid", "source") == "read":
                stage("grid", "Reading compatible potential grid")
                if not archive.is_file():
                    raise ValueError("No compatible .ptg archive found. Generate and save this grid first.")
                grid = ticc.load_potential_grid(archive)
            else:
                stage("grid", "Evaluating potential at radial points")
                kwargs = {name: literal(project.get("quadrature", name)) for name in SYSTEMS[project.system].quadrature}
                grid = ticc.prepare_potential(
                    system,
                    boundaries,
                    half_steps,
                    processes=literal(project.get("grid", "processes")),
                    storage=archive if literal(project.get("grid", "save")) else None,
                    **kwargs,
                )
            artifacts["grid"] = {
                "kind": "PotentialGrid",
                "sectors": len(grid.sectors),
                "points": len(grid.radial_points),
                "fingerprint": key,
                "directory": str(cache_directory),
            }
        checkpoint()
        if target == "grid":
            return artifacts
        stage("energy", "Preparing energies and entrance thresholds")
        reference = entrance_reference(project, monomers, basis)
        input_values, energies = total_energies(project, reference)
        artifacts["energy"] = {
            **summary(input_values, project.get("energy", "unit")),
            "reference_hartree": reference,
            "kind": project.get("energy", "kind"),
        }
        np.save(directory / "input_energies.npy", input_values, allow_pickle=False)
        np.save(directory / "total_energies.npy", energies, allow_pickle=False)
        save_text_report(directory, "Open / closed channels", "open_closed.txt", ticc.report.open_closed(report_basis, energies), reports)
        checkpoint()
        stage("propagation", "Propagating and matching")
        result = ticc.solve(
            problem,
            energies,
            grid,
            ticc.Propagation(
                boundary=project.get("propagation", "boundary"),
                device=project.get("propagation", "device"),
                memory_mb=literal(project.get("propagation", "memory_mb")),
                print_verbose=True,
            ),
        )
        stage("results", "Saving S matrices and core reports")
        result_metadata = save_result(result, directory, reports)
        artifacts["result"] = result_metadata
        checkpoint()
        return artifacts
    finally:
        bundle.close()
