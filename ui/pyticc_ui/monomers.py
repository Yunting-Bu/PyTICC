"""Adapters to existing monomer preparation APIs; no scientific kernels."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import Project, literal
from .providers import PotentialBundle, monomer_potential


def atomic_masses(project: Project, side: str) -> np.ndarray:
    r"""Resolve positive atomic masses without changing the core element table.

    Formula:
        m_i(au) = m_i(u) AMU2AU, for i=0,...,n_atom-1. AMU2AU is the
        existing PyTICC conversion from atomic mass units to electron masses.

    Inputs:
        project: Project - ordered elements or explicit masses in u;
            blank or None uses the built-in atomic masses.
        side: str - X or Y monomer.
    Returns:
        masses: ndarray - ordered positive masses in electron masses,
            shape (n_atom,).
    """
    from pyticc.constants import AMU2AU
    from pyticc.system import element_masses_au

    values = project.sections[f"monomer_{side}"]
    override = literal(values["masses_amu"].strip() or "None")
    elements = literal(values["elements"])
    if not isinstance(elements, list | tuple) or not elements:
        raise ValueError(f"Monomer {side}: elements must be a nonempty ordered list")
    masses = np.asarray(element_masses_au(*elements) if override is None else np.asarray(override, dtype=float) * AMU2AU)
    if masses.shape != (len(elements),) or not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError(f"Monomer {side}: supply one finite, positive mass per atom")
    return masses


def species_name(project: Project, side: str) -> str:
    """Return an explicit name or a compact name from the ordered elements."""
    values = project.sections[f"monomer_{side}"]
    if values.get("label", "").strip():
        return values["label"].strip()
    elements = literal(values["elements"])
    if len(elements) == 2 and elements[0] == elements[1]:
        return f"{elements[0]}2"
    return "".join(elements)


def prepare_monomer(project: Project, bundle: PotentialBundle, side: str) -> tuple[Any, float]:
    """Prepare one typed monomer through PyTICC and return its total mass in au."""
    import pyticc as ticc

    values = project.sections[f"monomer_{side}"]
    kind = values["kind"]
    masses = atomic_masses(project, side)
    expected = 1 if kind in ("Atom", "FS atom") else 3 if kind in ("Triatom", "Delves") else 2
    if len(masses) != expected:
        raise ValueError(f"Monomer {side} ({kind}) requires {expected} ordered atomic masses")
    total_mass = float(masses.sum())
    supplied = bundle.values.get("monomers", {})
    if side in supplied:
        return supplied[side], total_mass
    if kind == "Atom":
        return ticc.AtomSpec(), total_mass

    def read(name: str) -> Any:
        text = values.get(name, "").strip()
        defaults = {"energy_zero": "None", "extra": "{}", "reflection_parity": "1"}
        if not text:
            text = defaults.get(name, "")
        if not text:
            raise ValueError(f"Monomer {side} ({species_name(project, side)}): {name} is required.")
        try:
            return literal(text)
        except ValueError as error:
            raise ValueError(f"Monomer {side} ({species_name(project, side)}), {name}: {error}") from error

    if kind == "FS atom":
        monomer = ticc.prepare_atom_monomer(
            read("two_L"),
            read("two_S"),
            read("atom_parity"),
            read("two_j_levels"),
            read("level_energies"),
            unit=values["level_unit"],
            energy_zero=read("energy_zero"),
        )
        return monomer, total_mass
    if kind == "Delves":
        monomer = ticc.prepare_Delves(
            bundle.potential,
            tuple(masses),
            energy_zero=values["energy_zero"].strip() or "native",
            scaled_r_step=read("scaled_r_step"),
            scaled_r_scan_max=read("scaled_r_scan_max"),
        )
        return monomer, total_mass
    potential = monomer_potential(project, bundle, side)
    kwargs = {key: read(key) for key in ("r", "n_dvr", "n_podvr", "energy_zero")}
    kwargs["vmax"] = read("vmax")
    if kind == "Triatom":
        kwargs.update(
            {key: read(key) for key in ("equilibrium", "n_theta", "j1max", "j2max", "tmax", "exchange_parity", "matching_tolerance", "Kmax")}
        )
        kwargs.update(potential=potential, masses=tuple(masses), embedding=values.get("embedding") or "bisector_z")
        function = ticc.prepare_Triatom
    else:
        kwargs.update(potential=potential, mass=ticc.reduced_mass(*masses))
        if kind in ("FS diatom", "HFS diatom", "Electric diatom"):
            selection = "two_j_values" if values.get("two_j_values", "").strip() and not values.get("two_jmax", "").strip() else "two_jmax"
            kwargs.update({key: read(key) for key in (selection, "two_lambda_abs", "two_S", "reflection_parity")})
            if kwargs["two_lambda_abs"] == 0 and kwargs["reflection_parity"] not in (-1, 1):
                raise ValueError(f"Monomer {side}: reflection_parity must be +1 for Sigma+ or -1 for Sigma-.")
            if not values["constants"].strip():
                raise ValueError(f"Monomer {side}: specify FS constants or a constants CSV.")
            if values["constants"].lstrip().startswith("{"):
                constants = dict(read("constants"))
                unit = constants.pop("unit", "cm-1")
                kwargs["constants"] = ticc.FSConstants(**{key: ticc.energy_to_au(float(value), unit) for key, value in constants.items()})
            else:
                kwargs["constants"] = project.path(values["constants"])
            function = ticc.prepare_diatom_fs
        elif kind == "Diabatic diatom":
            kwargs.update(jmax=read("jmax"), n_state=read("n_state"))
            function = ticc.prepare_DiabaticDiatom
        else:
            kwargs["jmax"] = read("jmax")
            function = ticc.prepare_Diatom
    extra = read("extra")
    if not isinstance(extra, dict):
        raise ValueError(f"Monomer {side}: additional API arguments must be a dictionary")
    overlap = kwargs.keys() & extra.keys()
    if overlap:
        raise ValueError(f"Monomer {side}: configure {sorted(overlap)} in their dedicated fields")
    if kind == "Electric diatom":
        zero = kwargs.pop("energy_zero")
        free = ticc.build_spin_monomer(function(**kwargs, **extra))
        return ticc.build_DiatomFSElectricBasis(
            free, project.path(values["response"]), electric_strength=read("electric_strength"), energy_zero=zero
        ), total_mass
    monomer = function(**kwargs, **extra)
    if kind == "FS diatom":
        monomer = ticc.build_spin_monomer(monomer)
    elif kind == "HFS diatom":
        exchange = read("nuclear_exchange")
        monomer = ticc.build_spin_monomer(
            monomer,
            nuclear=ticc.NuclearSpinSpec(tuple(read("nuclear_spins")), exchange_parity=exchange or None),
            hfs_constants=project.path(values["hfs_constants"]),
            two_f_values=read("two_f_values"),
            energy_zero=read("energy_zero"),
        )
    return monomer, total_mass
