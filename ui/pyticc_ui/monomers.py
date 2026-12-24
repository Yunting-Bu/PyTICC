"""Adapters to existing monomer preparation APIs; no scientific kernels."""

from __future__ import annotations

import tomllib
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


def plugin_entries(text: str) -> list[dict[str, Any]]:
    """Parse plugin settings without importing any user code."""
    if not text.strip():
        return []
    table = tomllib.loads("plugins = " + text)
    entries = table["plugins"]
    if len(table) != 1 or not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError('Use a TOML array of plugin tables, e.g. [{path="stark"}]')
    return entries


def _dress(project: Project, side: str, free: Any, zero: float | None = None) -> Any:
    import pyticc as ticc
    from pyticc.plugins.loader import configured_terms

    if not project.system.endswith(("_electric", "_magnetic")):
        return free
    electric = project.system.endswith("_electric")
    values = project.sections[f"monomer_{side}"]
    entries = plugin_entries(values.get("field_plugins", ""))
    terms = configured_terms({"plugins": entries}, project.base_dir, ("Electric" if electric else "Magnetic",))
    strength = project.get("channels", "strength").strip()
    unit = project.get("channels", "field_unit").strip()
    if not strength or not unit:
        raise ValueError("Select the field strength and unit on Channels before preparing monomers.")
    options = dict(
        strength=float(strength), unit=unit, energy_zero=zero, field_terms=terms, m_values=literal(values.get("m_values", "").strip() or "None")
    )
    if electric:
        response = "" if free.is_atom else values["response"].strip()
        return ticc.prepare_electric(free, response=project.path(response) if response else None, **options)
    raw = values.get("zeeman", "").strip()
    constants = None
    if raw or not terms:
        if not free.is_atom and raw and not raw.startswith("{"):
            constants = project.path(raw)
        else:
            factory = ticc.AtomZeemanConstants if free.is_atom else ticc.DiatomZeemanConstants
            constants = factory(**literal(raw or "{}"))
    return ticc.prepare_magnetic(free, constants=constants, **options)


def prepare_monomer(project: Project, bundle: PotentialBundle, side: str) -> tuple[Any, float]:
    """Prepare one typed monomer through PyTICC and return its total mass in au."""
    import pyticc as ticc

    values = project.sections[f"monomer_{side}"]
    kind = values["kind"]
    masses = atomic_masses(project, side)
    expected = 1 if kind in ("Atom", "FS atom", "HFS atom") else 3 if kind in ("Triatom", "Delves") else 2
    if len(masses) != expected:
        raise ValueError(f"Monomer {side} ({kind}) requires {expected} ordered atomic masses")
    total_mass = float(masses.sum())
    supplied = bundle.values.get("monomers", {})
    spin_args = {}
    if values.get("spin_plugins", "").strip() and values.get("structureless") != "True":
        from pyticc.plugins.loader import configured_terms

        if side in supplied:
            raise ValueError("Monomer plugins require preparing the monomer in the form, without a prebuilt factory basis.")
        fs, hfs = ("atom_fs", "atom_hfs") if kind.endswith("atom") and not kind.endswith("diatom") else ("hund_a", "diatom_hfs")
        terms = configured_terms({"plugins": plugin_entries(values["spin_plugins"])}, project.base_dir, (fs, hfs))
        spin_args = dict(fs_terms=tuple(t for t in terms if t.operator.basis == fs), hfs_terms=tuple(t for t in terms if t.operator.basis == hfs))
    if side in supplied:
        supplied_basis = supplied[side]
        if project.system.endswith(("_electric", "_magnetic")):
            if isinstance(supplied_basis, ticc.Electric | ticc.Magnetic):
                raise ValueError("Supply field-free monomers from the PES factory. Set the field on Channels.")
            supplied_basis = _dress(project, side, supplied_basis)
        return supplied_basis, total_mass
    if kind == "Atom":
        options = {}
        if project.system.endswith(("_electric", "_magnetic")):
            options = literal(values.get("atom_structure", "").strip() or "{}")
            if not isinstance(options, dict):
                raise ValueError("Atomic structure requires a dictionary of prepare_atom arguments.")
            if isinstance(options.get("hfs_constants"), dict):
                options["hfs_constants"] = ticc.AtomHFSConstants(**options["hfs_constants"])
        return _dress(project, side, ticc.prepare_atom(**options)), total_mass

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

    if kind in ("FS atom", "HFS atom"):
        options = spin_args
        if values.get("structureless") == "True":
            return ticc.prepare_atom(), total_mass
        if kind == "HFS atom":
            constants = dict(literal(values.get("hfs_constants", "").strip() or "{}"))
            unit = constants.pop("unit", "MHz")
            options.update(
                I=literal(values.get("nuclear_spin", "").strip() or "None"),
                hfs_constants=ticc.AtomHFSConstants.from_unit(unit, **constants) if constants else None,
                f_values=literal(values.get("f_values", "").strip() or "None"),
            )
        monomer = ticc.prepare_atom(
            read("L"),
            read("S"),
            read("atom_parity"),
            read("j_levels"),
            read("level_energies"),
            unit=values["level_unit"] or "cm-1",
            energy_zero=read("energy_zero"),
            **options,
        )
        return monomer, total_mass
    if kind == "Delves":
        monomer = ticc.prepare_delves(
            bundle.potential,
            tuple(masses),
            energy_zero=values["energy_zero"].strip() or "native",
            scaled_r_step=read("scaled_r_step"),
            scaled_r_scan_max=read("scaled_r_scan_max"),
        )
        return monomer, total_mass
    potential = monomer_potential(project, bundle, side)
    kwargs = {key: read(key) for key in ("r", "n_dvr", "n_podvr", "energy_zero")}
    kwargs.update(spin_args)
    kwargs["vmax"] = read("vmax")
    if kind == "Triatom":
        kwargs.update(
            {key: read(key) for key in ("equilibrium", "n_theta", "j1max", "j2max", "tmax", "exchange_parity", "matching_tolerance", "Kmax")}
        )
        kwargs.update(potential=potential, masses=tuple(masses), embedding=values.get("embedding") or "bisector_z")
        function = ticc.prepare_triatom
    else:
        kwargs.update(potential=potential, mass=ticc.reduced_mass(*masses))
        if kind in ("FS diatom", "HFS diatom", "Electric diatom", "Magnetic diatom"):
            selection = "j_values" if values.get("j_values", "").strip() and not values.get("jmax", "").strip() else "jmax"
            kwargs.update({key: read(key) for key in (selection, "Lambda", "S", "reflection_parity")})
            if kwargs["Lambda"] == 0 and kwargs["reflection_parity"] not in (-1, 1):
                raise ValueError(f"Monomer {side}: reflection_parity must be +1 for Sigma+ or -1 for Sigma-.")
            if selection == "jmax" and values.get("j_values", "").strip():
                raise ValueError(f"Monomer {side}: fill only one of jmax and j_values.")
            if not values["constants"].strip():
                kwargs["constants"] = None
            elif values["constants"].lstrip().startswith("{"):
                constants = dict(read("constants"))
                unit = constants.pop("unit", "cm-1")
                kwargs["constants"] = ticc.FSConstants(**{key: ticc.energy_to_au(float(value), unit) for key, value in constants.items()})
            else:
                kwargs["constants"] = project.path(values["constants"])
            function = ticc.prepare_diatom
        elif kind == "Diabatic diatom":
            kwargs.update(jmax=read("jmax"), n_state=read("n_state"))
            function = ticc.prepare_diabatic_diatom
        else:
            kwargs["jmax"] = read("jmax")
            function = ticc.prepare_diatom
    extra = read("extra")
    if not isinstance(extra, dict):
        raise ValueError(f"Monomer {side}: additional API arguments must be a dictionary")
    overlap = kwargs.keys() & extra.keys()
    if overlap:
        raise ValueError(f"Monomer {side}: configure {sorted(overlap)} in their dedicated fields")
    if kind in ("Electric diatom", "Magnetic diatom"):
        zero = kwargs.pop("energy_zero")
        return _dress(project, side, function(**kwargs, **extra), zero), total_mass
    if kind == "HFS diatom":
        spins = literal(values["nuclear_spins"].strip() or "None")
        exchange = literal(values["nuclear_exchange"].strip() or "0")
        if not spins and exchange:
            raise ValueError("Nuclear exchange requires nuclear spins")
        kwargs.update(
            nuclear=ticc.NuclearSpinSpec(tuple(spins), exchange_parity=exchange or None) if spins else None,
            hfs_constants=project.path(values["hfs_constants"]) if values["hfs_constants"].strip() else None,
            f_values=literal(values["f_values"].strip() or "None"),
        )
    return function(**kwargs, **extra), total_mass
