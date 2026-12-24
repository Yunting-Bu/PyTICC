"""TOML input runner for static magnetic-field atom-diatom and diatom-diatom scattering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from pyticc.constants import CM2AU, MagneticFieldUnit, magnetic_field_to_au
from pyticc.fields import prepare_magnetic
from pyticc.input.common import (
    TomlTable,
    approximation,
    diatom_symbols,
    energies,
    potential_grid_settings,
    potential_storage_settings,
    propagation,
    required,
    resolve_path,
    section,
)
from pyticc.input.spin_resolved import _bind_pes_order, _build_atom, _build_diatom
from pyticc.magnetic.constants import (
    AtomZeemanConstants,
    DiatomZeemanConstants,
    DiatomZeemanConstantsTable,
    load_zeeman_constants_csv,
)
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import SpinResolvedPES
from pyticc.result import ScatteringResult
from pyticc.scattering.potential import CompressionMode, StoragePath, prepare_potential
from pyticc.scattering.scan import FieldScanResult, ScanEnergyMode, _resolve_magnetic_incident_channel, scan_magnetic
from pyticc.scattering.solver import solve
from pyticc.spin.magnetic_channel import MagneticChannelBasis
from pyticc.spin.monomer import prepare_atom
from pyticc.system import Approx, ChannelSpec, build_system, element_masses_au, reduced_mass

_MAGNETIC_UNITS = frozenset(("au", "T", "G", "mT", "kG"))


def _integer(value: object, key: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    return value


def _optional_table(parent: TomlTable, key: str) -> TomlTable:
    value = parent.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a TOML table")
    return value


def _field_strengths(magnetic: TomlTable) -> tuple[tuple[float, ...], MagneticFieldUnit, bool]:
    has_single = "strength" in magnetic
    has_scan = "strengths" in magnetic
    if has_single == has_scan:
        raise ValueError("Specify exactly one of [magnetic].strength or [magnetic].strengths")
    unit = str(magnetic.get("unit", "au"))
    if unit not in _MAGNETIC_UNITS:
        raise ValueError(f"Unsupported magnetic field unit {unit!r}; expected one of {tuple(sorted(_MAGNETIC_UNITS))}")
    typed_unit = cast(MagneticFieldUnit, unit)
    if has_scan:
        raw = magnetic["strengths"]
        if not isinstance(raw, list) or not raw or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in raw):
            raise ValueError("[magnetic].strengths must be a nonempty list of finite numbers")
        # Validate convertibility while keeping values in the declared unit so downstream
        # prepare_magnetic / scan_magnetic converts exactly once.
        values = tuple(float(v) for v in raw)
        for v in values:
            magnetic_field_to_au(v, typed_unit)
        return values, typed_unit, True
    raw_single = magnetic["strength"]
    if not isinstance(raw_single, (int, float)) or isinstance(raw_single, bool):
        raise ValueError("[magnetic].strength must be a finite number")
    value = float(raw_single)
    magnetic_field_to_au(value, typed_unit)
    return (value,), typed_unit, False


def _atom_zeeman(table: TomlTable | str | Path | None, base: Path) -> AtomZeemanConstants:
    if table is None:
        return AtomZeemanConstants()
    if isinstance(table, str | Path):
        raise ValueError("Atomic Zeeman parameters must be given inline (g_L, g_S, g_I)")
    if "csv" in table or "file" in table:
        raise ValueError("Atomic Zeeman parameters do not support CSV files")
    allowed = {"g_L", "g_S", "g_I"}
    unknown = set(table) - allowed
    if unknown:
        raise ValueError(f"Unknown atomic Zeeman parameters: {', '.join(sorted(unknown))}")
    values = {}
    for key in allowed & set(table):
        raw = table[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Atomic Zeeman parameter {key} must be a finite number")
        values[key] = float(raw)
    return AtomZeemanConstants(**values)


def _diatom_zeeman(table: TomlTable | str | Path | None, base: Path) -> DiatomZeemanConstants | DiatomZeemanConstantsTable:
    if table is None:
        return DiatomZeemanConstants()
    if isinstance(table, str | Path):
        return load_zeeman_constants_csv(resolve_path(base, table))
    csv_keys = [key for key in ("csv", "file") if key in table]
    if csv_keys:
        if len(csv_keys) > 1 or len(table) != 1:
            raise ValueError("Zeeman CSV table must contain only csv/file")
        return load_zeeman_constants_csv(resolve_path(base, str(table[csv_keys[0]])))
    allowed = {"g_L", "g_S", "g_r", "g_l", "g_l_prime", "g_r_e_prime", "g_I"}
    unknown = set(table) - allowed
    if unknown:
        raise ValueError(f"Unknown diatomic Zeeman parameters: {', '.join(sorted(unknown))}")
    values: dict[str, Any] = {}
    for key in allowed & set(table):
        raw = table[key]
        if key == "g_I":
            if not isinstance(raw, list) or len(raw) != 2 or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in raw):
                raise ValueError("Diatomic Zeeman g_I must be a two-element number list")
            values[key] = tuple(float(v) for v in raw)
        else:
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Diatomic Zeeman parameter {key} must be a finite number")
            values[key] = float(raw)
    return DiatomZeemanConstants(**values)


def _monomer_zeeman(
    config: TomlTable,
    spin_values: TomlTable,
    monomer_name: str,
    *,
    base: Path,
    atomic: bool,
) -> AtomZeemanConstants | DiatomZeemanConstants | DiatomZeemanConstantsTable:
    fallback = _optional_table(_optional_table(config, monomer_name), "zeeman")
    table = spin_values.get("zeeman", fallback)
    if atomic:
        return _atom_zeeman(table, base)
    return _diatom_zeeman(table, base)


def run(
    config: TomlTable,
    base: Path,
    pes: PESWrapper | LambdaPES | SpinResolvedPES,
) -> ScatteringResult | FieldScanResult:
    """Run a magnetic-field calculation from parsed TOML input."""
    if not isinstance(pes, PESWrapper | LambdaPES | SpinResolvedPES):
        raise TypeError("Magnetic TOML input requires a PESWrapper, LambdaPES, or SpinResolvedPES")
    if approximation(config)[0] is not Approx.EXACT:
        raise ValueError("Magnetic scattering requires exact CC")
    spin_table = config.get("spin", config.get("fine_structure", {}))
    for key in ("reflection_symmetry", "dd_ele_ele_coeff", "dd_ele_nuc", "two_M", "two_J", "Jtot"):
        if key in config:
            raise ValueError(f"Magnetic scattering does not support {key}")
    if "dd_ele_ele_coeff_au_bohr3" in spin_table:
        raise ValueError("Magnetic scattering does not support spin.dd_ele_ele_coeff_au_bohr3")
    magnetic = section(config, "magnetic")
    strengths, unit, scan = _field_strengths(magnetic)

    atomic = ("atom" in spin_table and "diatom" in spin_table) or ("atom" in config and "diatom" in config)
    diatomic = ("diatom_X" in spin_table and "diatom_Y" in spin_table) or ("diatom_X" in config and "diatom_Y" in config)
    if atomic == diatomic:
        raise ValueError("Magnetic input must specify exactly one of atom+diatom or diatom_X+diatom_Y")
    molecule_exchange = _integer(config.get("molecule_exchange", 0), "molecule_exchange")
    M = required(config, "M")
    system_parity = _integer(required(config, "system_parity"), "system_parity")
    lmax = _integer(required(config, "lmax"), "lmax")
    if molecule_exchange and atomic:
        raise ValueError("A+BC_magnetic does not support molecule_exchange")

    quadrature = section(config, "quadrature")
    if atomic:
        mon_pot_Y = getattr(pes, "monomer_Y", None)
        if mon_pot_Y is None:
            raise ValueError("Atom+diatom magnetic input requires pes.monomer_Y")
        if "atom" in spin_table:
            free_X = _build_atom(section(spin_table, "atom"), base)
        else:
            free_X = prepare_atom()
        zeeman_X = _monomer_zeeman(config, _optional_table(spin_table, "atom"), "monomer_X", base=base, atomic=True)
        mass_X = element_masses_au(str(required(config, "atom")))[0]
        diatom_spin = spin_table.get("diatom", {})
        free_Y, mass_Y = _build_diatom(diatom_symbols(config, "diatom"), section(config, "basis"), diatom_spin, mon_pot_Y, base)
        zeeman_Y = _monomer_zeeman(config, diatom_spin, "monomer_Y", base=base, atomic=False)
        if set(quadrature) - {"n_theta"}:
            raise ValueError("A+BC_magnetic requires only n_theta quadrature")
        orders = {"n_theta": _integer(required(quadrature, "n_theta"), "n_theta")}
    else:
        mon_pot_X = getattr(pes, "monomer_X", None)
        mon_pot_Y = getattr(pes, "monomer_Y", None)
        if mon_pot_X is None or mon_pot_Y is None:
            raise ValueError("AB+CD_magnetic input requires pes.monomer_X and pes.monomer_Y")
        symbols_X = diatom_symbols(config, "diatom_X")
        symbols_Y = diatom_symbols(config, "diatom_Y")
        basis_X_table = section(config, "basis_X")
        basis_Y_table = section(config, "basis_Y")
        spin_X_table = spin_table.get("diatom_X", {})
        spin_Y_table = spin_table.get("diatom_Y", {})
        zeeman_X = _monomer_zeeman(config, spin_X_table, "monomer_X", base=base, atomic=False)
        zeeman_Y = _monomer_zeeman(config, spin_Y_table, "monomer_Y", base=base, atomic=False)
        free_X, mass_X = _build_diatom(symbols_X, basis_X_table, spin_X_table, mon_pot_X, base)
        if molecule_exchange:
            if symbols_X != symbols_Y or basis_X_table != basis_Y_table or spin_X_table != spin_Y_table or zeeman_X != zeeman_Y:
                raise ValueError("AB+CD_magnetic molecule_exchange requires identical diatom_X and diatom_Y configurations and Zeeman parameters")
            free_Y = free_X
            mass_Y = mass_X
            zeeman_Y = zeeman_X
        else:
            free_Y, mass_Y = _build_diatom(symbols_Y, basis_Y_table, spin_Y_table, mon_pot_Y, base)
        orders = {
            "n_theta_X": _integer(required(quadrature, "n_theta_X"), "n_theta_X"),
            "n_theta_Y": _integer(required(quadrature, "n_theta_Y"), "n_theta_Y"),
            "n_phi": _integer(required(quadrature, "n_phi"), "n_phi"),
        }

    from pyticc.input.spin_resolved import _terms
    from pyticc.tensor.registry import channel_id

    interactions = _terms(spin_table.get("interaction", {}), base, channel_id(free_X, free_Y))
    plugins_X = magnetic.get("plugins_X", [])
    plugins_Y = magnetic.get("plugins_Y", [])
    if molecule_exchange and plugins_X != plugins_Y:
        raise ValueError("Exchange symmetry requires identical field plugins")
    terms_X = _terms({"plugins": plugins_X}, base, "Magnetic")
    terms_Y = terms_X if molecule_exchange else _terms({"plugins": plugins_Y}, base, "Magnetic")
    if terms_X and "zeeman" not in spin_table.get("atom" if atomic else "diatom_X", {}) and "zeeman" not in config.get("monomer_X", {}):
        zeeman_X = None
    if terms_Y and "zeeman" not in spin_table.get("diatom" if atomic else "diatom_Y", {}) and "zeeman" not in config.get("monomer_Y", {}):
        zeeman_Y = None
    potential = _bind_pes_order(spin_table, pes) if isinstance(pes, SpinResolvedPES) else pes
    channels = section(config, "channels") if "channels" in config else {}
    if channels.get("K_cut", "none") != "none":
        raise ValueError("Magnetic scattering does not support K_cut")
    channel_spec = ChannelSpec(
        E_X_cut=float(channels.get("E_X_cut_cm", float("inf"))) * CM2AU,
        E_Y_cut=float(channels.get("E_Y_cut_cm", float("inf"))) * CM2AU,
    )
    boundaries, half_steps, processes = potential_grid_settings(config)
    storage_settings = potential_storage_settings(config, base)

    has_total = "energies_cm" in config
    has_collision = "collision_energies_cm" in config
    if has_total == has_collision:
        raise ValueError("Specify exactly one of energies_cm and collision_energies_cm")
    if has_collision:
        if "incident_channel" not in config:
            raise ValueError("collision_energies_cm requires incident_channel to be specified")
        raw_incident = config["incident_channel"]
        incident_channel: int | dict[str, int] | None = raw_incident if isinstance(raw_incident, dict) else _integer(raw_incident, "incident_channel")
        energy_values = energies(config["collision_energies_cm"], base)
        energy_mode: ScanEnergyMode = "collision"
    else:
        if "incident_channel" in config:
            raise ValueError("incident_channel requires collision_energies_cm instead of energies_cm")
        incident_channel = None
        energy_values = energies(config["energies_cm"], base)
        energy_mode = "total"

    if scan:
        return scan_magnetic(
            free_X,
            free_Y,
            zeeman_X,
            zeeman_Y,
            strengths,
            energy_values,
            field_terms_X=terms_X,
            field_terms_Y=terms_Y,
            interaction_terms=interactions,
            M=M,
            system_parity=system_parity,
            lmax=lmax,
            potential=potential,
            reduced_mass=reduced_mass(mass_X, mass_Y),
            channel=channel_spec,
            boundaries=boundaries,
            half_steps=half_steps,
            **orders,
            processes=processes,
            propagation=propagation(config),
            molecule_exchange=molecule_exchange,
            unit=unit,
            energy_mode=energy_mode,
            incident_channel=incident_channel,
            storage=cast(StoragePath, storage_settings.get("storage")),
            memory_mb=float(storage_settings.get("memory_mb", 512.0)),
            compression=cast(CompressionMode, storage_settings.get("compression", "fast")),
            overwrite=bool(storage_settings.get("overwrite", False)),
            reuse=bool(storage_settings.get("reuse", True)),
        )

    strength = strengths[0]
    dressed_X = prepare_magnetic(free_X, zeeman_X, field_terms=terms_X, strength=strength, unit=unit)
    dressed_Y = dressed_X if molecule_exchange else prepare_magnetic(free_Y, zeeman_Y, field_terms=terms_Y, strength=strength, unit=unit)
    system = build_system(
        dressed_X,
        dressed_Y,
        interaction_terms=interactions,
        M=M,
        system_parity=system_parity,
        lmax=lmax,
        potential=potential,
        reduced_mass=reduced_mass(mass_X, mass_Y),
        molecule_exchange=molecule_exchange,
        channel=channel_spec,
    )
    grid = prepare_potential(
        system,
        boundaries,
        half_steps,
        **orders,
        processes=processes,
        **cast(dict[str, Any], storage_settings),
    )
    if energy_mode == "collision":
        assert incident_channel is not None and system.basis is not None
        if system.basis.n_channel == 0:
            raise ValueError("No incident channel is available in the empty symmetry block")
        assert isinstance(system.basis, MagneticChannelBasis)
        index = _resolve_magnetic_incident_channel(incident_channel, system.basis)
        if any(float(val) <= 0.0 for val in energy_values):
            raise ValueError("Collision energies must be strictly positive for the incident channel to be open")
        threshold = float(system.basis.E_int[index])
        total_energies = threshold + energy_values
    else:
        total_energies = energy_values
    return solve(system, total_energies, grid, propagation(config))
