"""TOML input runner for the field-dressed atom-diatom and diatom-diatom systems."""

from pathlib import Path
from typing import Any, cast

import numpy as np
from loguru import logger

from pyticc.basis.monomer.diatom_electric_fs import build_DiatomFSElectricBasis
from pyticc.constants import CM2AU
from pyticc.electric import ElectricResponseTable, load_electronic_response_csv
from pyticc.input.common import (
    TomlTable,
    approximation,
    diatom_symbols,
    electric_strength_au,
    energies,
    potential_grid_settings,
    potential_storage_settings,
    propagation,
    required,
    resolve_path,
    section,
)
from pyticc.input.spin_resolved import _bind_pes_order, _build_atom, _build_diatom
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import SpinResolvedPES
from pyticc.result import CoupledStatesResult, ScatteringResult
from pyticc.scattering.potential import prepare_potential
from pyticc.scattering.scan import FieldScanResult, scan_fields
from pyticc.scattering.solver import solve
from pyticc.spin.monomer import prepare_atom
from pyticc.system import Approx, ChannelSpec, build_ScattSystem, element_masses_au, reduced_mass


def _integer(value: object, key: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    return value


def _field_strengths(electric: TomlTable) -> tuple[tuple[float, ...], str, bool]:
    keys = tuple(key for key in ("strength_au", "strength_kv_cm", "strengths_au", "strengths_kv_cm") if key in electric)
    if len(keys) != 1:
        raise ValueError("Specify exactly one of [electric].strength_au, strength_kv_cm, strengths_au, or strengths_kv_cm")
    key = keys[0]
    if key.startswith("strengths"):
        raw = electric[key]
        if not isinstance(raw, list) or not raw or any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in raw):
            raise ValueError(f"[electric].{key} must be a nonempty list of finite numbers")
        unit = "au" if key.endswith("au") else "kV/cm"
        return tuple(float(value) for value in raw), unit, True
    return (electric_strength_au(electric),), "au", False


def _real_pi_response(path: Path) -> ElectricResponseTable:
    """Transform real Pi_x, Pi_y records into the signed Lambda basis."""
    table = load_electronic_response_csv(path=path)
    x, y = table.table(two_lambda=2), table.table(two_lambda=-2)
    if not np.array_equal(x.r, y.r) or not np.allclose(x.mu_z, y.mu_z) or not np.allclose(x.alpha_zz, y.alpha_zz):
        raise ValueError("Real Pi response records must share r, mu_z and alpha_zz")
    return ElectricResponseTable(
        r=x.r,
        mu_z=x.mu_z,
        alpha_zz=x.alpha_zz,
        alpha_xx=(x.alpha_xx + y.alpha_xx) / 2,
        alpha_xx_off=(x.alpha_xx - y.alpha_xx) / 2,
    )


def run(
    config: TomlTable,
    base: Path,
    pes: PESWrapper | LambdaPES | SpinResolvedPES,
    *,
    atomic: bool = False,
) -> ScatteringResult | CoupledStatesResult | FieldScanResult:
    """Run a fixed-M electric calculation from parsed TOML data."""
    if not isinstance(pes, PESWrapper | LambdaPES | SpinResolvedPES):
        raise TypeError("Electric TOML input requires a PESWrapper, LambdaPES, or SpinResolvedPES")
    if approximation(config)[0] is not Approx.EXACT or any(k in config for k in ("two_J", "Jtot", "system_parity")):
        raise ValueError("Electric scattering requires exact CC and two_M without J or parity truncation")
    mon_pot_X = getattr(pes, "monomer_X", None)
    mon_pot_Y = getattr(pes, "monomer_Y", None)
    if (not atomic and mon_pot_X is None) or mon_pot_Y is None:
        raise ValueError("Electric input requires a monomer PES for each diatom")
    spin_table = section(config, "spin") if "spin" in config else section(config, "fine_structure")
    if "interaction" in spin_table and "plugins" in section(spin_table, "interaction"):
        raise ValueError("Interaction plugins require field-free atom + diatom FS scattering")
    if not atomic and ("diatom_X" not in spin_table or "diatom_Y" not in spin_table):
        raise ValueError("AB+CD_electric requires [spin.diatom_X] and [spin.diatom_Y] fine-structure sections")
    electric = section(config, "electric")
    strengths, strength_unit, scan = _field_strengths(electric)
    raw_resp_X = electric.get("response_X_csv")
    raw_resp_Y = electric.get("response_csv" if atomic else "response_Y_csv")
    response_X = None if raw_resp_X is None else resolve_path(base, str(raw_resp_X))
    response_Y = None if raw_resp_Y is None else resolve_path(base, str(raw_resp_Y))

    same_response = response_X == response_Y
    dx, dy = electric.get("unit_dipoles_X_au"), electric.get("unit_dipoles_Y_au")
    if (dx is not None and (atomic or response_X is not None)) or (dy is not None and response_Y is not None):
        raise ValueError("Specify only one response or unit dipole matrix per diatom")
    if scan and (dx is not None or dy is not None):
        raise ValueError("Explicit unit dipoles require a single field strength")
    if electric.get("response_basis") == "real_pi":
        if response_Y is None or (not atomic and response_X is None):
            raise ValueError("Real Pi conversion requires response CSV files")
        if response_X is not None:
            response_X = _real_pi_response(response_X)
        response_Y = response_X if same_response else _real_pi_response(response_Y)
    elif "response_basis" in electric:
        raise ValueError("Unsupported response_basis")

    two_M = _integer(required(config, "two_M"), "two_M")
    lmax = _integer(required(config, "lmax"), "lmax")
    molecule_exchange = _integer(config.get("molecule_exchange", 0), "molecule_exchange")
    reflection_symmetry = _integer(config.get("reflection_symmetry", 0), "reflection_symmetry")

    quadrature = section(config, "quadrature")
    if atomic:
        if molecule_exchange or response_X is not None or "response_Y_csv" in electric:
            raise ValueError("A+BC_electric requires molecule_exchange=0 and uses only response_csv")
        if "M" in config or set(quadrature) - {"n_theta"}:
            raise ValueError("A+BC_electric requires two_M and n_theta")
        free_X = _build_atom(section(spin_table, "atom"), base) if "atom" in spin_table else prepare_atom()
        mass_X = element_masses_au(str(required(config, "atom")))[0]
        free_Y, mass_Y = _build_diatom(diatom_symbols(config, "diatom"), section(config, "basis"), section(spin_table, "diatom"), mon_pot_Y, base)
        orders = {"n_theta": _integer(required(quadrature, "n_theta"), "n_theta")}
    else:
        orders = {k: _integer(required(quadrature, k), k) for k in ("n_theta_X", "n_theta_Y", "n_phi")}
        symbols_X = diatom_symbols(config, "diatom_X")
        symbols_Y = diatom_symbols(config, "diatom_Y")
        basis_X_table = section(config, "basis_X")
        basis_Y_table = section(config, "basis_Y")
        spin_X_table = section(spin_table, "diatom_X")
        spin_Y_table = section(spin_table, "diatom_Y")
        free_X, mass_X = _build_diatom(symbols_X, basis_X_table, spin_X_table, mon_pot_X, base)
        if molecule_exchange:
            if symbols_X != symbols_Y or basis_X_table != basis_Y_table or spin_X_table != spin_Y_table or not same_response or dx != dy:
                raise ValueError("AB+CD_electric molecule_exchange requires identical diatom_X and diatom_Y configurations and response tables")
            free_Y = free_X
            mass_Y = mass_X
        else:
            free_Y, mass_Y = _build_diatom(symbols_Y, basis_Y_table, spin_Y_table, mon_pot_Y, base)

    potential = _bind_pes_order(spin_table, pes) if isinstance(pes, SpinResolvedPES) else pes
    channels = section(config, "channels") if "channels" in config else {}
    if channels.get("K_cut", "none") != "none":
        raise ValueError("Electric scattering does not support K_cut")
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
        if not scan:
            raise ValueError("collision_energies_cm is only supported for field scans")
        if "incident_channel" not in config:
            raise ValueError("collision_energies_cm requires incident_channel to be specified")
        incident_channel: int | None = _integer(config["incident_channel"], "incident_channel")
        energy_values = energies(config["collision_energies_cm"], base)
    else:
        if "incident_channel" in config:
            raise ValueError("incident_channel requires collision_energies_cm instead of energies_cm")
        incident_channel = None
        energy_values = energies(config["energies_cm"], base)

    if scan:
        return scan_fields(
            free_X,
            free_Y,
            response_X,
            response_Y,
            strengths,
            energy_values,
            two_M=two_M,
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
            reflection_symmetry=reflection_symmetry,
            electric_strength_unit=cast(Any, strength_unit),
            incident_channel=incident_channel,
            storage=cast(Any, storage_settings.get("storage")),
            storage_memory_mb=float(storage_settings.get("memory_mb", 512.0)),
            compression=cast(Any, storage_settings.get("compression", "fast")),
            overwrite=bool(storage_settings.get("overwrite", False)),
            reuse=bool(storage_settings.get("reuse", True)),
        )

    strength = strengths[0]
    dressed_X = (
        free_X
        if atomic
        else build_DiatomFSElectricBasis(
            free_X, response_X, electric_strength=strength, unit_dipoles=None if dx is None else np.asarray(dx, dtype=float)
        )
    )
    dressed_Y = (
        dressed_X
        if molecule_exchange
        else build_DiatomFSElectricBasis(
            free_Y, response_Y, electric_strength=strength, unit_dipoles=None if dy is None else np.asarray(dy, dtype=float)
        )
    )
    system = build_ScattSystem(
        dressed_X,
        dressed_Y,
        two_M=two_M,
        lmax=lmax,
        potential=potential,
        reduced_mass=reduced_mass(mass_X, mass_Y),
        molecule_exchange=molecule_exchange,
        reflection_symmetry=reflection_symmetry,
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
    assert system.two_M is not None
    logger.info("Electric channels: two_M={}, M={:g}, channels={}", system.two_M, system.two_M / 2.0, system.n_channel)
    return solve(system, energy_values, grid, propagation(config))
