"""Unified TOML input runner for spin-resolved X + Y (atom or diatom, FS or HFS)."""

from dataclasses import replace
from pathlib import Path
from typing import cast

from pyticc.constants import AMU2AU, CM2AU, EnergyUnit
from pyticc.input.common import (
    TomlTable,
    approximation,
    diatom_symbols,
    energies,
    k_cut,
    potential_grid_settings,
    potential_storage_settings,
    propagation,
    required,
    resolve_path,
    section,
)
from pyticc.pes.adiabatic import MonomerPES, PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import OrbitalState, SpinResolvedPES
from pyticc.result import CoupledStatesResult, ScatteringResult
from pyticc.scattering.potential import prepare_potential
from pyticc.scattering.solver import solve
from pyticc.spin import (
    AtomHFSConstants,
    FSConstants,
    HFSConstants,
    NuclearSpinSpec,
    SpinMonomerBasis,
    prepare_atom_monomer,
    prepare_diatom_monomer,
)
from pyticc.system import ChannelSpec, ScattSystem, build_ScattSystem, element_masses_au, reduced_mass

_FS_CONSTANT_NAMES = ("A", "B", "D", "H", "gamma", "lambda_ss", "O", "P", "Q", "M", "N")


def _int_seq(values: TomlTable, key: str) -> tuple[int, ...]:
    raw = required(values, key)
    if not isinstance(raw, list) or not raw or any(not isinstance(v, int) or isinstance(v, bool) for v in raw):
        raise ValueError(f"{key} must be a nonempty list of integers, got {raw!r}")
    return tuple(raw)


def _diatom_fs_constants(values: TomlTable, base: Path) -> FSConstants | Path:
    csv_value = values.get("constants_csv")
    inline = values.get("constants")
    if csv_value is not None and inline is not None:
        raise ValueError("Specify constants_csv or constants, not both")
    if csv_value is not None:
        return resolve_path(base, str(csv_value))
    if not isinstance(inline, dict):
        raise ValueError("A spin-resolved diatom requires constants_csv or a constants table")
    unknown = set(inline) - {*_FS_CONSTANT_NAMES, "unit"}
    if unknown:
        raise ValueError(f"Unknown fine-structure constants: {', '.join(sorted(unknown))}")
    unit = cast(EnergyUnit, str(inline.get("unit", "cm-1")))
    return FSConstants.from_unit(unit, **{name: float(inline.get(name, 0.0)) for name in _FS_CONSTANT_NAMES})


def _nuclear_spec(values: TomlTable) -> NuclearSpinSpec | None:
    if "nuclear_two_spins" not in values:
        return None
    two_spins = _int_seq(values, "nuclear_two_spins")
    exchange = values.get("nuclear_exchange_parity")
    return NuclearSpinSpec(two_spins, None if exchange is None else int(exchange))


def _atom_hfs_constants(values: TomlTable) -> AtomHFSConstants | None:
    raw = values.get("hfs_constants")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("hfs_constants must be a TOML table")
    unit = cast(EnergyUnit, str(raw.get("unit", "MHz")))
    return AtomHFSConstants.from_unit(
        unit,
        orbital=float(raw.get("orbital", 0.0)),
        fermi=float(raw.get("fermi", 0.0)),
        quadrupole=float(raw.get("quadrupole", 0.0)),
        A_j=None if "A_j" not in raw else tuple(float(x) for x in raw["A_j"]),
        B_j=None if "B_j" not in raw else tuple(float(x) for x in raw["B_j"]),
    )


def _diatom_hfs_constants(values: TomlTable, base: Path) -> HFSConstants | Path | None:
    csv_val = values.get("hfs_constants_csv")
    inline = values.get("hfs_constants")
    if csv_val is not None and inline is not None:
        raise ValueError("Specify hfs_constants_csv or hfs_constants, not both")
    if csv_val is not None:
        return resolve_path(base, str(csv_val))
    if inline is None:
        return None
    if not isinstance(inline, dict):
        raise ValueError("hfs_constants must be a TOML table")
    unit = cast(EnergyUnit, str(inline.get("unit", "MHz")))
    kwargs = {}
    for k, v in inline.items():
        if k == "unit":
            continue
        kwargs[k] = tuple(float(x) for x in v) if isinstance(v, list) else float(v)
    return HFSConstants.from_unit(unit, **kwargs)


def _terms(values: TomlTable, base: Path, *bases: str):
    if "plugins" not in values:
        return ()
    from pyticc.plugins.loader import configured_terms

    return configured_terms(values, base, bases)


def _build_atom(values: TomlTable, base: Path) -> SpinMonomerBasis:
    terms = _terms(values, base, "atom_fs", "atom_hfs")
    return prepare_atom_monomer(
        two_L=int(required(values, "two_L")),
        two_S=int(required(values, "two_S")),
        atom_parity=int(required(values, "atom_parity")),
        two_j_levels=_int_seq(values, "two_j_levels"),
        level_energies=required(values, "level_energies"),
        unit=cast(EnergyUnit, str(values.get("energy_unit", "cm-1"))),
        nuclear=_nuclear_spec(values),
        hfs_constants=_atom_hfs_constants(values),
        fs_terms=tuple(t for t in terms if t.operator.basis == "atom_fs"),
        hfs_terms=tuple(t for t in terms if t.operator.basis == "atom_hfs"),
        two_f_values=_int_seq(values, "two_f_values") if "two_f_values" in values else None,
        energy_zero=None if "energy_zero" not in values else float(values["energy_zero"]),
    )


def _build_diatom(
    symbols: tuple[str, str], basis_values: TomlTable, spin_values: TomlTable, potential: MonomerPES, base: Path
) -> tuple[SpinMonomerBasis, float]:
    interval = tuple(float(v) for v in required(basis_values, "r"))
    if len(interval) != 2:
        raise ValueError(f"basis r must contain two DVR boundaries, got {interval}")
    m1, m2 = element_masses_au(*symbols)
    terms = _terms(spin_values, base, "hund_a", "diatom_hfs")
    monomer = prepare_diatom_monomer(
        fs_terms=tuple(t for t in terms if t.operator.basis == "hund_a"),
        hfs_terms=tuple(t for t in terms if t.operator.basis == "diatom_hfs"),
        potential=potential,
        r=cast(tuple[float, float], interval),
        n_dvr=int(required(basis_values, "n_dvr")),
        n_podvr=int(required(basis_values, "n_podvr")),
        vmax=int(required(basis_values, "vmax")),
        mass=reduced_mass(m1, m2),
        two_jmax=cast(int | None, spin_values.get("two_jmax")),
        two_j_values=_int_seq(spin_values, "two_j_values") if "two_j_values" in spin_values else None,
        two_lambda_abs=int(required(spin_values, "two_lambda_abs")),
        two_S=int(required(spin_values, "two_S")),
        constants=_diatom_fs_constants(spin_values, base),
        reflection_parity=int(spin_values.get("reflection_parity", 1)),
        nuclear=_nuclear_spec(spin_values),
        hfs_constants=_diatom_hfs_constants(spin_values, base),
        two_f_values=_int_seq(spin_values, "two_f_values") if "two_f_values" in spin_values else None,
        energy_zero=None if "energy_zero_au" not in spin_values else float(spin_values["energy_zero_au"]),
    )
    return monomer, m1 + m2


def _bind_pes_order(spin_table: TomlTable, pes: SpinResolvedPES) -> SpinResolvedPES:
    if "pes" not in spin_table:
        return pes
    values = section(spin_table, "pes")
    spins = _int_seq(values, "two_total_spins")
    raw_states = required(values, "orbital_states")
    if not isinstance(raw_states, list) or not raw_states or any(not isinstance(s, dict) for s in raw_states):
        raise ValueError("spin.pes orbital_states must be a nonempty array of inline tables")
    states = []
    for s in raw_states:
        a_x = int(s["two_a_X"] if "two_a_X" in s else (s["two_lambda_X"] if "two_lambda_X" in s else s["two_lambda_atom"]))
        a_y = int(s["two_a_Y"] if "two_a_Y" in s else s["two_lambda_Y"])
        states.append(OrbitalState(a_x, a_y))
    return replace(pes, two_total_spins=spins, orbital_states=tuple(states))


def build_system(config: TomlTable, base: Path, pes: SpinResolvedPES | PESWrapper | LambdaPES) -> ScattSystem:
    """Build any unified spin-resolved X + Y system from TOML."""
    spin_table = section(config, "spin") if "spin" in config else section(config, "fine_structure")
    channels = section(config, "channels")
    approx, K_delta = approximation(config)

    if "atom_X" in spin_table and "atom_Y" in spin_table:
        mon_X = _build_atom(section(spin_table, "atom_X"), base)
        mon_Y = _build_atom(section(spin_table, "atom_Y"), base)
        mu = float(required(config, "reduced_mass_amu")) * AMU2AU
    elif "atom" in spin_table and "diatom" in spin_table:
        mon_pot = getattr(pes, "monomer_Y", None)
        if mon_pot is None:
            raise ValueError("Atom+diatom spin input requires pes.monomer_Y")
        mon_X = _build_atom(section(spin_table, "atom"), base)
        mass_X = element_masses_au(str(required(config, "atom")))[0]
        mon_Y, mass_Y = _build_diatom(diatom_symbols(config, "diatom"), section(config, "basis"), section(spin_table, "diatom"), mon_pot, base)
        mu = reduced_mass(mass_X, mass_Y)
    elif "diatom_X" in spin_table and "diatom_Y" in spin_table:
        mon_pot_X = getattr(pes, "monomer_X", None)
        mon_pot_Y = getattr(pes, "monomer_Y", None)
        if mon_pot_X is None or mon_pot_Y is None:
            raise ValueError("Diatom+diatom spin input requires pes.monomer_X and pes.monomer_Y")
        mon_X, mass_X = _build_diatom(
            diatom_symbols(config, "diatom_X"), section(config, "basis_X"), section(spin_table, "diatom_X"), mon_pot_X, base
        )
        mon_Y, mass_Y = _build_diatom(
            diatom_symbols(config, "diatom_Y"), section(config, "basis_Y"), section(spin_table, "diatom_Y"), mon_pot_Y, base
        )
        mu = reduced_mass(mass_X, mass_Y)
    else:
        raise ValueError("TOML spin section must define (atom_X, atom_Y), (atom, diatom), or (diatom_X, diatom_Y)")

    interactions = ()
    if "interaction" in spin_table:
        from pyticc.tensor.registry import channel_id

        interactions = _terms(section(spin_table, "interaction"), base, channel_id(mon_X, mon_Y))
    bound_pes = _bind_pes_order(spin_table, pes) if isinstance(pes, SpinResolvedPES) else pes
    dd_coeff = spin_table.get("dd_ele_ele_coeff_au_bohr3", config.get("dd_ele_ele_coeff"))
    return build_ScattSystem(
        mon_X,
        mon_Y,
        two_J=int(required(config, "two_J")),
        system_parity=int(required(config, "system_parity")),
        approx=approx,
        K_delta=K_delta,
        potential=bound_pes,
        interaction_terms=interactions,
        reduced_mass=mu,
        dd_ele_ele_coeff=None if dd_coeff is None else float(dd_coeff),
        molecule_exchange=int(config.get("molecule_exchange", 0)),
        channel=ChannelSpec(
            E_X_cut=float(channels.get("E_X_cut_cm", float("inf"))) * CM2AU,
            E_Y_cut=float(channels.get("E_Y_cut_cm", float("inf"))) * CM2AU,
            K_cut=k_cut(channels) if "K_cut" in channels else None,
        ),
    )


def run(config: TomlTable, base: Path, pes: SpinResolvedPES | PESWrapper | LambdaPES) -> ScatteringResult | CoupledStatesResult:
    """Run any spin-resolved X + Y calculation from parsed TOML."""
    system = build_system(config, base, pes)
    boundaries, half_steps, processes = potential_grid_settings(config)
    assert isinstance(system.monomer_X, SpinMonomerBasis) and isinstance(system.monomer_Y, SpinMonomerBasis)
    quad_kwargs: dict[str, int] = {}
    if system.monomer_X.is_diatom and system.monomer_Y.is_diatom:
        q = section(config, "quadrature")
        quad_kwargs = {"n_theta_X": int(required(q, "n_theta_X")), "n_theta_Y": int(required(q, "n_theta_Y")), "n_phi": int(required(q, "n_phi"))}
    elif system.monomer_X.is_diatom or system.monomer_Y.is_diatom:
        q = section(config, "quadrature")
        quad_kwargs = {"n_theta": int(required(q, "n_theta"))}
    grid = prepare_potential(system, boundaries, half_steps, processes=processes, **quad_kwargs, **potential_storage_settings(config, base))
    return solve(system, energies(required(config, "energies_cm"), base), grid, propagation(config))
