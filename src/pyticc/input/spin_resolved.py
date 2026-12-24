"""Field-free TOML driver for pairs of atomic and diatomic monomers."""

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
from pyticc.monomers import prepare_atom, prepare_diatom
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
    Monomer,
    NuclearSpinSpec,
)
from pyticc.system import ChannelSpec, ScattSystem, element_masses_au, reduced_mass
from pyticc.system import build_system as build_scatt_system

_FS_CONSTANT_NAMES = ("A", "B", "D", "H", "gamma", "lambda_ss", "O", "P", "Q", "M", "N")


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
    if "I" not in values:
        return None
    spins = values["I"]
    site_spins = tuple(spins) if isinstance(spins, list) else (spins,)
    exchange = values.get("nuclear_exchange_parity")
    return NuclearSpinSpec(site_spins, None if exchange is None else int(exchange))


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


def _check_keys(values: TomlTable, allowed: str, section_name: str) -> None:
    unknown = values.keys() - set(allowed.split())
    if unknown:
        raise ValueError(f"Unknown {section_name} keys: {', '.join(sorted(unknown))}. Use physical quantum numbers.")


_COMMON = "S I nuclear_exchange_parity hfs_constants f_values plugins zeeman"


def _build_atom(values: TomlTable, base: Path) -> Monomer:
    _check_keys(values, _COMMON + " L atom_parity j_levels level_energies unit energy_zero", "spin.atom")
    terms = _terms(values, base, "atom_fs", "atom_hfs")
    return prepare_atom(
        L=values.get("L"),
        S=values.get("S"),
        atom_parity=int(values.get("atom_parity", 1)),
        j_levels=values.get("j_levels"),
        level_energies=values.get("level_energies"),
        unit=cast(EnergyUnit, str(values.get("unit", "cm-1"))),
        nuclear=_nuclear_spec(values),
        hfs_constants=_atom_hfs_constants(values),
        fs_terms=tuple(t for t in terms if t.operator.basis == "atom_fs"),
        hfs_terms=tuple(t for t in terms if t.operator.basis == "atom_hfs"),
        f_values=values.get("f_values"),
        energy_zero=None if "energy_zero" not in values else float(values["energy_zero"]),
    )


def _build_diatom(
    symbols: tuple[str, str], basis_values: TomlTable, spin_values: TomlTable, potential: MonomerPES, base: Path
) -> tuple[Monomer, float]:
    _check_keys(basis_values, "r n_dvr n_podvr vmin vmax jmax j_values", "basis")
    _check_keys(
        spin_values, _COMMON + " vmin jmax j_values Lambda constants constants_csv reflection_parity hfs_constants_csv energy_zero", "spin.diatom"
    )
    duplicate = spin_values.keys() & basis_values.keys()
    if duplicate:
        raise ValueError(f"Specify {', '.join(sorted(duplicate))} in only one of basis and spin.diatom")
    interval = tuple(float(v) for v in required(basis_values, "r"))
    if len(interval) != 2:
        raise ValueError(f"basis r must contain two DVR boundaries, got {interval}")
    m1, m2 = element_masses_au(*symbols)
    terms = _terms(spin_values, base, "hund_a", "diatom_hfs")
    monomer = prepare_diatom(
        fs_terms=tuple(t for t in terms if t.operator.basis == "hund_a"),
        hfs_terms=tuple(t for t in terms if t.operator.basis == "diatom_hfs"),
        potential=potential,
        r=cast(tuple[float, float], interval),
        n_dvr=int(required(basis_values, "n_dvr")),
        n_podvr=int(required(basis_values, "n_podvr")),
        vmax=int(required(basis_values, "vmax")),
        mass=reduced_mass(m1, m2),
        jmax=spin_values.get("jmax", basis_values.get("jmax")),
        j_values=spin_values.get("j_values", basis_values.get("j_values")),
        vmin=spin_values.get("vmin", basis_values.get("vmin", 0)),
        Lambda=spin_values.get("Lambda", 0),
        S=spin_values.get("S", 0),
        constants=_diatom_fs_constants(spin_values, base) if "constants" in spin_values or "constants_csv" in spin_values else None,
        reflection_parity=int(spin_values.get("reflection_parity", 1)),
        nuclear=_nuclear_spec(spin_values),
        hfs_constants=_diatom_hfs_constants(spin_values, base),
        f_values=spin_values.get("f_values"),
        energy_zero=None if "energy_zero" not in spin_values else float(spin_values["energy_zero"]),
    )
    return monomer, m1 + m2


def _bind_pes_order(spin_table: TomlTable, pes: SpinResolvedPES) -> SpinResolvedPES:
    if "pes" not in spin_table:
        return pes
    values = section(spin_table, "pes")
    spins = tuple(required(values, "total_spins"))
    raw_states = required(values, "orbital_states")
    if not isinstance(raw_states, list) or not raw_states or any(not isinstance(s, dict) for s in raw_states):
        raise ValueError("spin.pes orbital_states must be a nonempty array of inline tables")
    states = []
    for s in raw_states:
        a_x = required(s, "a_X")
        a_y = required(s, "a_Y")
        states.append(OrbitalState(a_x, a_y))
    return replace(pes, total_spins=spins, orbital_states=tuple(states))


def build_system(config: TomlTable, base: Path, pes: SpinResolvedPES | PESWrapper | LambdaPES) -> ScattSystem:
    """Build any unified spin-resolved X + Y system from TOML."""
    spin_table = config.get("spin", config.get("fine_structure", {}))
    channels = section(config, "channels")
    approx, K_delta = approximation(config)

    if "atom_X" in spin_table and "atom_Y" in spin_table:
        mon_X = _build_atom(section(spin_table, "atom_X"), base)
        mon_Y = _build_atom(section(spin_table, "atom_Y"), base)
        mu = float(required(config, "reduced_mass_amu")) * AMU2AU
    elif "atom" in config and "diatom" in config:
        mon_pot = getattr(pes, "monomer_Y", None)
        if mon_pot is None:
            raise ValueError("Atom+diatom input requires pes.monomer_Y")
        mon_X = _build_atom(spin_table.get("atom", {}), base)
        mass_X = element_masses_au(str(required(config, "atom")))[0]
        mon_Y, mass_Y = _build_diatom(diatom_symbols(config, "diatom"), section(config, "basis"), spin_table.get("diatom", {}), mon_pot, base)
        mu = reduced_mass(mass_X, mass_Y)
    elif "diatom_X" in config and "diatom_Y" in config:
        mon_pot_X = getattr(pes, "monomer_X", None)
        mon_pot_Y = getattr(pes, "monomer_Y", None)
        if mon_pot_X is None or mon_pot_Y is None:
            raise ValueError("Diatom+diatom input requires pes.monomer_X and pes.monomer_Y")
        mon_X, mass_X = _build_diatom(diatom_symbols(config, "diatom_X"), section(config, "basis_X"), spin_table.get("diatom_X", {}), mon_pot_X, base)
        if config.get("molecule_exchange", 0):
            if (
                config["diatom_X"] != config["diatom_Y"]
                or config["basis_X"] != config["basis_Y"]
                or spin_table.get("diatom_X", {}) != spin_table.get("diatom_Y", {})
            ):
                raise ValueError("Molecule exchange requires identical species and monomer parameters")
            mon_Y, mass_Y = mon_X, mass_X
        else:
            mon_Y, mass_Y = _build_diatom(
                diatom_symbols(config, "diatom_Y"), section(config, "basis_Y"), spin_table.get("diatom_Y", {}), mon_pot_Y, base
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
    return build_scatt_system(
        mon_X,
        mon_Y,
        Jtot=required(config, "Jtot"),
        system_parity=int(required(config, "system_parity")),
        approx=approx,
        K_delta=K_delta,
        potential=bound_pes,
        interaction_terms=interactions,
        reduced_mass=mu,
        dd_ele_ele_coeff=None if dd_coeff is None else float(dd_coeff),
        molecule_exchange=int(config.get("molecule_exchange", 0)),
        channel=ChannelSpec(
            vmin_X=channels.get("vmin_X", 0),
            vmin_Y=channels.get("vmin_Y", 0),
            exchange_parity_X=channels.get("exchange_parity_X", 0),
            exchange_parity_Y=channels.get("exchange_parity_Y", 0),
            E_X_cut=float(channels.get("E_X_cut_cm", float("inf"))) * CM2AU,
            E_Y_cut=float(channels.get("E_Y_cut_cm", float("inf"))) * CM2AU,
            K_cut=k_cut(channels) if "K_cut" in channels else None,
        ),
    )


def run(config: TomlTable, base: Path, pes: SpinResolvedPES | PESWrapper | LambdaPES) -> ScatteringResult | CoupledStatesResult:
    """Run a field-free X + Y calculation from parsed TOML."""
    system = build_system(config, base, pes)
    if "collision_energies_cm" in config:
        if "energies_cm" in config:
            raise ValueError("Specify only one of energies_cm and collision_energies_cm")
        from pyticc.basis.monomer import AtomSpec, DiatomBasis

        if not isinstance(system.monomer_X, AtomSpec) or not isinstance(system.monomer_Y, DiatomBasis):
            raise ValueError("incident_v and incident_j require a numerical atom-diatom basis")
        v, j = required(config, "incident_v"), required(config, "incident_j")
        if not (0 <= v <= system.monomer_Y.vmax and 0 <= j <= system.monomer_Y.jmax):
            raise ValueError("Incident state outside diatom basis")
        if system.monomer_Y.retained is not None and (v, j) not in system.monomer_Y.retained:
            raise ValueError("Incident state excluded by monomer selection")
        total = energies(config["collision_energies_cm"], base) + system.monomer_Y.Eint[v, j]
    else:
        total = energies(required(config, "energies_cm"), base)
    boundaries, half_steps, processes = potential_grid_settings(config)
    quad_kwargs: dict[str, int] = {}
    if "diatom_X" in config:
        q = section(config, "quadrature")
        quad_kwargs = {key: int(required(q, key)) for key in ("n_theta_X", "n_theta_Y", "n_phi")}
    elif "diatom" in config:
        quad_kwargs = {"n_theta": int(required(section(config, "quadrature"), "n_theta"))}
    grid = prepare_potential(system, boundaries, half_steps, processes=processes, **quad_kwargs, **potential_storage_settings(config, base))
    return solve(system, total, grid, propagation(config))
