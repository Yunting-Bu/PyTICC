"""English forms matching the supported PyTICC public APIs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .config import Project
from .field_help import field_help


@dataclass(frozen=True)
class System:
    """Supported calculation and its monomer types.

    Members:
        name: str - staged calculation identifier.
        kinds: tuple - X/Y monomer kinds; None means no separate Y object.
        labels: tuple - physical X/Y arrangement labels.
        quadrature: tuple - supported angular-grid keyword arguments.
    """

    name: str
    kinds: tuple[str, str | None]
    labels: tuple[str, str]
    quadrature: tuple[str, ...]


SYSTEMS = {
    system.name: system
    for system in (
        System("A+BC", ("Atom", "Diatom"), ("A", "BC"), ("n_theta",)),
        System("AB+CD", ("Diatom", "Diatom"), ("AB", "CD"), ("n_theta_X", "n_theta_Y", "n_phi")),
        System("A+BCD", ("Atom", "Triatom"), ("A", "BCD"), ("n_theta_1", "n_theta_2", "n_phi")),
        System("A+BC_diabatic", ("Atom", "Diabatic diatom"), ("A", "BC"), ("n_theta",)),
        System("A+BC_electric", ("Atom", "Electric diatom"), ("A", "BC"), ("n_theta",)),
        System("A+BC_magnetic", ("Atom", "Magnetic diatom"), ("A", "BC"), ("n_theta",)),
        System("AB+CD_electric", ("Electric diatom", "Electric diatom"), ("AB", "CD"), ("n_theta_X", "n_theta_Y", "n_phi")),
        System("AB+CD_magnetic", ("Magnetic diatom", "Magnetic diatom"), ("AB", "CD"), ("n_theta_X", "n_theta_Y", "n_phi")),
        System("A+BC_fine_structure", ("Atom", "FS diatom"), ("A", "BC"), ("n_theta",)),
        System("A+B_fine_structure", ("FS atom", "FS atom"), ("A", "B"), ()),
        System("A+BC_both_fs", ("FS atom", "FS diatom"), ("A", "BC"), ("n_theta",)),
        System("AB+CD_fine_structure", ("FS diatom", "FS diatom"), ("AB", "CD"), ("n_theta_X", "n_theta_Y", "n_phi")),
        System("A+BC_Delves", ("Delves", None), ("A,B,C", ""), ()),
        System("A+B_hyperfine", ("HFS atom", "HFS atom"), ("A", "B"), ()),
        System("A+BC_hyperfine", ("HFS atom", "HFS diatom"), ("A", "BC"), ("n_theta",)),
        System("AB+CD_hyperfine", ("HFS diatom", "HFS diatom"), ("AB", "CD"), ("n_theta_X", "n_theta_Y", "n_phi")),
    )
}


MODELS = {
    "A+B": {"Fine structure": "A+B_fine_structure", "Hyperfine": "A+B_hyperfine"},
    "A+BC": {
        "Spin-free": "A+BC",
        "Fine structure": "A+BC_both_fs",
        "Hyperfine": "A+BC_hyperfine",
        "Electric field": "A+BC_electric",
        "Magnetic field": "A+BC_magnetic",
        "Diabatic": "A+BC_diabatic",
        "Delves": "A+BC_Delves",
    },
    "AB+CD": {
        "Spin-free": "AB+CD",
        "Fine structure": "AB+CD_fine_structure",
        "Hyperfine": "AB+CD_hyperfine",
        "Electric field": "AB+CD_electric",
        "Magnetic field": "AB+CD_magnetic",
    },
    "A+BCD": {"Triatom": "A+BCD"},
}


def geometry(system: str) -> str:
    """Return the collision partners independently of the selected model."""
    return system.partition("_")[0] if system in SYSTEMS else system


def model_name(system: str) -> str:
    """Look up the displayed model for a staged calculation."""
    if system == "A+BC_fine_structure":
        return "Fine structure"
    return next((label for label, code in MODELS.get(geometry(system), {}).items() if code == system), "")


def uses_exchange(project: Project) -> bool:
    """Exchange sectors require identical partners in exact CC."""
    return (
        geometry(project.system) in ("A+B", "AB+CD")
        and project.get("monomer_Y", "reuse_X") == "True"
        and (project.system.endswith(("_electric", "_magnetic", "_hyperfine")) or project.get("channels", "approx") == "exact")
    )


def selection_keys(system: str) -> tuple[str, ...]:
    """Keep only channel restrictions used by the selected basis."""
    if system.endswith(("_electric", "_magnetic")):
        return ()
    if system == "A+BC_Delves":
        return ("K_cut", "exchange_parity_Y")
    if system in ("A+BC", "A+BC_diabatic"):
        return ("K_cut", "vmin_Y", "exchange_parity_Y")
    if system == "AB+CD":
        return ("K_cut", "vmin_X", "vmin_Y", "exchange_parity_X", "exchange_parity_Y")
    return ("K_cut",)


@dataclass(frozen=True)
class Field:
    """One explicit scientific form control.

    Members:
        section, key: str - stable project-field address.
        label: str - English quantity and unit, where applicable.
        choices: tuple - finite choices; empty means a typed text value.
        path: bool - enable a filesystem picker.
        directory: bool - whether the picker selects a directory.
        placeholder: str - empty-input explanation, without assigning a value.
        hint: str - persistent help displayed below the control.
        group: str - optional TOML table heading.
    """

    section: str
    key: str
    label: str
    choices: tuple[str, ...] = ()
    path: bool = False
    directory: bool = False
    placeholder: str = ""
    hint: str = ""
    group: str = ""


def monomer_defaults(kind: str, side: str) -> dict[str, str]:
    """Return explicit starting parameters for one monomer type."""
    elements = (
        ["Ar"]
        if kind == "Atom"
        else ["O"]
        if kind in ("FS atom", "HFS atom")
        else ["H", "O", "H"]
        if kind == "Triatom"
        else ["H"] * 3
        if kind == "Delves"
        else ["H", "H"]
        if side == "X"
        else ["H", "F"]
    )
    values = {
        "kind": kind,
        "label": "",
        "structureless": "False",
        "elements": repr(elements),
        "masses_amu": "None",
        "potential": f"pes.monomer_{side}",
        "r": "(0.4, 3.5)" if side == "X" else "(0.7, 4.7)",
        "n_dvr": "99",
        "n_podvr": "5" if side == "X" else "3",
        "vmax": "0",
        "jmax": "2",
        "energy_zero": "None",
        "extra": "{}",
        "reuse_X": "False",
        "constants": "fine_structure.csv",
        "j_values": "",
        "Lambda": "1",
        "S": "0.5",
        "reflection_parity": "1",
        "L": "1",
        "atom_parity": "1",
        "j_levels": "(0, 1, 2)",
        "level_energies": "(0.0, 60.0, 180.0)",
        "level_unit": "cm-1",
        "n_state": "2",
        "response": "response.csv",
        "atom_structure": "",
        "spin_plugins": "",
        "field_plugins": "",
        "zeeman": "",
        "m_values": "",
        "M": "0",
        "lmax": "5",
        "equilibrium": "(1.8, 1.8, 1.83)",
        "n_theta": "8",
        "j1max": "2",
        "j2max": "1",
        "tmax": "2",
        "embedding": "bisector_z",
        "exchange_parity": "0",
        "matching_tolerance": "1e-8",
        "Kmax": "None",
        "scaled_r_step": "0.01",
        "scaled_r_scan_max": "10.0",
        "nuclear_spins": "(1, 0)",
        "hfs_constants": "hyperfine.csv",
        "f_values": "None",
        "nuclear_exchange": "0",
    }
    if kind in ("Electric diatom", "Magnetic diatom"):
        values.update(S="0", Lambda="0", jmax="2", constants="")
    if kind in ("FS atom", "HFS atom"):
        values.update(S="1", energy_zero="0.0")
    if kind == "HFS atom":
        values.update(nuclear_spin="0.5", hfs_constants="{}")
    if kind in ("FS diatom", "HFS diatom"):
        values.update(jmax="2.5", elements="['N', 'O']", r="(1.6, 3.2)")
    if kind == "Triatom":
        values.update(r="((1.2, 2.8), (1.2, 2.8))", n_dvr="(24, 24)", n_podvr="(2, 2)", vmax="(0, 0)")
    if kind == "Delves":
        values["energy_zero"] = "minimum"
    if kind == "Diabatic diatom":
        values["potential"] = "pes.monomer_values"
    return values


def default_project(system: str = "AB+CD", workspace: Path | None = None) -> Project:
    """Supply configuration defaults for imported projects and explicit examples."""
    if system == "hyperfine":
        system = "AB+CD_hyperfine"
    if system not in SYSTEMS:
        raise ValueError(f"Unsupported system: {system}")
    candidate = Path(__file__).resolve().parents[2]
    workspace = workspace or (candidate if (candidate / "example").is_dir() else Path.cwd())
    definition = SYSTEMS[system]
    project = Project("H2HF-demo" if system == "AB+CD" else "PyTICC-project", system, workspace.resolve())
    project.sections = {
        "pes": {
            "loader": "sources",
            "directory": "example/H2HF/pes",
            "sources": "['pesh2hf.f']",
            "wrapper": "pyticc_wrapper.f90",
            "manifest": "pes.toml",
            "workdir": ".",
            "lapack": "False",
            "representation": "scalar",
            "factory": "",
            "kwargs": "{}",
            "data_files": "[]",
            "n_state": "2",
        },
        "channels": {
            "J": "0",
            "strength": "0.0",
            "field_unit": "G" if system.endswith("_magnetic") else "au",
            "reflection_symmetry": "0",
            "interaction_plugins": "",
            "system_parity": "1",
            "M": "0",
            "lmax": "5",
            "jmax": "2",
            "approx": "exact",
            "K_delta": "1",
            "vmin_X": "0",
            "vmin_Y": "0",
            "exchange_parity_X": "1" if system == "AB+CD" else "0",
            "exchange_parity_Y": "0",
            "E_X_cut": "1000.0",
            "E_Y_cut": "1000.0",
            "K_cut": "None",
            "molecule_exchange": "0",
            "magnetic_dipole_coefficient": "0.0",
            "reduced_mass_amu": "None",
            "extra": "{}",
        },
        "grid": {
            "boundaries": "(4.5, 6.5, 10.5, 20.5)",
            "half_steps": "(0.1, 0.2, 0.5)",
            "processes": "1",
            "source": "generate",
            "directory": "work/pyticc-ui/grid",
            "save": "True",
        },
        "quadrature": {key: "True" if key == "delta_symmetry" else "None" if key == "n_theta_1" else "10" for key in definition.quadrature},
        "energy": {
            "kind": "total",
            "unit": "cm-1",
            "source": "values",
            "values": "[100.0, 300.0, 500.0]",
            "code": "energies = np.unique(np.concatenate((\n    np.geomspace(1e-4, 1.0, 120),\n    np.linspace(1.0, 100.0, 200),\n)))",
            "file": "energies.txt",
            "reference": "lowest",
            "entrance_key": "",
        },
        "propagation": {"boundary": "adiabatic", "device": "auto", "memory_mb": "512.0"},
        "output": {"directory": "work/pyticc-ui/results"},
    }
    for side, kind in zip(("X", "Y"), definition.kinds, strict=True):
        if kind:
            project.sections[f"monomer_{side}"] = monomer_defaults(kind, side)
    if system == "A+BC":
        project.sections["pes"].update(directory="example/ArHF/pes", sources="['interaction-PES.f']")
        project.sections["monomer_Y"].update(r="(1.5, 4.5)", n_dvr="100", n_podvr="5", jmax="4")
    if system == "A+BC_Delves":
        project.sections["pes"]["representation"] = "total"
        project.sections["grid"]["boundaries"] = "('rho_min', 12.0)"
    if system.endswith("_hyperfine"):
        project.sections["pes"].update(loader="python")
    if "fine_structure" in system or "both_fs" in system:
        project.sections["pes"].update(loader="python", representation="spin_resolved")
    if system == "A+BC_fine_structure":
        project.sections["pes"]["representation"] = "lambda"
    if system == "A+BC_diabatic":
        project.sections["pes"]["representation"] = "diabatic"
    return project


def new_monomer(kind: str, side: str) -> dict[str, str]:
    """Create empty monomer fields, retaining only the selected structural type."""
    values = dict.fromkeys(monomer_defaults(kind, side), "")
    values["kind"] = kind
    return values


def new_project(system: str = "", workspace: Path | None = None) -> Project:
    """Create an empty project without example parameters, paths or a selected system."""
    template = default_project(system or "AB+CD", workspace)
    sections = {name: dict.fromkeys(values, "") for name, values in template.sections.items()}
    if system:
        for side, kind in zip(("X", "Y"), SYSTEMS[system].kinds, strict=True):
            if kind:
                sections[f"monomer_{side}"]["kind"] = kind
    if system.startswith("A+B_"):
        sections["pes"]["loader"] = "python"
    return Project("", system, workspace, sections)


def _energy_zero_field(section: str, kind: str) -> Field:
    """Explain the existing core reference for each monomer type."""
    reference = {
        "Diatom": "the v=0, j=0 level",
        "Diabatic diatom": "the v=0, j=0 level of the first electronic state",
        "Electric diatom": "the core field-dressed reference",
        "Magnetic diatom": "the core field-dressed reference",
        "Triatom": "the J=0 ground level",
        "FS atom": "the lowest supplied atomic level",
        "HFS atom": "the lowest supplied atomic level",
        "FS diatom": "the lowest retained fine-structure level",
        "HFS diatom": "the fine-structure ground reference, shared across nuclear-spin sectors",
    }[kind]
    unit = "level unit" if kind in ("FS atom", "HFS atom") else "Hartree"
    return Field(
        section,
        "energy_zero",
        f"Energy zero ({unit})",
        placeholder="Automatic (see below)",
        hint=f"Blank or None: use {reference} as zero. A number is the absolute energy to subtract ({unit}); 0 keeps the original reference.",
    )


def fields(project: Project, step: int, side: str = "X") -> list[Field]:
    """Return applicable controls for one workflow step."""
    if step == 6:
        from .analysis import analysis_fields

        return analysis_fields(project)
    if project.system == "Archive":
        return [Field("output", "directory", "Result directory", path=True, directory=True)]
    if project.native is not None:
        from .native import native_fields

        return native_fields(project, step)
    result = []
    for field in _fields(project, step, side):
        placeholder, hint = field_help(field.section, field.key, project.get(field.section, "kind"), project.system)
        result.append(replace(field, placeholder=field.placeholder or placeholder, hint=field.hint or hint))
    return result


def _plugin_field(section: str, key: str, label: str) -> Field:
    return Field(
        section,
        key,
        label,
        placeholder='[{path="plugin", parameters={c=1.0}}]',
        hint="Optional TOML array. Paths use Workspace. Run only trusted plugins and callbacks.",
    )


def _fields(project: Project, step: int, side: str) -> list[Field]:
    """Select controls without applying shared input explanations."""
    if not project.system and step != 0:
        return []
    f = Field
    if step == 0:
        values = [
            f("project", "name", "Project"),
            f("project", "geometry", "System", tuple(MODELS)),
            *(
                [f("project", "model", "Model", tuple(MODELS[geometry(project.system)]))]
                if project.system and len(MODELS[geometry(project.system)]) > 1
                else []
            ),
            f("project", "workspace", "Workspace", path=True, directory=True),
            f(
                "output",
                "directory",
                "Result directory",
                path=True,
                directory=True,
                hint="Required folder, relative to Workspace or absolute. Stores levels, channels, logs and S matrices in one subdirectory per run.",
            ),
            f("pes", "loader", "PES loader", ("sources", "manifest", "python")),
        ]
        if geometry(project.system) == "A+B":
            values = [item for item in values if item.key != "loader"]
        if not project.get("pes", "loader"):
            return values
        if project.get("pes", "loader") == "python":
            return values + [
                f("pes", "factory", "Factory (module/file:function)", path=True),
                f("pes", "kwargs", "Factory keyword arguments"),
                f("pes", "data_files", "Extra PES data files"),
            ]
        values += [f("pes", "directory", "PES directory", path=True, directory=True)]
        if project.get("pes", "loader") == "manifest":
            values += [f("pes", "manifest", "PES manifest", path=True)]
        else:
            values += [f("pes", "sources", "Fortran source files", path=True), f("pes", "wrapper", "Wrapper", path=True)]
        return values + [
            f("pes", "representation", "Representation", ("scalar", "diabatic", "lambda", "total")),
            f("pes", "workdir", "PES runtime directory", path=True, directory=True),
            f("pes", "lapack", "Link LAPACK", ("False", "True")),
            *([f("pes", "n_state", "Diabatic state count")] if project.get("pes", "representation") == "diabatic" else []),
            f("pes", "data_files", "Extra PES data files"),
        ]
    if step == 1:
        section = f"monomer_{side}"
        kind = SYSTEMS[project.system].kinds[0 if side == "X" else 1]
        values = [
            f(section, "label", "Species label (optional)"),
            f(section, "elements", "Ordered elements"),
            f(
                section,
                "masses_amu",
                "Atomic masses (amu)",
                placeholder="Automatic from selected elements",
                hint="Blank or None uses built-in atomic masses. Custom: [mass_1, mass_2, ...] in amu, in the same order as Ordered elements.",
            ),
        ]
        if side == "Y" and SYSTEMS[project.system].kinds[0] == kind:
            values += [f(section, "reuse_X", "Use X basis (identical species)", ("False", "True"))]
            if project.get(section, "reuse_X") == "True":
                return values
        if project.system.endswith(("_electric", "_magnetic")):
            if kind == "Atom":
                values.append(
                    f(
                        section,
                        "atom_structure",
                        "Atomic structure",
                        placeholder="Structureless atom",
                        hint="Optional prepare_atom arguments, e.g. {'L': 1, 'S': 1, 'j_levels': [0,1,2], 'level_energies': [0,60,180]} in cm-1.",
                    )
                )
            if project.system.endswith("_magnetic"):
                values.append(
                    f(
                        section,
                        "zeeman",
                        "Zeeman constants",
                        placeholder="Default g factors",
                        hint="Dictionary of g factors or diatom CSV. With plugins, blank uses only custom terms. Enter {} to include defaults.",
                    )
                )
            elif kind != "Atom":
                values.append(
                    f(
                        section,
                        "response",
                        "Electric-response CSV",
                        path=True,
                        hint="Relative to Workspace. Leave blank for a custom field operator alone.",
                    )
                )
            values += [
                f(section, "m_values", "Retained m values", placeholder="All projections"),
                _plugin_field(section, "field_plugins", "Field plugins"),
            ]
        if kind == "Atom":
            return values
        if kind in ("FS atom", "HFS atom"):
            values.append(
                f(
                    section,
                    "structureless",
                    "Structureless atom",
                    ("False", "True"),
                    placeholder="False",
                    hint="True retains a single even-parity j = 0 level without nuclear spin.",
                )
            )
            if project.get(section, "structureless") == "True":
                return values
            atom_fields = (
                values
                + [
                    f(section, key, label)
                    for key, label in (
                        ("L", "L"),
                        ("S", "S"),
                        ("atom_parity", "Atomic parity"),
                        ("j_levels", "Retained j levels"),
                        ("level_energies", "Experimental level energies"),
                        ("level_unit", "Level energy unit"),
                    )
                ]
                + [_energy_zero_field(section, kind)]
            )
            if kind == "HFS atom":
                atom_fields.extend(
                    [
                        f(section, "nuclear_spin", "Nuclear spin I", placeholder="Blank for no nuclear spin"),
                        f(
                            section,
                            "hfs_constants",
                            "Hyperfine constants",
                            placeholder="{'fermi': 1420.4}",
                            hint="Dictionary in MHz by default. Optional keys: unit, orbital, fermi, quadrupole, A_j, B_j.",
                        ),
                        f(section, "f_values", "Retained f values", placeholder="All", hint="Optional list of physical f values."),
                    ]
                )
            return atom_fields + [_plugin_field(section, "spin_plugins", "Monomer plugins")]
        if kind == "Delves":
            return values + [
                f(
                    section,
                    "energy_zero",
                    "Energy zero",
                    ("native", "minimum"),
                    placeholder="Native PES reference",
                    hint="Blank or native keeps the total-PES reference. Minimum subtracts the lowest asymptotic potential minimum.",
                ),
                f(section, "scaled_r_step", "Minimum scan step (bohr)"),
                f(section, "scaled_r_scan_max", "Minimum scan limit (bohr)"),
            ]
        values += [
            f(
                section,
                "potential",
                "Monomer potential",
                placeholder="Automatic from PES",
                hint="Blank uses this molecule's isolated potential from the PES. Override with pes.monomer_X / pes.monomer_Y or module:function.",
            ),
            f(
                section,
                "r",
                "DVR interval(s) (bohr)",
                placeholder="((r1_min, r1_max), (r2_min, r2_max))" if kind == "Triatom" else "(r_min, r_max)",
                hint=(
                    "Enter ((r1_min, r1_max), (r2_min, r2_max)) in bohr for the two radial coordinates."
                    if kind == "Triatom"
                    else "Enter (r_min, r_max) in bohr. The first number is the lower bond-length bound."
                ),
            ),
            f(section, "n_dvr", "n_dvr"),
            f(section, "n_podvr", "n_podvr"),
            f(section, "vmax", "vmax"),
        ]
        if kind == "Triatom":
            values += [f(section, "embedding", "Embedding", ("bisector_z", "bisector_x", "jacobi_z"))]
            keys = ("equilibrium", "n_theta", "j1max", "j2max", "tmax", "exchange_parity", "matching_tolerance", "Kmax")
            values += [f(section, key, key + (" (bohr, bohr, rad)" if key == "equilibrium" else "")) for key in keys]
        elif kind in ("FS diatom", "HFS diatom", "Electric diatom", "Magnetic diatom"):
            values += [f(section, "jmax", "Maximum j"), f(section, "j_values", "Explicit j values (optional)")]
            values += [f(section, key, key) for key in ("Lambda", "S")]
            values += [
                f(
                    section,
                    "reflection_parity",
                    "reflection_parity",
                    placeholder="+1 (Sigma+)",
                    hint="Blank: +1. Used for Sigma (Lambda = 0): +1 for Sigma+, -1 for Sigma-. Ignored for NO (Pi) and Delta states.",
                )
            ]
            values += [f(section, "constants", "FS constants (CSV / dict)", path=True)]
            values.append(_plugin_field(section, "spin_plugins", "Monomer plugins"))
            if kind == "HFS diatom":
                values += [f(section, key, key) for key in ("nuclear_spins", "f_values", "nuclear_exchange")]
                values += [f(section, "hfs_constants", "Hyperfine constants CSV", path=True)]
        else:
            values += [f(section, "jmax", "jmax")]
            if kind == "Diabatic diatom":
                values += [f(section, "n_state", "Electronic state count")]
        return values + [_energy_zero_field(section, kind), f(section, "extra", "Additional API keyword arguments")]
    if step == 2:
        values = [
            f("channels", "J", "Total J (integer or half-integer)"),
            f("channels", "system_parity", "System parity", ("1", "-1")),
        ]
        for side in ("X", "Y"):
            if side == "X" and (
                project.system == "A+BC_Delves"
                or (SYSTEMS[project.system].kinds[0] == "Atom" and not project.system.endswith(("_electric", "_magnetic")))
            ):
                continue
            finite = project.system == "A+BC_Delves"
            values += [
                f(
                    "channels",
                    f"E_{side}_cut",
                    "Channel max energy (cm-1)" if finite else f"{side} energy cutoff (cm-1)",
                    placeholder="Finite maximum required" if finite else "Unlimited",
                    hint=(
                        "Required: a finite channel-energy maximum relative to the total-PES zero. Delves uses it to construct the asymptotic basis."
                        if finite
                        else f"Blank: keep all prepared {side} levels. A number limits the internal energy relative to this monomer's zero (cm-1)."
                    ),
                )
            ]
        keys = list(selection_keys(project.system))
        if project.system.endswith(("_electric", "_magnetic")):
            electric = project.system.endswith("_electric")
            units = ("au", "kV/cm") if electric else ("G", "T", "mT", "kG", "au")
            values = [
                f("channels", "strength", "Field strength", hint="One value for both monomers. Open a calculation TOML for a scan."),
                f("channels", "field_unit", "Field unit", units),
            ] + [value for value in values if value.key.startswith("E_") or (not electric and value.key == "system_parity")]
            keys = ["M", "lmax"]
            if electric:
                values.append(
                    f("channels", "reflection_symmetry", "Reflection symmetry", ("0", "1", "-1"), hint="0 disables symmetry. ±1 requires M = 0.")
                )
            values.append(_plugin_field("channels", "interaction_plugins", "Interaction plugins"))
        elif project.system == "A+BC_Delves":
            keys += ["jmax"]
        elif not project.system.endswith(("_hyperfine", "_diabatic")):
            values += [f("channels", "approx", "Approximation", ("exact", "cs", "nncc"))]
            if project.get("channels", "approx") == "nncc":
                keys += ["K_delta"]
            if "fine_structure" in project.system or "both_fs" in project.system:
                keys += ["magnetic_dipole_coefficient"]
        if project.system.endswith(("_fine_structure", "_both_fs", "_hyperfine")):
            values.append(_plugin_field("channels", "interaction_plugins", "Interaction plugins"))
        if uses_exchange(project):
            keys.append("molecule_exchange")
        if project.system != "A+BC_Delves":
            keys += ["reduced_mass_amu"]
        values += [
            f(
                "channels",
                key,
                key,
                placeholder="All allowed K" if key == "K_cut" else "",
                hint=("Blank keeps every allowed K. Enter the largest physical K to retain." if key == "K_cut" else ""),
            )
            for key in keys
        ]
        return values + [f("channels", "extra", "Additional system keyword arguments")]
    if step == 3:
        values = [f("grid", "boundaries", "Radial boundaries (bohr)"), f("grid", "half_steps", "Radial half-steps (bohr)")]
        if project.system == "A+BC_Delves":
            return values
        values.append(f("grid", "source", "Potential grid source", ("generate", "read")))
        generate = project.get("grid", "source") != "read"
        if generate:
            values.append(f("grid", "processes", "PES processes"))
        values += [f("quadrature", key, key, ("True", "False") if key == "delta_symmetry" else ()) for key in SYSTEMS[project.system].quadrature]
        return values + [
            f("grid", "directory", "Potential grid directory", path=True, directory=True),
            *([f("grid", "save", "Save generated grid", ("True", "False"))] if generate else []),
        ]
    if step == 4:
        values = [
            f("energy", "kind", "Energy type", ("collision", "total")),
            f("energy", "unit", "Energy unit", ("cm-1", "au", "eV", "Hz", "kHz", "MHz", "GHz")),
            f("energy", "source", "Energy source", ("values", "python", "file")),
        ]
        if project.get("energy", "source") == "values":
            values += [f("energy", "values", "Energy values")]
        if project.get("energy", "source") == "file":
            values += [f("energy", "file", "One-column energy file", path=True)]
        if project.get("energy", "kind") == "collision":
            values += [f("energy", "reference", "Entrance reference", ("lowest", "selected"))]
        return values + [
            f("propagation", "boundary", "Boundary", ("adiabatic", "capture")),
            f("propagation", "device", "Device", ("auto", "cpu", "gpu")),
            f("propagation", "memory_mb", "Transient memory budget (MiB)"),
        ]
    return []
