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
        System("A+BC_fine_structure", ("Atom", "FS diatom"), ("A", "BC"), ("n_theta",)),
        System("A+B_fine_structure", ("FS atom", "FS atom"), ("A", "B"), ()),
        System("A+BC_both_fs", ("FS atom", "FS diatom"), ("A", "BC"), ("n_theta",)),
        System("AB+CD_fine_structure", ("FS diatom", "FS diatom"), ("AB", "CD"), ("n_theta_X", "n_theta_Y", "n_phi")),
        System("A+BC_Delves", ("Delves", None), ("A,B,C", ""), ()),
        System("hyperfine", ("HFS diatom", "HFS diatom"), ("AB", "CD"), ("n_theta_X", "n_theta_Y", "n_phi")),
    )
}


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
        if kind == "FS atom"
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
        "two_jmax": "5",
        "two_j_values": "",
        "two_lambda_abs": "2",
        "two_S": "1",
        "reflection_parity": "1",
        "two_L": "2",
        "atom_parity": "1",
        "two_j_levels": "(0, 2, 4)",
        "level_energies": "(0.0, 60.0, 180.0)",
        "level_unit": "cm-1",
        "n_state": "2",
        "response": "response.csv",
        "electric_strength": "0.0",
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
        "nuclear_spins": "(2, 0)",
        "hfs_constants": "hyperfine.csv",
        "two_f_values": "None",
        "nuclear_exchange": "0",
    }
    if kind == "Electric diatom":
        values.update(two_S="0", two_lambda_abs="0", two_jmax="4", constants="")
    if kind == "FS atom":
        values.update(two_S="2", energy_zero="0.0")
    if kind in ("FS diatom", "HFS diatom"):
        values.update(elements="['N', 'O']", r="(1.6, 3.2)")
    if kind == "Triatom":
        values.update(r="((1.2, 2.8), (1.2, 2.8))", n_dvr="(24, 24)", n_podvr="(2, 2)", vmax="(0, 0)")
    if kind == "Delves":
        values["energy_zero"] = "minimum"
    if kind == "Diabatic diatom":
        values["potential"] = "pes.monomer_values"
    return values


def default_project(system: str = "AB+CD", workspace: Path | None = None) -> Project:
    """Supply configuration defaults for imported projects and explicit examples."""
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
            "two_K_cut": "None",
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
        "propagation": {"mode": "inelastic", "device": "auto", "memory_mb": "512.0"},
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
    return Project("", system, workspace, sections)


def _energy_zero_field(section: str, kind: str) -> Field:
    """Explain the existing core reference for each monomer type."""
    reference = {
        "Diatom": "the v=0, j=0 level",
        "Diabatic diatom": "the v=0, j=0 level of the first electronic state",
        "Electric diatom": "the core field-dressed reference",
        "Triatom": "the J=0 ground level",
        "FS atom": "the lowest supplied atomic level",
        "FS diatom": "the lowest retained fine-structure level",
        "HFS diatom": "the fine-structure ground reference, shared across nuclear-spin sectors",
    }[kind]
    unit = "level unit" if kind == "FS atom" else "Hartree"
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


def _fields(project: Project, step: int, side: str) -> list[Field]:
    """Select controls without applying shared input explanations."""
    if not project.system and step != 0:
        return []
    f = Field
    if step == 0:
        values = [
            f("project", "name", "Project"),
            f("project", "system", "System", tuple(SYSTEMS)),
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
        if kind == "Atom":
            return values
        if kind == "FS atom":
            return (
                values
                + [
                    f(section, key, label)
                    for key, label in (
                        ("two_L", "2L"),
                        ("two_S", "2S"),
                        ("atom_parity", "Atomic parity"),
                        ("two_j_levels", "Retained 2j levels"),
                        ("level_energies", "Experimental level energies"),
                        ("level_unit", "Level energy unit"),
                    )
                ]
                + [_energy_zero_field(section, kind)]
            )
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
        elif kind in ("FS diatom", "HFS diatom", "Electric diatom"):
            legacy = project.get(section, "two_j_values") if not project.get(section, "two_jmax").strip() else ""
            hint = (
                f"Saved explicit 2j selection: {legacy}. Set two_jmax to replace it with a continuous range."
                if legacy
                else "All allowed j up to this cutoff are included automatically. 2j increments by 2."
            )
            values += [f(section, "two_jmax", "two_jmax (maximum 2j)", hint=hint)]
            values += [f(section, key, key) for key in ("two_lambda_abs", "two_S")]
            values += [
                f(
                    section,
                    "reflection_parity",
                    "reflection_parity",
                    placeholder="+1 (Sigma+)",
                    hint="Blank: +1. Used for Sigma (two_lambda_abs = 0): +1 for Sigma+, -1 for Sigma-. Ignored for NO (Pi) and Delta states.",
                )
            ]
            values += [f(section, "constants", "FS constants (CSV / dict)", path=True)]
            if kind == "HFS diatom":
                values += [f(section, key, key) for key in ("nuclear_spins", "two_f_values", "nuclear_exchange")]
                values += [f(section, "hfs_constants", "Hyperfine constants CSV", path=True)]
        else:
            values += [f(section, "jmax", "jmax")]
            if kind == "Diabatic diatom":
                values += [f(section, "n_state", "Electronic state count")]
        if kind == "Electric diatom":
            values += [f(section, "response", "Electric-response CSV", path=True), f(section, "electric_strength", "Electric field (au)")]
        return values + [_energy_zero_field(section, kind), f(section, "extra", "Additional API keyword arguments")]
    if step == 2:
        values = [
            f("channels", "J", "Total J (integer or half-integer)"),
            f("channels", "system_parity", "System parity", ("1", "-1")),
        ]
        for side in ("X", "Y"):
            if side == "X" and (SYSTEMS[project.system].kinds[0] == "Atom" or project.system == "A+BC_Delves"):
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
        keys = ["K_cut", "vmin_X", "vmin_Y", "exchange_parity_X", "exchange_parity_Y"]
        if project.system == "hyperfine":
            keys = ["two_K_cut", "molecule_exchange", "reduced_mass_amu"]
        elif project.system == "A+BC_electric":
            values = [value for value in values if value.key == "E_Y_cut"]
            keys = ["M", "lmax"]
        elif project.system == "A+BC_Delves":
            keys += ["jmax"]
        else:
            choices = ("exact",) if project.system == "A+BC_diabatic" else ("exact", "cs", "nncc")
            values += [f("channels", "approx", "Approximation", choices)]
            if project.get("channels", "approx") == "nncc":
                keys += ["K_delta"]
            if project.system.startswith("AB+CD"):
                keys += ["molecule_exchange"]
            if "fine_structure" in project.system or "both_fs" in project.system:
                keys = [key for key in keys if not key.startswith(("vmin", "exchange_parity"))]
                keys += ["magnetic_dipole_coefficient"]
        if project.system not in ("hyperfine", "A+BC_Delves"):
            keys += ["reduced_mass_amu"]
        values += [
            f(
                "channels",
                key,
                key,
                placeholder="All allowed K" if key in ("K_cut", "two_K_cut") else "",
                hint=(
                    f"Blank: keep every angular-momentum-allowed K. Enter an integer maximum {'2K' if key == 'two_K_cut' else 'K'} to limit it."
                    if key in ("K_cut", "two_K_cut")
                    else ""
                ),
            )
            for key in keys
        ]
        return values + [f("channels", "extra", "Additional system keyword arguments")]
    if step == 3:
        values = [f("grid", "boundaries", "Radial boundaries (bohr)"), f("grid", "half_steps", "Radial half-steps (bohr)")]
        if project.system == "A+BC_Delves":
            return values
        values += [f("grid", "source", "Potential grid source", ("generate", "read")), f("grid", "processes", "PES processes")]
        values += [f("quadrature", key, key, ("True", "False") if key == "delta_symmetry" else ()) for key in SYSTEMS[project.system].quadrature]
        return values + [
            f("grid", "directory", "Potential grid directory", path=True, directory=True),
            f("grid", "save", "Save generated grid", ("True", "False")),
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
            f("propagation", "mode", "Boundary", ("inelastic", "capture")),
            f("propagation", "inelastic_boundary", "Inelastic boundary", ("auto", "diagonal", "adiabatic")),
            f("propagation", "device", "Device", ("auto", "cpu", "gpu")),
            f("propagation", "memory_mb", "Transient memory budget (MiB)"),
        ]
    return []
