"""Persistence and energy contracts that must survive UI editing."""

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pyticc_ui.cache import fingerprint, load_grid, save_grid
from pyticc_ui.config import Project, load_project, save_project
from pyticc_ui.energy import generate_values, total_energies
from pyticc_ui.monomers import atomic_masses, prepare_monomer
from pyticc_ui.pipeline import build_system
from pyticc_ui.providers import PotentialBundle, load_potential, monomer_potential
from pyticc_ui.schema import SYSTEMS, default_project, fields


def test_ui_roundtrip_and_existing_input(project, tmp_path):
    project.sections["energy"].update(source="python", code="energies = np.r_[np.geomspace(1e-4, 1, 20), [2, 4]]")
    path = tmp_path / "project with spaces.toml"
    save_project(project, path)
    assert load_project(path).to_dict() == project.to_dict()
    imported = load_project(Path(__file__).resolve().parents[2] / "example/H2HF/input.toml")
    assert imported.system == "AB+CD"
    assert imported.path(imported.get("pes", "directory")).is_dir()
    assert imported.get("channels", "K_cut") == "None"
    assert generate_values(imported).tolist() == [100, 300, 500]


def test_supported_systems_match_core():
    from pyticc import ScatteringType

    assert set(SYSTEMS) - {"hyperfine"} == {system.value for system in ScatteringType}


@pytest.mark.parametrize(
    "orbital,spin,retained,maximum",
    [(2, 1, "(1, 3, 5)", "5"), (4, 1, "(3, 5, 7)", "7"), (0, 0, "(0, 2, 4)", "4"), (2, 1, "(1, 5)", ""), (2, 1, "(3, 5)", "")],
)
def test_legacy_rotational_selections_are_loaded_without_adding_states(tmp_path, orbital, spin, retained, maximum):
    data = default_project("A+BC_fine_structure", tmp_path).to_dict()
    values = data["monomer_Y"]
    values.pop("two_jmax")
    values.update(two_j_values=retained, two_lambda_abs=str(orbital), two_S=str(spin))
    project = Project.from_dict(data)
    assert project.get("monomer_Y", "two_jmax") == maximum
    assert project.get("monomer_Y", "two_j_values") == ("" if maximum else retained)
    controls = fields(project, 1, "Y")
    assert any(field.key == "two_jmax" for field in controls)
    assert not any(field.key == "two_j_values" for field in controls)
    path = tmp_path / "upgraded.toml"
    save_project(project, path)
    assert load_project(path).to_dict() == project.to_dict()
    project.set("monomer_Y", "two_jmax", "7")
    assert project.get("monomer_Y", "two_j_values") == ""


def test_automatic_masses_and_potentials_allow_explicit_overrides(project):
    from pyticc.constants import AMU2AU
    from pyticc.system import element_masses_au

    bundle = load_potential(project)
    for side, elements in (("X", ("H", "H")), ("Y", ("H", "F"))):
        project.sections[f"monomer_{side}"].update(masses_amu="", potential="")
        np.testing.assert_array_equal(atomic_masses(project, side), element_masses_au(*elements))
        assert monomer_potential(project, bundle, side) is getattr(bundle.potential, f"monomer_{side}")
    project.set("monomer_Y", "masses_amu", "[2.0, 19.0]")
    np.testing.assert_array_equal(atomic_masses(project, "Y"), np.array([2.0, 19.0]) * AMU2AU)
    project.set("monomer_Y", "potential", "pes.monomer_X")
    assert monomer_potential(project, bundle, "Y") is bundle.potential.monomer_X
    project.set("monomer_Y", "potential", "")
    with pytest.raises(ValueError, match="does not provide an isolated-molecule potential"):
        monomer_potential(project, PotentialBundle({"potential": object()}), "Y")
    bundle.close()


@pytest.mark.parametrize("value,message", [("", "n_dvr is required"), ("oops", "n_dvr: Invalid parameter value 'oops'")])
def test_monomer_input_errors_identify_the_species_and_field(project, value, message):
    bundle = load_potential(project)
    try:
        project.set("monomer_Y", "n_dvr", value)
        with pytest.raises(ValueError, match=f"Monomer Y .*HF.*{message}"):
            prepare_monomer(project, bundle, "Y")
    finally:
        bundle.close()


def test_automatic_energy_references_and_unlimited_cutoffs_keep_explicit_overrides(project):
    bundle = load_potential(project)
    try:
        for side in ("X", "Y"):
            project.set(f"monomer_{side}", "energy_zero", "")
        prepared = {side: prepare_monomer(project, bundle, side) for side in ("X", "Y")}
        monomers = {side: value[0] for side, value in prepared.items()}
        masses = {side: value[1] for side, value in prepared.items()}
        for monomer in monomers.values():
            assert monomer.energy_zero == monomer.rovib.E_vj[0, 0]
            assert monomer.Eint[0, 0] == 0.0
        project.sections["channels"].update(E_X_cut="", E_Y_cut="", K_cut="")
        unlimited = build_system(project, monomers, masses, bundle.potential)
        project.sections["channels"].update(E_X_cut="inf", E_Y_cut="Unlimited", K_cut="None")
        explicit = build_system(project, monomers, masses, bundle.potential)
        np.testing.assert_array_equal(explicit.basis.E_int, unlimited.basis.E_int)
        assert explicit.n_channel == unlimited.n_channel > 1
        project.sections["channels"].update(E_X_cut="0", E_Y_cut="0")
        ground_only = build_system(project, monomers, masses, bundle.potential)
        assert ground_only.n_channel == 1
        np.testing.assert_array_equal(ground_only.basis.E_int, [0.0])
        project.set("monomer_Y", "energy_zero", "0")
        native, _ = prepare_monomer(project, bundle, "Y")
        assert native.energy_zero == 0.0
        np.testing.assert_array_equal(native.Eint, monomers["Y"].rovib.E_vj)
    finally:
        bundle.close()


def test_real_python_statements_and_applied_values(project, tmp_path):
    code = "parts = []\nfor start in (1, 10):\n    parts.append(np.arange(start, start + 3))\nenergies = np.concatenate(parts)"
    project.sections["energy"].update(source="python", code=code, kind="collision", unit="au")
    generated = generate_values(project)
    assert generated.tolist() == [1, 2, 3, 10, 11, 12]
    frozen = tmp_path / "energies.npy"
    np.save(frozen, [42.0, 43.0])
    project.sections["energy"].update(frozen_file=str(frozen), frozen_code_hash=hashlib.sha256(code.encode()).hexdigest())
    values, energies = total_energies(project, reference=0.125)
    np.testing.assert_array_equal(values, [42, 43])
    np.testing.assert_array_equal(energies, [42.125, 43.125])
    frozen.unlink()
    with pytest.raises(ValueError, match="missing"):
        generate_values(project)
    project.set("energy", "code", "np.arange(3.)")
    assert generate_values(project).tolist() == [0, 1, 2]


@pytest.mark.parametrize("code", ["np.zeros((2, 3))", "np.array([np.nan])", "np.array([])", "np.array([-1])"])
def test_invalid_energy_arrays_are_rejected(project, code):
    project.sections["energy"].update(source="python", kind="collision", code=code)
    with pytest.raises(ValueError):
        generate_values(project)


def test_real_grid_roundtrip_and_fingerprint(project, tmp_path):
    import pyticc as ticc
    from pyticc.matrix.interaction.diabatic_atom_diatom import DiabaticVGridBF

    project.set("pes", "data_files", "")
    bundle = load_potential(project)
    prepared = {side: prepare_monomer(project, bundle, side) for side in ("X", "Y")}
    system = build_system(
        project, {side: value[0] for side, value in prepared.items()}, {side: value[1] for side, value in prepared.items()}, bundle.potential
    )
    grid = ticc.prepare_potential(system, (3.0, 3.4), (0.1,), n_theta_X=3, n_theta_Y=3, n_phi=3)
    key = fingerprint(project)
    project.sections["grid"].update(source="read", save="False", processes="4", directory=str(tmp_path / "other-cache"))
    assert fingerprint(project) == key
    for index, values in enumerate(
        (grid.values, grid.values.astype(complex) * (1 + 0.1j), DiabaticVGridBF((grid.values, grid.values * 2), grid.values * 0.2))
    ):
        original = replace(grid, values=values)
        generation = save_grid(original, tmp_path / str(index), key)
        restored = load_grid(generation, key)
        np.testing.assert_array_equal(restored.radial_points, grid.radial_points)
        if isinstance(values, DiabaticVGridBF):
            np.testing.assert_array_equal(restored.values.diagonal[1], values.diagonal[1])
            np.testing.assert_array_equal(restored.values.coupling, values.coupling)
        else:
            np.testing.assert_array_equal(restored.values, values)
        with pytest.raises(ValueError, match="incompatible"):
            load_grid(generation, "wrong-key")
    project.set("quadrature", "n_phi", "5")
    assert fingerprint(project) != key
    bundle.close()
