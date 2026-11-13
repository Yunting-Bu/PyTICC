from copy import deepcopy

import numpy as np
import pytest

import pyticc as ticc
from pyticc.input.fine_structure_atom_atom import build_system as atoms
from pyticc.input.fine_structure_diatom_diatom import build_system as diatoms


@pytest.mark.parametrize("legacy", [False, True])
def test_atomic_toml_accepts_canonical_and_legacy_dd_coefficients(tmp_path, legacy):
    atom = {"two_L": 0, "two_S": 1, "atom_parity": 1, "two_j_levels": [1], "level_energies": [0.0]}
    key = "magnetic_dipole_coefficient" if legacy else "dd_ele_ele_coeff"
    config = {
        "two_J": 0,
        "system_parity": 1,
        "reduced_mass_amu": 2.0,
        "channels": {},
        "fine_structure": {"atom_X": atom, "atom_Y": deepcopy(atom)},
        key: 0.001,
    }
    pes = ticc.SpinResolvedAtomAtomPES(lambda R: np.zeros((2, 1, 1)), (0, 2), ticc.atom_atom_orbital_states(0, 0))
    problem = atoms(config, tmp_path, pes)
    assert problem.dd_ele_ele_coeff == problem.magnetic_dipole_coefficient == 0.001


@pytest.mark.parametrize("legacy", [False, True])
def test_diatom_toml_accepts_canonical_and_legacy_dd_coefficients(tmp_path, legacy):
    molecule = {"two_lambda_abs": 0, "two_S": 1, "two_j_values": [1], "constants": {"unit": "cm-1", "B": 1.0}}
    basis = {"r": [1.0, 3.0], "n_dvr": 6, "n_podvr": 1, "vmax": 0}
    key = "magnetic_dipole_coefficient_au_bohr3" if legacy else "dd_ele_ele_coeff_au_bohr3"
    config = {
        "diatom_X": ["H", "F"],
        "diatom_Y": ["H", "F"],
        "two_J": 0,
        "system_parity": 1,
        "basis_X": basis,
        "basis_Y": deepcopy(basis),
        "channels": {"E_X_cut_cm": 1000.0, "E_Y_cut_cm": 1000.0, "K_cut": "none"},
        "fine_structure": {
            "diatom_X": molecule,
            "diatom_Y": deepcopy(molecule),
            "pes": {"two_total_spins": [0, 2], "orbital_states": [{"two_lambda_X": 0, "two_lambda_Y": 0}]},
            key: 0.001,
        },
    }
    pes = ticc.SpinResolvedDiatomDiatomPES(
        lambda R, q: np.zeros((q.shape[1], 2, 1, 1)),
        monomer_X=lambda r: 0.1 * (r - 1.5) ** 2,
        monomer_Y=lambda r: 0.1 * (r - 1.5) ** 2,
    )
    problem = diatoms(config, tmp_path, pes)
    assert problem.dd_ele_ele_coeff == problem.magnetic_dipole_coefficient == 0.001
