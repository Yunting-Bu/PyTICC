"""Compare the zero-field and field-free Ar + HF matrices for J = 0 and 1."""

from contextlib import closing
from pathlib import Path

import numpy as np

import pyticc as ticc
from pyticc.basis.podvr import build_VibPODVR

ROOT = Path(__file__).resolve().parents[2]
ENERGIES = np.array([100.0, 300.0])
PROP = ticc.Propagation(device="cpu", inelastic_boundary="adiabatic")


def compare(pes: ticc.PESWrapper) -> list[tuple]:
    """Use identical v=0 PODVR functions and B j(j+1) thresholds in both solvers."""
    m_Ar, m_H, m_F = ticc.element_masses_au("Ar", "H", "F")
    mass = ticc.reduced_mass(m_Ar, m_H + m_F)
    vib = build_VibPODVR(ticc.build_SineDVR(1.5, 4.5, 100, ticc.reduced_mass(m_H, m_F), pes.monomer_Y), 5, vmax=0)
    constants = ticc.FSConstants.from_unit("cm-1", B=20.559)
    j = np.arange(4)
    levels = vib.energies[:, None] + constants.B * j * (j + 1)
    waves = np.repeat(vib.wavefunctions[:, :, None], len(j), axis=2)
    HF_free = ticc.DiatomBasis(ticc.RovibBasis(vib.grids, levels, waves), float(vib.energies[0]))
    HF = ticc.build_spin_monomer(ticc.build_diatom_fs_basis(vib, (0, 2, 4, 6), 0, 0, constants))
    HF_field = ticc.build_DiatomFSElectricBasis(HF, None, electric_strength=0.0)
    Ar = ticc.prepare_atom()
    zero = ticc.build_ScattSystem(Ar, HF_field, two_M=0, lmax=4, potential=pes, reduced_mass=mass)
    radial = ((4.5, 6.5, 8.0, 12.0), (0.0025, 0.004, 0.005))
    grid = ticc.prepare_potential(zero, *radial, n_theta=24)
    result = ticc.solve(zero, ENERGIES * ticc.CM2AU, grid, PROP)
    tr = ticc.build_electric_transform(Ar, HF, zero.basis)
    rows = []
    free_grid = None
    for J, P in ((0, 1), (1, -1), (1, 1)):
        free = ticc.build_ScattSystem(Ar, HF_free, Jtot=J, system_parity=P, potential=pes, reduced_mass=mass)
        if free_grid is None:
            free_grid = ticc.prepare_potential(free, *radial, n_theta=24)
        ref = ticc.solve(free, ENERGIES * ticc.CM2AU, free_grid, PROP)
        rows.extend(compare_block(J, P, tr, ref, result, constants.B))
    return rows


def compare_block(
    J: int, P: int, tr: ticc.ElectricTransformBasis, ref: ticc.ScatteringResult, result: ticc.ScatteringResult, B: float,
) -> list[tuple]:
    """Project both open-channel matrices onto the same (j, L) basis."""
    u, t = tr.U, tr.Tt
    rows = []
    # Align BF rows by (j,K), then project both S matrices onto (j,L).
    bf = {(c.a.two_fXY // 2, c.two_K // 2): i for i, c in enumerate(tr.bf) if (c.two_J, c.parity) == (2 * J, P)}
    order = [bf[c.mis_Y.j, c.K] for c in ref.basis]
    cols = [i for i, c in enumerate(tr.coupled) if (c.two_J, c.parity) == (2 * J, P)]
    labels = [(tr.coupled[i].a.two_fXY // 2, tr.coupled[i].l) for i in cols]
    assert len(order) == len(bf) == len(set(labels)) == len(cols)
    rotation = t[np.ix_(order, cols)].T @ ref.asymptotic_transform
    for k, E in enumerate(ENERGIES):
        opened = ref.open_channel_indices[k]
        idx = [i for i, (rot, _) in enumerate(labels) if B * rot * (rot + 1) < E * ticc.CM2AU]
        assert len(idx) == len(opened) > 0
        q = u[np.ix_(np.array(cols)[idx], result.open_channel_indices[k])]
        r = rotation[np.ix_(idx, opened)]
        for mat in (q, r):
            np.testing.assert_allclose(mat @ mat.T, np.eye(len(idx)), atol=1e-12, rtol=0)
        a = q @ result.Smat[k] @ q.T
        b = r @ ref.Smat[k] @ r.T
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)
        for i, j_in in np.ndindex(a.shape):
            x, y = a[i, j_in], b[i, j_in]
            rows.append((E, J, P, *labels[idx[j_in]], *labels[idx[i]], x.real, x.imag, y.real, y.imag, abs(x - y)))
    return rows


def test_arhf_zero_field_matches_field_free() -> None:
    """Check the projected amplitudes against the independent solver and stored data."""
    surface = ROOT / "example/ArHF_electric/pes/pes.toml"
    with closing(ticc.load_fortran_pes(surface)) as pes:
        actual = np.asarray(compare(pes))

    reference = np.loadtxt(ROOT / "tests/data/arhf_zero_field.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(actual[:, :7], reference[:, :7])
    np.testing.assert_allclose(actual[:, 7:11], reference[:, 7:11], atol=1e-7, rtol=0)
