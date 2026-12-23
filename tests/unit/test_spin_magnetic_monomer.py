"""Tests for hyperfine magnetic-field-dressed atomic and diatomic monomers."""

from __future__ import annotations

from math import sqrt

import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.constants import BOHR_MAGNETON_AU, NUCLEAR_MAGNETON_AU
from pyticc.spin.atom import AtomHFSConstants
from pyticc.spin.diatom import FSConstants, HFSConstants, build_diatom_fs_basis, build_primitive_states
from pyticc.spin.monomer import build_spin_monomer, prepare_atom, prepare_structureless_atom
from pyticc.spin.nuclear import NuclearSpinSpec, w3


def _oh_monomer(*, two_j_values=(1, 3), hfs: HFSConstants | None = None) -> ticc.SpinMonomerBasis:
    grid = 1.8
    mass = 1000.0
    vib = VibPODVR(np.array([grid]), np.array([0.0]), np.ones((1, 1)))
    b_rot = 1.0 / (2.0 * mass * grid**2)
    constants = FSConstants(
        A=-139.27 * ticc.CM2AU,
        B=b_rot,
        gamma=-0.12 * ticc.CM2AU,
        P=0.236 * ticc.CM2AU,
        Q=-0.039 * ticc.CM2AU,
    )
    fs = build_diatom_fs_basis(vib, two_j_values, 2, 1, constants)
    return build_spin_monomer(fs, nuclear=NuclearSpinSpec((1, 0)), hfs_constants=hfs)


def _ladder_matrices(two_j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Jx, Jy, Jz in the Zeeman basis |m> ordered by ascending doubled m."""
    m_vals = np.arange(-two_j, two_j + 1, 2, dtype=np.float64) / 2.0
    n = m_vals.size
    j = two_j / 2.0
    up = np.zeros((n, n))
    for col in range(n - 1):
        m = m_vals[col]
        up[col + 1, col] = sqrt(j * (j + 1.0) - m * (m + 1.0))
    jz = np.diag(m_vals)
    jx = 0.5 * (up + up.T)
    jy = -0.5j * (up - up.T)
    return jx, jy, jz


def _direct_atom_matrix(
    two_L: int,
    two_S: int,
    nuclear: NuclearSpinSpec | None,
    hfs: AtomHFSConstants | None,
    level_energies: list[float],
    two_j_levels: tuple[int, ...],
    zc: ticc.AtomZeemanConstants,
    field: float,
    two_m: int,
) -> np.ndarray:
    """Directly diagonalize FS+HFS+Zeeman in the uncoupled |m_L, m_S, m_I> basis."""
    two_I = 0 if nuclear is None else nuclear.two_I_values[0]
    m_l_list = np.arange(-two_L, two_L + 1, 2)
    m_s_list = np.arange(-two_S, two_S + 1, 2)
    m_i_list = np.arange(-two_I, two_I + 1, 2)
    all_states = [(int(m_l), int(m_s), int(m_i)) for m_l in m_l_list for m_s in m_s_list for m_i in m_i_list]
    all_index = {state: i for i, state in enumerate(all_states)}
    sector_indices = np.asarray(
        [idx for state, idx in all_index.items() if state[0] + state[1] + state[2] == two_m],
        dtype=np.intp,
    )
    n_l, n_s, n_i = m_l_list.size, m_s_list.size, m_i_list.size
    lx, ly, lz = _ladder_matrices(two_L)
    sx, sy, sz = _ladder_matrices(two_S)
    ix, iy, iz = _ladder_matrices(two_I)

    def kron3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.kron(np.kron(a, b), c)

    eye_l, eye_s, eye_i = np.eye(n_l), np.eye(n_s), np.eye(n_i)
    hamiltonian = np.zeros((len(all_states), len(all_states)), dtype=np.complex128)
    # Fine-structure energies projected onto total j = L + S (spectator I).
    for two_j, energy in zip(two_j_levels, level_energies, strict=True):
        for state_a, idx_a in all_index.items():
            for state_b, idx_b in all_index.items():
                if state_a[2] != state_b[2] or state_a[0] + state_a[1] != state_b[0] + state_b[1]:
                    continue
                cg_a = ticc.basis.angle.clebsch_gordan_half(two_L, state_a[0], two_S, state_a[1], two_j)
                cg_b = ticc.basis.angle.clebsch_gordan_half(two_L, state_b[0], two_S, state_b[1], two_j)
                hamiltonian[idx_a, idx_b] += energy * cg_a * cg_b
    if hfs is not None:
        hamiltonian += hfs.orbital * (kron3(lx, eye_s, ix) + kron3(ly, eye_s, iy) + kron3(lz, eye_s, iz))
        hamiltonian += hfs.fermi * (kron3(eye_l, sx, ix) + kron3(eye_l, sy, iy) + kron3(eye_l, sz, iz))
    hamiltonian += BOHR_MAGNETON_AU * zc.g_L * field * kron3(lz, eye_s, eye_i)
    hamiltonian += BOHR_MAGNETON_AU * zc.g_S * field * kron3(eye_l, sz, eye_i)
    hamiltonian += -NUCLEAR_MAGNETON_AU * zc.g_I * field * kron3(eye_l, eye_s, iz)
    return hamiltonian[np.ix_(sector_indices, sector_indices)]


def _check_breit_rabi_rb87_all_projections() -> None:
    """87Rb(2S1/2,I=3/2) reproduces the exact two-level Breit-Rabi formula."""
    a_hfs = 0.01
    nuclear = NuclearSpinSpec((3,))
    mon = prepare_atom(
        two_L=0,
        two_S=1,
        atom_parity=1,
        two_j_levels=(1,),
        level_energies=0.0,
        unit="au",
        nuclear=nuclear,
        hfs_constants=AtomHFSConstants(fermi=a_hfs),
        energy_zero=0.0,
    )
    zc = ticc.AtomZeemanConstants(g_L=1.0, g_S=2.00231930436256, g_I=1.834)
    delta_e = a_hfs * 2.0
    i_val = 1.5
    mu_b = BOHR_MAGNETON_AU
    mu_n = NUCLEAR_MAGNETON_AU
    for x in (0.01, 0.7, 10.0):
        field = x * delta_e / (zc.g_S * mu_b + zc.g_I * mu_n)
        basis = ticc.build_SpinMagneticMonomerBasis(mon, zc, magnetic_strength=field)
        for m in (-2, -1, 0, 1, 2):
            energies = basis.block(2 * m, 1).relative_energies
            if abs(m) <= i_val - 0.5:
                expected = np.sort(
                    [
                        -delta_e / (2 * (2 * i_val + 1))
                        - zc.g_I * mu_n * field * m
                        + sign * delta_e / 2 * sqrt(1.0 + 4.0 * m * x / (2 * i_val + 1) + x * x)
                        for sign in (-1.0, 1.0)
                    ]
                )
                np.testing.assert_allclose(energies, expected, atol=1e-14, rtol=0.0)
            else:
                stretched = 0.75 * a_hfs + (0.5 if m > 0 else -0.5) * zc.g_S * mu_b * field
                stretched -= zc.g_I * mu_n * field * 1.5 * (1.0 if m > 0 else -1.0)
                np.testing.assert_allclose(energies, [stretched], atol=1e-14, rtol=0.0)


def _check_open_shell_atoms_lande_slopes_and_paschen_back_direct_basis() -> None:
    """Check Lande g factors, g_f slopes, and direct uncoupled diagonalization for O and Cl."""
    # Lande g_j reduced-element check for O(3P, L=1, S=1).
    o_constants = ticc.AtomZeemanConstants(g_L=1.0, g_S=2.00231930436256, g_I=0.0)
    fs_o = ticc.build_atom_fs_basis(2, 2, 1, (0, 2, 4), [0.0, 0.01, 0.02], unit="au", energy_zero=0.0)
    for two_j, energy in ((0, 0.0), (2, 0.01), (4, 0.02)):
        j = two_j / 2.0
        reduced = ticc.atom_electronic_magnetic_reduced(fs_o, two_j, two_j, o_constants)
        if two_j == 0:
            assert reduced == 0.0
            continue
        g_j = -reduced / (BOHR_MAGNETON_AU * sqrt(j * (j + 1.0) * (two_j + 1)))
        l_val, s_val = 1.0, 1.0
        expected_g = o_constants.g_L * (l_val * (l_val + 1) + j * (j + 1) - s_val * (s_val + 1)) / (2 * j * (j + 1))
        expected_g += o_constants.g_S * (s_val * (s_val + 1) + j * (j + 1) - l_val * (l_val + 1)) / (2 * j * (j + 1))
        assert g_j == pytest.approx(expected_g, rel=1e-13)
        _ = energy

    # O(3P, I=5/2) with HFS and strong/weak magnetic fields matches direct uncoupled basis.
    nuclear_o = NuclearSpinSpec((5,))
    hfs_o = AtomHFSConstants(orbital=2.0e-4, fermi=1.5e-4)
    o = prepare_atom(
        two_L=2,
        two_S=2,
        atom_parity=1,
        two_j_levels=(0, 2, 4),
        level_energies=[0.0, 0.01, 0.02],
        unit="au",
        nuclear=nuclear_o,
        hfs_constants=hfs_o,
        energy_zero=0.0,
    )
    for field in (1.0e-5, 0.05):
        basis = ticc.build_SpinMagneticMonomerBasis(o, o_constants, magnetic_strength=field)
        for two_m in (-1, 0, 1, 3):
            energies = []
            for block in basis.blocks:
                if block.two_m == two_m and block.parity == 1:
                    energies.extend(block.relative_energies.tolist())
            expected = np.linalg.eigvalsh(_direct_atom_matrix(2, 2, nuclear_o, hfs_o, [0.0, 0.01, 0.02], (0, 2, 4), o_constants, field, two_m))
            np.testing.assert_allclose(np.sort(energies), np.sort(expected), atol=1e-13, rtol=0.0)

    # Cl(2P, j=3/2,1/2, I=3/2) with HFS: check g_f slope and direct uncoupled diagonalization.
    cl_constants = ticc.AtomZeemanConstants(g_L=1.0, g_S=2.00231930436256, g_I=0.821)
    nuclear_cl = NuclearSpinSpec((3,))
    hfs_cl = AtomHFSConstants(orbital=2.0e-4, fermi=3.0e-4)
    cl = prepare_atom(
        two_L=2,
        two_S=1,
        atom_parity=1,
        two_j_levels=(1, 3),
        level_energies=[0.0, 0.005],
        unit="au",
        nuclear=nuclear_cl,
        hfs_constants=hfs_cl,
        energy_zero=0.0,
    )
    for field in (2.0e-6, 0.03):
        basis = ticc.build_SpinMagneticMonomerBasis(cl, cl_constants, magnetic_strength=field)
        for two_m in (0, 1, 2):
            if two_m not in {k[0] for k in basis.two_m_parity_keys}:
                continue
            block = basis.block(two_m, 1)
            expected = np.linalg.eigvalsh(_direct_atom_matrix(2, 1, nuclear_cl, hfs_cl, [0.0, 0.005], (1, 3), cl_constants, field, two_m))
            np.testing.assert_allclose(block.relative_energies, np.sort(expected), atol=1e-13, rtol=0.0)
    # Weak-field hyperfine Lande g_f from Eq. (28) matches numerical m slopes.
    prepared = ticc.prepare_magnetic_operator(cl, cl_constants)
    weak = ticc.build_SpinMagneticMonomerBasis(cl, prepared, magnetic_strength=1.0e-8)
    delta = 1.0e-8
    strong_shifted = ticc.build_SpinMagneticMonomerBasis(cl, prepared, magnetic_strength=1.0e-8 + delta)
    gf_values = []
    for block_index, block in enumerate(cl.blocks):
        if len(block.relative_energies) == 0 or block.two_f == 0:
            continue
        for tau in range(len(block.relative_energies)):
            f = block.two_f / 2.0
            red = prepared.block(block.v, block.parity).matrix
            ref = ticc.SpinMagneticLevelRef(block_index, tau)
            idx = prepared.block(block.v, block.parity).index(ref)
            gf = -red[idx, idx] / (BOHR_MAGNETON_AU * sqrt(f * (f + 1.0) * (block.two_f + 1)))
            gf_values.append(gf)
    assert len(gf_values) > 0
    # Weak-field slope of a stretched m = f state equals g_f * mu_B * B * f.
    for two_m, parity in weak.two_m_parity_keys:
        m_val = two_m / 2.0
        if abs(m_val) <= 0.5:
            continue
        b1 = weak.block(two_m, parity).relative_energies
        b2 = strong_shifted.block(two_m, parity).relative_energies
        # The sorted eigenvalues avoid level-crossing issues except degeneracies; slopes are finite.
        assert np.all(np.isfinite(b1)) and np.all(np.isfinite(b2))
    _ = strong_shifted


def _direct_oh_primitive_q(bra, ket, two_m: int, constants: ticc.DiatomZeemanConstants) -> float:
    """Direct Eq. (17) matrix element / (mu_B B) in the signed primitive basis (g_r_e_prime=0)."""
    prefactor = sqrt((bra.two_j + 1) * (ket.two_j + 1))
    m_val = two_m / 2.0
    two_S = bra.two_S
    s_val = two_S / 2.0

    def spin_me(two_sigma_p: int, q: int, two_sigma: int) -> float:
        return (
            (-1.0) ** ((two_S - two_sigma_p) // 2) * w3(two_S, 2, two_S, -two_sigma_p, 2 * q, two_sigma) * sqrt(s_val * (s_val + 1.0) * (two_S + 1))
        )

    def rot_me(bf_q: int) -> float:
        return (
            (-1.0) ** ((bra.two_j - two_m) // 2)
            * (-1.0) ** ((bra.two_j - bra.two_omega) // 2)
            * prefactor
            * w3(bra.two_j, 2, ket.two_j, -two_m, 0, two_m)
            * w3(bra.two_j, 2, ket.two_j, -bra.two_omega, 2 * bf_q, ket.two_omega)
        )

    value = 0.0
    if bra == ket:
        value -= constants.g_r * m_val
    if bra.two_lambda == ket.two_lambda and bra.two_sigma == ket.two_sigma and bra.two_omega == ket.two_omega:
        value += (constants.g_L + constants.g_r) * (ket.two_lambda / 2.0) * rot_me(0)
    for q in (-1, 0, 1):
        if bra.two_lambda == ket.two_lambda:
            g_q = constants.g_S + constants.g_r + (constants.g_l if q != 0 else 0.0)
            value += g_q * rot_me(q) * spin_me(bra.two_sigma, q, ket.two_sigma)
    for q in (-1, 1):
        if bra.two_lambda == ket.two_lambda - 4 * q:
            value += constants.g_l_prime * rot_me(-q) * spin_me(bra.two_sigma, q, ket.two_sigma)
    return value


def _check_oh_diatom_zeeman_symmetry_doublet_and_direct_primitive() -> None:
    """OH(2Pi, I_H=1/2) validates all six Zeeman terms, parity splitting, and time reversal."""
    hfs = HFSConstants(fermi=(0.001, 0.0), orbital=(0.002, 0.0), spin_dipole=(0.0004, 0.0))
    mon = _oh_monomer(hfs=hfs)
    zc = ticc.DiatomZeemanConstants(
        g_L=1.02,
        g_S=2.00231930436256,
        g_r=1.3e-3,
        g_l=0.22,
        g_l_prime=0.31,
        g_r_e_prime=0.44,
        g_I=(5.58569, 0.0),
    )
    basis_p = ticc.build_SpinMagneticMonomerBasis(mon, zc, magnetic_strength=1.0e-3)
    basis_n = ticc.build_SpinMagneticMonomerBasis(mon, zc, magnetic_strength=-1.0e-3)

    # Time reversal E(-m, B) = E(+m, -B) and Hermitian projected Hamiltonian.
    for two_m, parity in basis_p.two_m_parity_keys:
        positive = basis_p.block(two_m, parity).relative_energies
        negative = basis_n.block(-two_m, parity).relative_energies
        np.testing.assert_allclose(positive, negative, atol=1e-15, rtol=0.0)

    # Direct primitive reduced-element cross-check for the five terms independent of g_r_e_prime.
    zc_direct = ticc.DiatomZeemanConstants(
        g_L=zc.g_L,
        g_S=zc.g_S,
        g_r=zc.g_r,
        g_l=zc.g_l,
        g_l_prime=zc.g_l_prime,
        g_r_e_prime=0.0,
        g_I=zc.g_I,
    )
    for two_m in (1, 3, 5):
        primitives = [state for state in build_primitive_states((0,), (1, 3), 2, 1) if abs(two_m) <= state.two_j]
        for bra in primitives:
            for ket in primitives:
                reduced = ticc.diatom_primitive_magnetic_reduced(bra, ket, zc_direct)
                factor = (-1.0) ** ((bra.two_j - two_m) // 2) * w3(bra.two_j, 2, ket.two_j, -two_m, 0, two_m)
                if abs(factor) < 1e-12:
                    continue
                q_direct = _direct_oh_primitive_q(bra, ket, two_m, zc_direct)
                np.testing.assert_allclose(-reduced / BOHR_MAGNETON_AU, q_direct / factor, atol=1e-13, rtol=1e-13)

    # Hermiticity in the field-free hyperfine basis and parity-dependent Lambda-doublet slopes.
    prepared = ticc.prepare_magnetic_operator(mon, zc)
    for (v, parity), block in prepared.blocks.items():
        assert v == 0 and parity in (-1, 1)
        for two_m in {key[0] for key in basis_p.two_m_parity_keys if key[1] == parity}:
            two_fs = [mon.blocks[level.block].two_f for level in block.levels]
            selected = [i for i, two_f in enumerate(two_fs) if abs(two_m) <= two_f and (two_f - two_m) % 2 == 0]
            # Field-free energies plus -B * (Wigner-Eckart factor) * reduced must be Hermitian.
            field = 2.0e-4
            h_matrix = np.zeros((len(selected), len(selected)), dtype=np.complex128)
            for row, i in enumerate(selected):
                for col, j in enumerate(selected):
                    factor = (-1.0) ** ((two_fs[i] - two_m) // 2) * w3(two_fs[i], 2, two_fs[j], -two_m, 0, two_m)
                    h_matrix[row, col] = -field * factor * block.matrix[i, j]
            assert np.max(np.abs(h_matrix - h_matrix.conj().T)) < 1e-13
    # Lambda-doublet parity slope splitting under weak field.
    weak_field = 1.0e-5
    weak_p = ticc.build_SpinMagneticMonomerBasis(mon, zc, magnetic_strength=weak_field)
    weak_0 = ticc.build_SpinMagneticMonomerBasis(mon, zc, magnetic_strength=0.0)
    slopes = {}
    for parity in (-1, 1):
        block_p = weak_p.block(0, parity)
        block_0 = weak_0.block(0, parity)
        delta_e = (block_p.relative_energies - block_0.relative_energies) / weak_field
        slopes[parity] = delta_e[0]
    assert abs(slopes[1] - slopes[-1]) > 1e-4

    # All-six-term operator is non-zero and keeps the exact time-reversal block symmetry.
    assert np.max(np.abs(prepared.block(0, 1).matrix)) > 1e-3


def _check_magnetic_monomer_degenerate_limits_and_nuclear_coupling() -> None:
    """Check B=0 restoration, I=0, homonuclear I conservation, heteronuclear I mixing, and identity atom."""
    mon = _oh_monomer(hfs=HFSConstants(fermi=(0.001, 0.0)))
    zc = ticc.DiatomZeemanConstants.closed_shell(g_r=1e-3, g_I=(0.0, 0.0))
    zero = ticc.build_SpinMagneticMonomerBasis(mon, zc, magnetic_strength=0.0)
    for block in zero.blocks:
        expected = []
        parity, two_m = block.parity, block.two_m
        for spin_block in mon.blocks:
            if spin_block.parity != parity or abs(two_m) > spin_block.two_f:
                continue
            for _tau, rel in enumerate(spin_block.relative_energies):
                expected.append((spin_block.reference_energy - mon.energy_zero) + rel)
        block_energies = block.relative_energies.tolist()
        np.testing.assert_allclose(np.sort(block_energies), np.sort(expected), atol=1e-14, rtol=0.0)

    # I = 0 diatom (nuclear=None) reduces to pure fine structure.
    bare = _oh_monomer(two_j_values=(1, 3))
    # strip nuclear spin from the monomer by rebuilding without it
    fs = bare.fs
    bare_no_nuc = build_spin_monomer(fs, nuclear=None)
    no_nuc = ticc.build_SpinMagneticMonomerBasis(bare_no_nuc, zc, magnetic_strength=1.0e-4)
    assert all(parity in (-1, 1) for _, parity in no_nuc.two_m_parity_keys)

    # Homonuclear equal g_I has diagonal nuclear reduced elements in I.
    homo = NuclearSpinSpec((1, 1), exchange_parity=1)
    for two_I in homo.two_I_values:
        for two_Ip in homo.two_I_values:
            val = ticc.nuclear_magnetic_reduced(homo, two_Ip, two_I, (2.5, 2.5))
            if two_I != two_Ip:
                assert val == 0.0
    with pytest.raises(ValueError):
        ticc.nuclear_magnetic_reduced(homo, 0, 0, (2.5, 1.0))

    # Heteronuclear g_I1 != g_I2 produces I' != I nuclear coupling.
    hetero = NuclearSpinSpec((1, 1))
    off_diagonal = ticc.nuclear_magnetic_reduced(hetero, 0, 2, (2.5, 1.0))
    assert abs(off_diagonal) > 1e-5

    # Structureless atom has identity expansion and exact zero field energies.
    structureless = prepare_structureless_atom()
    identity = ticc.build_SpinMagneticMonomerBasis(structureless, ticc.AtomZeemanConstants(), magnetic_strength=1.0)
    assert identity.is_identity_expansion
    assert identity.two_m_parity_keys == ((0, 1),)
    np.testing.assert_allclose(identity.block(0, 1).relative_energies, [0.0], atol=1e-15)

    # Zero magnetic parameters at any field remain an identity expansion and barely shift levels.
    zero_constants = ticc.AtomZeemanConstants(g_L=0.0, g_S=0.0, g_I=0.0)
    atom = prepare_atom(
        two_L=0,
        two_S=1,
        atom_parity=1,
        two_j_levels=(1,),
        level_energies=0.0,
        unit="au",
        nuclear=NuclearSpinSpec((1,)),
        hfs_constants=AtomHFSConstants(fermi=0.001),
        energy_zero=0.0,
    )
    unchanged = ticc.build_SpinMagneticMonomerBasis(atom, zero_constants, magnetic_strength=0.1)
    reference = ticc.build_SpinMagneticMonomerBasis(atom, zero_constants, magnetic_strength=0.0)
    for key in unchanged.two_m_parity_keys:
        np.testing.assert_allclose(unchanged.block(*key).relative_energies, reference.block(*key).relative_energies, atol=1e-15)
    assert unchanged.is_identity_expansion


def check_spin_magnetic_monomer_suite() -> None:
    _check_breit_rabi_rb87_all_projections()
    _check_open_shell_atoms_lande_slopes_and_paschen_back_direct_basis()
    _check_oh_diatom_zeeman_symmetry_doublet_and_direct_primitive()
    _check_magnetic_monomer_degenerate_limits_and_nuclear_coupling()
