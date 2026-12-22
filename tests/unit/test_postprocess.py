"""Comprehensive verification for pyticc.postprocess."""

from __future__ import annotations

import tomllib
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.special import roots_legendre, sph_harm_y
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan

import pyticc as ticc
from pyticc.basis.channel import Channel, ChannelBasis, adapt_molecule_exchange, build_ChannelBasis
from pyticc.basis.delves import DelvesBasis, build_delves_qns
from pyticc.basis.podvr import VibPODVR
from pyticc.basis.rovib import RovibBasis
from pyticc.constants import AU2CM, AU2CM3S, AU2KVCM, AU2M3S, K2AU
from pyticc.match.asymptotic import get_Bmat_BF_to_SF, get_Bmat_spin_BF_to_SF
from pyticc.match.delves import DelvesAsymptoticBasis
from pyticc.match.delves_bessel import get_delves_frame_transform
from pyticc.pes.adiabatic import PESWrapper
from pyticc.result import ReactiveScatteringResult, ScatteringResult
from pyticc.spin import FSConstants, build_diatom_fs_basis, build_spin_channels, build_spin_monomer, prepare_atom_monomer
from pyticc.system import MolInnerState
from tests.unit.test_fs_electric_transform import _anisotropic_scalar_pes, _response

pp = ticc.postprocess


def _cg(two_j1: int, two_m1: int, two_j2: int, two_m2: int, two_j3: int, two_m3: int) -> float:
    return float(
        clebsch_gordan(
            Rational(two_j1, 2),
            Rational(two_j2, 2),
            Rational(two_j3, 2),
            Rational(two_m1, 2),
            Rational(two_m2, 2),
            Rational(two_m3, 2),
        )
    )


def _symmetric_unitary(rng: np.random.Generator, n: int, scale: float = 0.6) -> np.ndarray:
    mat = rng.normal(size=(n, n))
    sym = 0.5 * (mat + mat.T) * scale
    return np.asarray(expm(1.0j * sym), dtype=np.complex128)


def _rotational_diatom(jmax: int, rot_B: float = 0.01) -> ticc.DiatomBasis:
    energies = np.asarray([[rot_B * j * (j + 1) for j in range(jmax + 1)]], dtype=np.float64)
    rovib = RovibBasis(grids=np.array([1.5]), E_vj=energies, WF_vj=np.ones((1, 1, jmax + 1)))
    return ticc.DiatomBasis(rovib=rovib, energy_zero=0.0)


def _direct_sf_dcs_reference(
    blocks: list[ScatteringResult],
    init_state_match,
    final_state_match,
    reduced_mass: float,
    g_i: int,
    energy_idx: int,
    theta: np.ndarray,
    *,
    is_spin: bool = False,
) -> np.ndarray:
    """Independent uncoupled SF Y_{L, m_L} reference for exact field-free DCS."""
    # Enumerate uncoupled asymptotic projections m_X, m_Y (or two_m_X, two_m_Y) and compute |f|^2
    sample = blocks[0]
    energy = float(sample.Etot[energy_idx])

    def channel_info(basis, idx):
        ch = basis[idx]
        if is_spin:
            bx = basis.monomer_X.blocks[ch.block_X]
            by = basis.monomer_Y.blocks[ch.block_Y]
            return (
                (ch.block_X, ch.tau_X, ch.block_Y, ch.tau_Y),
                (bx.two_f, by.two_f),
                ch.two_fXY,
                int(sample.L[idx]),
                float(ch.E_int),
            )
        return (
            (ch.mis_X, ch.mis_Y),
            (2 * ch.mis_X.j, 2 * ch.mis_Y.j),
            2 * ch.j_couple,
            None,
            float(ch.E_int),
        )

    # Collect T_SF keyed by (two_J, st_f, two_fXY_f, L_f, st_i, two_fXY_i, L_i)
    t_sf_map: dict[tuple, complex] = {}
    init_e = None
    two_f_init = None
    two_f_final = None
    st_init = None
    st_final = None

    for res in blocks:
        basis = res.basis
        two_J = int(basis.two_J) if is_spin else 2 * int(basis.Jtot)
        open_idx = res.open_channel_indices[energy_idx]
        L_open = res.L[open_idx]
        T_sf = res.Smat[energy_idx] - np.eye(open_idx.size, dtype=np.complex128)
        if is_spin:
            B_open = res.asymptotic_transform[np.ix_(open_idx, open_idx)]
            B_cg = np.zeros_like(B_open)
            for r, ri in enumerate(open_idx):
                cr = basis[int(ri)]
                for c, ci in enumerate(open_idx):
                    cc = basis[int(ci)]
                    if cr.ladder == cc.ladder:
                        fac = np.sqrt(2.0) if cr.two_K > 0 else 1.0
                        B_cg[r, c] = (
                            np.sqrt((2.0 * L_open[c] + 1.0) / (two_J + 1.0)) * fac * _cg(cr.two_fXY, cr.two_K, 2 * int(L_open[c]), 0, two_J, cr.two_K)
                        )
            col_signs = np.where(np.sum(B_open * B_cg, axis=0) < 0.0, -1.0, 1.0)
            T_sf = col_signs[:, None] * T_sf * col_signs[None, :]
        # Convert BF-parity columns from B to canonical uncoupled SF (sign-invariant!)
        # Actually B_open already maps BF -> SF rows; check rows!
        row_labels = []
        for pos, ch_i in enumerate(open_idx):
            ch = basis[int(ch_i)]
            if is_spin:
                bx = basis.monomer_X.blocks[ch.block_X]
                by = basis.monomer_Y.blocks[ch.block_Y]
                st = (ch.block_X, ch.tau_X, ch.block_Y, ch.tau_Y)
                two_f_pair = (bx.two_f, by.two_f)
                two_fXY = ch.two_fXY
            else:
                st = (ch.mis_X, ch.mis_Y)
                two_f_pair = (2 * ch.mis_X.j, 2 * ch.mis_Y.j)
                two_fXY = 2 * ch.j_couple
            row_labels.append((st, two_f_pair, two_fXY, int(round(float(L_open[pos]))), float(ch.E_int)))
            if init_state_match(st):
                st_init = st
                two_f_init = two_f_pair
                init_e = float(ch.E_int)
            if final_state_match(st):
                st_final = st
                two_f_final = two_f_pair

        for r, (st_f, _, fXY_f, L_f, _) in enumerate(row_labels):
            if not final_state_match(st_f):
                continue
            for c, (st_i, _, fXY_i, L_i, _) in enumerate(row_labels):
                if not init_state_match(st_i):
                    continue
                t_sf_map[(two_J, st_f, fXY_f, L_f, st_i, fXY_i, L_i)] = complex(T_sf[r, c])

    assert init_e is not None and two_f_init is not None and two_f_final is not None
    k_i = np.sqrt(2.0 * reduced_mass * (energy - init_e))
    two_fX_i, two_fY_i = two_f_init
    two_fX_f, two_fY_f = two_f_final

    dcs_ref = np.zeros_like(theta)
    for two_mXi in range(-two_fX_i, two_fX_i + 1, 2):
        for two_mYi in range(-two_fY_i, two_fY_i + 1, 2):
            two_M = two_mXi + two_mYi
            for two_mXf in range(-two_fX_f, two_fX_f + 1, 2):
                for two_mYf in range(-two_fY_f, two_fY_f + 1, 2):
                    two_mlf = two_M - two_mXf - two_mYf
                    if two_mlf % 2 != 0:
                        continue
                    mlf = two_mlf // 2
                    amp = np.zeros(theta.size, dtype=np.complex128)
                    for (two_J, sf, fXY_f, L_f, si, fXY_i, L_i), t_val in t_sf_map.items():
                        if sf != st_final or si != st_init or abs(mlf) > L_f:
                            continue
                        cg_i = _cg(two_fX_i, two_mXi, two_fY_i, two_mYi, fXY_i, two_M) * _cg(fXY_i, two_M, 2 * L_i, 0, two_J, two_M)
                        if cg_i == 0.0:
                            continue
                        cg_f = _cg(two_fX_f, two_mXf, two_fY_f, two_mYf, fXY_f, two_M - two_mlf) * _cg(
                            fXY_f, two_M - two_mlf, 2 * L_f, two_mlf, two_J, two_M
                        )
                        if cg_f == 0.0:
                            continue
                        y_inc = np.sqrt((2 * L_i + 1) / (4 * np.pi))
                        y_out = sph_harm_y(L_f, mlf, theta, 0.0)
                        amp += (2 * np.pi / (1j * k_i)) * (1j ** (L_i - L_f)) * y_inc * y_out * cg_i * cg_f * t_val
                    dcs_ref += np.abs(amp) ** 2 / g_i
    return dcs_ref


def _solve_a_bc_blocks(
    diatom: ticc.DiatomBasis,
    pes: PESWrapper,
    energies: tuple[float, ...],
    *,
    J_list: tuple[int, ...] = (0, 1, 2),
    approx: ticc.Approx = ticc.Approx.EXACT,
    K_delta: int = 1,
    mode: str = "inelastic",
):
    results = []
    for J in J_list:
        for P in (1, -1):
            system = ticc.build_ScattSystem(
                ticc.prepare_atom(),
                diatom,
                Jtot=J,
                system_parity=P,
                approx=approx,
                K_delta=K_delta,
                potential=pes,
                reduced_mass=2.0,
            )
            if system.basis.n_channel == 0:
                continue
            grid = ticc.prepare_potential(system, (2.2, 4.2), (0.05,), n_theta=10)
            results.append(ticc.solve(system, energies, grid, ticc.Propagation(mode=mode)))
    return results


def test_postprocess_probability_ics_unitarity_detailed_balance_and_capture() -> None:
    diatom = _rotational_diatom(jmax=2, rot_B=0.01)

    def interaction(R: float, coords: np.ndarray) -> np.ndarray:
        c = np.cos(coords[1])
        return 0.08 * np.exp(-0.5 * (R - 2.2)) * (1.0 + 0.6 * c + 0.4 * c**2)

    pes = PESWrapper(interaction=interaction)
    energies = (0.025, 0.08, 0.14)
    exact_res = _solve_a_bc_blocks(diatom, pes, energies, J_list=(0, 1, 2), mode="inelastic")
    cap_res = _solve_a_bc_blocks(diatom, pes, energies, J_list=(0, 1, 2), mode="capture")

    mixed = [exact_res[0], replace(exact_res[1], reduced_mass=4.0)]
    for blocks in (mixed, mixed[::-1]):
        with pytest.raises(ValueError, match="Inconsistent reduced_mass"):
            pp.ics(blocks, initial={"j": 0})
        with pytest.raises(ValueError, match="Inconsistent reduced_mass"):
            pp.dcs(blocks, initial={"j": 0}, theta=[0.0])
    for invalid in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="positive finite"):
            pp.ics(exact_res, initial={"j": 0}, reduced_mass=invalid)

    # Unitarity: sum_f P_{f<-i} = 1 where initial state is open, 0 where forbidden/closed.
    p_all = pp.probability(exact_res, initial={"v": 0, "j": 0}, kind="transition")
    assert p_all.axes == ("block", "final", "energy")
    expected_sum = (p_all.n_initial_channels > 0).astype(np.float64)
    np.testing.assert_allclose(np.sum(p_all.values, axis=1), expected_sum, atol=1e-12)

    # Capture probability matches 1 - sum_f P_{f<-i} on open blocks.
    p_cap_all = pp.probability(cap_res, initial={"v": 0, "j": 0}, kind="transition")
    p_cap = pp.probability(cap_res, initial={"v": 0, "j": 0}, kind="capture")
    assert p_cap.axes == ("block", "energy")
    open_mask = p_cap.n_initial_channels > 0
    np.testing.assert_allclose(p_cap.values[open_mask], 1.0 - np.sum(p_cap_all.values, axis=1)[open_mask], atol=1e-12)
    assert np.any(p_cap.values[open_mask] > 1e-3)
    assert np.all(p_cap.values[open_mask] >= -1e-12)
    assert np.all(p_cap.values[~open_mask] == 0.0)

    # Capture ICS matches sum_J pi*(2J+1)/(g_i k_i^2) * sum P_cap
    sig_cap = pp.ics(cap_res, initial={"v": 0, "j": 0}, kind="capture", unit="bohr2")
    sig_cap_ang = pp.ics(cap_res, initial={"v": 0, "j": 0}, kind="capture", unit="A2")
    np.testing.assert_allclose(sig_cap.in_unit("A2"), sig_cap_ang.values, rtol=1e-13)
    assert sig_cap.by_partial_wave is not None
    np.testing.assert_allclose(np.sum(sig_cap.by_partial_wave, axis=0), sig_cap.values, rtol=1e-13)

    # Detailed balance: g_i k_i^2 sigma_{f<-i} = g_f k_f^2 sigma_{i<-f}
    sig_01 = pp.ics(exact_res, initial={"j": 0}, final={"j": 1}, energy_indices=[1, 2])
    sig_10 = pp.ics(exact_res, initial={"j": 1}, final={"j": 0}, energy_indices=[1, 2])
    k0_sq = 2.0 * 2.0 * sig_01.collision_energies_au
    k1_sq = 2.0 * 2.0 * sig_10.collision_energies_au
    np.testing.assert_allclose(1.0 * k0_sq * sig_01.values[0], 3.0 * k1_sq * sig_10.values[0], rtol=1e-11)

    # Energy and partial-wave filters match direct slicing of full results.
    sig_full = pp.ics(exact_res, initial={"j": 0}, unit="bohr2")
    sig_j1 = pp.ics(exact_res, initial={"j": 0}, J_values=[0, 1])
    sig_jmax1 = pp.ics(exact_res, initial={"j": 0}, J_max=1)
    np.testing.assert_allclose(sig_j1.values, sig_jmax1.values, rtol=1e-13)
    assert sig_j1.partial_waves == (0.0, 1.0)
    np.testing.assert_allclose(sig_j1.values, np.sum(sig_full.by_partial_wave[:2], axis=0), rtol=1e-13)

    sig_erange = pp.ics(
        exact_res,
        initial={"j": 0},
        energy_range=(0.05 * AU2CM, 0.12 * AU2CM),
        energy_unit="cm-1",
        energy_scope="collision",
    )
    np.testing.assert_allclose(sig_erange.values, sig_full.values[:, 1:2], rtol=1e-13)
    sig_esel = pp.ics(exact_res, initial={"j": 0}, energies=[energies[0], energies[2]], energy_unit="au", energy_scope="total")
    np.testing.assert_allclose(sig_esel.values, sig_full.values[:, [0, 2]], rtol=1e-13)

    with pytest.raises(ValueError, match="at most one"):
        pp.ics(exact_res, initial={"j": 0}, energy_indices=[0], energy_range=(0.0, 1.0))
    with pytest.raises(ValueError, match="at most one"):
        pp.ics(exact_res, initial={"j": 0}, J_max=1, J_values=[1])
    with pytest.raises(ValueError, match="Field filters"):
        pp.probability(exact_res, initial={"j": 0}, field_indices=[0])

    # CS and NNCC: ICS works, NNCC spanning full ladder matches EXACT CC, DCS raises NotImplementedError.
    j2_exact = [r for r in exact_res if r.basis.Jtot == 2]
    j2_cs = _solve_a_bc_blocks(diatom, pes, energies, J_list=(2,), approx=ticc.Approx.CS)
    j2_nncc = _solve_a_bc_blocks(diatom, pes, energies, J_list=(2,), approx=ticc.Approx.NNCC, K_delta=2)
    ics_exact_j2 = pp.ics(j2_exact, initial={"j": 0})
    ics_nncc_j2 = pp.ics(j2_nncc, initial={"j": 0})
    ics_cs_j2 = pp.ics(j2_cs, initial={"j": 0})
    np.testing.assert_allclose(ics_nncc_j2.values, ics_exact_j2.values, rtol=1e-11, atol=1e-11)
    assert np.all(np.isfinite(ics_cs_j2.values))
    theta = np.linspace(0.0, np.pi, 17)
    with pytest.raises(NotImplementedError, match="CS/NNCC"):
        pp.dcs(j2_cs, initial={"j": 0}, theta=theta)
    with pytest.raises(NotImplementedError, match="CS/NNCC"):
        pp.dcs(j2_nncc, initial={"j": 0}, theta=theta)


def test_postprocess_exact_sf_dcs_matches_direct_sf_and_ics_across_systems() -> None:
    rng = np.random.default_rng(7)
    cos_nodes, gl_weights = roots_legendre(64)
    theta_gl = np.arccos(cos_nodes)
    energy = np.array([0.25])
    mu = 2.0

    # 1. Closed-shell A+BC (J=0,1,2, P=+-1)
    diatom = _rotational_diatom(jmax=2, rot_B=0.01)
    atom = ticc.prepare_atom()
    abc_blocks: list[ScatteringResult] = []
    for J in (0, 1, 2):
        for P in (1, -1):
            sys = ticc.build_ScattSystem(atom, diatom, Jtot=J, system_parity=P, reduced_mass=mu)
            basis = build_ChannelBasis(sys)
            if basis.n_channel == 0:
                continue
            B, L = get_Bmat_BF_to_SF(basis)
            S_sf = _symmetric_unitary(rng, basis.n_channel)
            abc_blocks.append(
                ScatteringResult(
                    basis=basis,
                    Etot=energy,
                    Y_propagated=np.zeros((1, basis.n_channel, basis.n_channel)),
                    asymptotic_transform=B,
                    L=L,
                    Smat=(S_sf,),
                    reduced_mass=mu,
                )
            )
    ics_abc = pp.ics(abc_blocks, initial={"j": 1})
    dcs_abc = pp.dcs(abc_blocks, initial={"j": 1}, theta=theta_gl)
    for f_idx, f_state in enumerate(ics_abc.final_states):
        dcs_int = 2.0 * np.pi * float(np.sum(gl_weights * dcs_abc.values[f_idx, 0]))
        np.testing.assert_allclose(dcs_int, ics_abc.values[f_idx, 0], rtol=1e-11, atol=1e-12)
        f_j = f_state.get("j_Y")
        ref = _direct_sf_dcs_reference(
            abc_blocks,
            lambda st: st[1].j == 1,
            lambda st, fj=f_j: st[1].j == fj,
            mu,
            3,
            0,
            theta_gl,
        )
        np.testing.assert_allclose(dcs_abc.values[f_idx, 0], ref, rtol=1e-11, atol=1e-12)

    # 2. Closed-shell AB+CD (2+2) with identical-molecule exchange (eta=+-1) vs unadapted run!
    diatom2 = _rotational_diatom(jmax=1, rot_B=0.01)
    unadapted_22: list[ScatteringResult] = []
    adapted_22: list[ScatteringResult] = []
    for J in (0, 1):
        for P in (1, -1):
            sys = ticc.build_ScattSystem(diatom2, diatom2, Jtot=J, system_parity=P, reduced_mass=mu)
            basis = build_ChannelBasis(sys)
            B, L = get_Bmat_BF_to_SF(basis)
            # Construct exchange-symmetric S_SF by block-projecting onto eta=+1 and eta=-1!
            S_full = np.zeros((basis.n_channel, basis.n_channel), dtype=np.complex128)
            for eta in (1, -1):
                ad_basis = adapt_molecule_exchange(basis, eta)
                if ad_basis.n_channel == 0:
                    continue
                n_src = basis.n_channel
                T_exch = np.zeros((n_src, ad_basis.n_channel), dtype=np.float64)
                assert ad_basis.exchange is not None
                for col, (idxs, wts) in enumerate(zip(ad_basis.exchange.source_indices, ad_basis.exchange.coefficients, strict=True)):
                    T_exch[idxs[0], col] += wts[0]
                    T_exch[idxs[1], col] += wts[1]
                B_ad, L_ad = get_Bmat_BF_to_SF(ad_basis)
                S_ad = _symmetric_unitary(rng, ad_basis.n_channel)
                adapted_22.append(
                    ScatteringResult(
                        basis=ad_basis,
                        Etot=energy,
                        Y_propagated=np.zeros((1, ad_basis.n_channel, ad_basis.n_channel)),
                        asymptotic_transform=B_ad,
                        L=L_ad,
                        Smat=(S_ad,),
                        reduced_mass=mu,
                    )
                )
                S_bf_eta = T_exch @ (B_ad @ S_ad @ B_ad.T) @ T_exch.T
                S_full += B.T @ S_bf_eta @ B
            unadapted_22.append(
                ScatteringResult(
                    basis=basis,
                    Etot=energy,
                    Y_propagated=np.zeros((1, basis.n_channel, basis.n_channel)),
                    asymptotic_transform=B,
                    L=L,
                    Smat=(S_full,),
                    reduced_mass=mu,
                )
            )

    # Check all 4 cases: (0,0)->(0,0), (0,0)->(0,1)+(1,0), (0,1)->(0,0), (0,1)->(0,1)+(1,0)
    ics_un = pp.ics(unadapted_22, initial={"j_X": 0, "j_Y": 0})
    ics_ad = pp.ics(adapted_22, initial={"j_X": 0, "j_Y": 0}, exchange_weights=(0.5, 0.5))
    np.testing.assert_allclose(ics_ad.for_state({"j_X": 0, "j_Y": 0}), ics_un.for_state({"j_X": 0, "j_Y": 0}), rtol=1e-11)
    np.testing.assert_allclose(
        ics_ad.for_state({"j_X": 0, "j_Y": 1}),
        ics_un.for_state({"j_X": 0, "j_Y": 1}) + ics_un.for_state({"j_X": 1, "j_Y": 0}),
        rtol=1e-11,
    )
    ics_un_01 = pp.ics(unadapted_22, initial={"j_X": 0, "j_Y": 1})
    ics_ad_01 = pp.ics(adapted_22, initial={"j_X": 0, "j_Y": 1}, exchange_weights=(0.5, 0.5))
    np.testing.assert_allclose(ics_ad_01.for_state({"j_X": 0, "j_Y": 0}), ics_un_01.for_state({"j_X": 0, "j_Y": 0}), rtol=1e-11)
    np.testing.assert_allclose(
        ics_ad_01.for_state({"j_X": 0, "j_Y": 1}),
        ics_un_01.for_state({"j_X": 0, "j_Y": 1}) + ics_un_01.for_state({"j_X": 1, "j_Y": 0}),
        rtol=1e-11,
    )
    dcs_ad = pp.dcs(adapted_22, initial={"j_X": 0, "j_Y": 1}, theta=theta_gl)
    for f_idx in range(len(ics_ad_01.final_states)):
        dcs_int = 2.0 * np.pi * float(np.sum(gl_weights * dcs_ad.values[f_idx, 0]))
        np.testing.assert_allclose(dcs_int, ics_ad_01.values[f_idx, 0], rtol=1e-11, atol=1e-12)

    # 3. Triatom A+BCD with both K=0 parity signs (+1 and -1)
    tri_atom = MolInnerState(j=0)
    t_plus = MolInnerState(j=1, t=0, Eint=0.01)  # p_sign = +1 -> eps = -1
    t_minus = MolInnerState(j=1, t=1, Eint=0.02)  # p_sign = -1 -> eps = +1
    tri_parities = ((t_plus, -1), (t_minus, 1))
    tri_blocks: list[ScatteringResult] = []
    for J in (0, 1, 2):
        for P in (1, -1):
            chs = []
            for ts, eps in ((t_plus, -1), (t_minus, 1)):
                for K in range(min(ts.j, J) + 1):
                    if K == 0 and P * eps * (-1) ** (ts.j - J) != 1:
                        continue
                    chs.append(Channel(mis_X=tri_atom, mis_Y=ts, j_couple=ts.j, K=K, E_int=ts.Eint))
            if not chs:
                continue
            basis = ChannelBasis(channels=tuple(chs), Jtot=J, system_parity=P, state_parities=tri_parities)
            B, L = get_Bmat_BF_to_SF(basis)
            S_sf = _symmetric_unitary(rng, basis.n_channel)
            tri_blocks.append(
                ScatteringResult(
                    basis=basis,
                    Etot=energy,
                    Y_propagated=np.zeros((1, basis.n_channel, basis.n_channel)),
                    asymptotic_transform=B,
                    L=L,
                    Smat=(S_sf,),
                    reduced_mass=mu,
                )
            )
    ics_tri = pp.ics(tri_blocks, initial={"t": 0, "j": 1})
    dcs_tri = pp.dcs(tri_blocks, initial={"t": 0, "j": 1}, theta=theta_gl)
    for f_idx in range(len(ics_tri.final_states)):
        dcs_int = 2.0 * np.pi * float(np.sum(gl_weights * dcs_tri.values[f_idx, 0]))
        np.testing.assert_allclose(dcs_int, ics_tri.values[f_idx, 0], rtol=1e-11, atol=1e-12)

    # 4. Half-integer SpinChannelBasis (two_J = 1, 3, P = +-1)
    atom_half = prepare_atom_monomer(two_L=0, two_S=1, atom_parity=1, two_j_levels=(1,), level_energies=(0.0,))
    diatom_spin = _rotational_diatom(jmax=1, rot_B=0.01)
    spin_diatom = build_spin_monomer(
        build_diatom_fs_basis(VibPODVR(np.array([2.0]), np.array([0.0]), np.ones((1, 1))), (0, 2), 0, 0, FSConstants(B=0.01))
    )
    assert diatom_spin.energy_zero == 0.0
    spin_blocks: list[ScatteringResult] = []
    for two_J in (1, 3):
        for P in (1, -1):
            basis = build_spin_channels(atom_half, spin_diatom, two_J=two_J, system_parity=P)
            B, L = get_Bmat_spin_BF_to_SF(basis)
            S_sf = _symmetric_unitary(rng, basis.n_channel)
            spin_blocks.append(
                ScatteringResult(
                    basis=basis,
                    Etot=energy,
                    Y_propagated=np.zeros((1, basis.n_channel, basis.n_channel)),
                    asymptotic_transform=B,
                    L=L,
                    Smat=(S_sf,),
                    reduced_mass=mu,
                )
            )
    ics_sp = pp.ics(spin_blocks, initial={"f_X": 0.5, "tau_X": 0, "f_Y": 1, "tau_Y": 0})
    dcs_sp = pp.dcs(spin_blocks, initial={"f_X": 0.5, "tau_X": 0, "f_Y": 1, "tau_Y": 0}, theta=theta_gl)
    for f_idx, f_state in enumerate(ics_sp.final_states):
        dcs_int = 2.0 * np.pi * float(np.sum(gl_weights * dcs_sp.values[f_idx, 0]))
        np.testing.assert_allclose(dcs_int, ics_sp.values[f_idx, 0], rtol=1e-11, atol=1e-12)
        target_fY = f_state.get("two_f_Y")
        ref = _direct_sf_dcs_reference(
            spin_blocks,
            lambda st: st[2] == 1,
            lambda st, tfy=target_fY: (0 if tfy == 0 else 1) == st[2],
            mu,
            6,
            0,
            theta_gl,
            is_spin=True,
        )
        np.testing.assert_allclose(dcs_sp.values[f_idx, 0], ref, rtol=1e-11, atol=1e-12)


def test_postprocess_electric_sf_and_field_scan() -> None:
    r0 = 2.0
    rotor = FSConstants(B=0.005)
    vib = VibPODVR(np.array([r0]), np.array([0.0]), np.ones((1, 1)))
    sigma = build_spin_monomer(build_diatom_fs_basis(vib, (0, 2), 0, 0, rotor))
    resp = _response(r0, 0.4)
    dressed = ticc.build_DiatomFSElectricBasis(sigma, resp, electric_strength=2.0e-3)
    mu = 4.0
    rng = np.random.default_rng(19)

    def build_field_blocks(dressed_b, energy_arr, *, reflection: bool, exch: bool):
        blocks = []
        for two_M in (-2, 0, 2):
            if reflection and two_M == 0:
                if exch:
                    for eta in (1, -1):
                        for sig in (1, -1):
                            b = ticc.build_FSElectricChannels(dressed_b, dressed_b, two_M=0, lmax=1, molecule_exchange=eta, reflection_symmetry=sig)
                            S_list = tuple(_symmetric_unitary(rng, b.n_channel) for _ in energy_arr)
                            blocks.append(
                                ScatteringResult(
                                    basis=b,
                                    Etot=energy_arr,
                                    Y_propagated=np.zeros((energy_arr.size, b.n_channel, b.n_channel)),
                                    asymptotic_transform=np.eye(b.n_channel),
                                    L=np.asarray([c.l for c in b], dtype=np.float64),
                                    Smat=S_list,
                                    reduced_mass=mu,
                                )
                            )
                else:
                    for sig in (1, -1):
                        b = ticc.build_FSElectricChannels(dressed_b, dressed_b, two_M=0, lmax=1, reflection_symmetry=sig)
                        S_list = tuple(_symmetric_unitary(rng, b.n_channel) for _ in energy_arr)
                        blocks.append(
                            ScatteringResult(
                                basis=b,
                                Etot=energy_arr,
                                Y_propagated=np.zeros((energy_arr.size, b.n_channel, b.n_channel)),
                                asymptotic_transform=np.eye(b.n_channel),
                                L=np.asarray([c.l for c in b], dtype=np.float64),
                                Smat=S_list,
                                reduced_mass=mu,
                            )
                        )
            else:
                b = ticc.build_FSElectricChannels(dressed_b, dressed_b, two_M=two_M, lmax=1)
                S_list = tuple(_symmetric_unitary(rng, b.n_channel) for _ in energy_arr)
                blocks.append(
                    ScatteringResult(
                        basis=b,
                        Etot=energy_arr,
                        Y_propagated=np.zeros((energy_arr.size, b.n_channel, b.n_channel)),
                        asymptotic_transform=np.eye(b.n_channel),
                        L=np.asarray([c.l for c in b], dtype=np.float64),
                        Smat=S_list,
                        reduced_mass=mu,
                    )
                )
        return blocks

    b_max = float(np.max(ticc.build_FSElectricChannels(dressed, dressed, two_M=0, lmax=1).E_int))
    energies = np.array([b_max + 0.02, b_max + 0.05])
    ref_blocks = build_field_blocks(dressed, energies, reflection=True, exch=False)

    # Reconstruct unreflected M=0 manually to verify reflection recombination.
    unref_m0 = ticc.build_FSElectricChannels(dressed, dressed, two_M=0, lmax=1)
    S_m0 = [np.zeros((unref_m0.n_channel, unref_m0.n_channel), dtype=np.complex128) for _ in energies]
    for r in ref_blocks:
        if r.basis.reflection_symmetry != 0:
            Q = r.basis.adaptation_matrix()
            assert Q is not None
            for e_idx in range(energies.size):
                S_m0[e_idx] += Q @ r.Smat[e_idx] @ Q.T
    unref_blocks = [r for r in ref_blocks if r.basis.two_M != 0] + [
        ScatteringResult(
            basis=unref_m0,
            Etot=energies,
            Y_propagated=np.zeros((energies.size, unref_m0.n_channel, unref_m0.n_channel)),
            asymptotic_transform=np.eye(unref_m0.n_channel),
            L=np.asarray([c.l for c in unref_m0], dtype=np.float64),
            Smat=tuple(S_m0),
            reduced_mass=mu,
        )
    ]

    init_sel = {"m_X": 0, "alpha_X": 0, "m_Y": 0, "alpha_Y": 0}
    ics_ref = pp.ics(ref_blocks, initial=init_sel)
    ics_unref = pp.ics(unref_blocks, initial=init_sel)
    assert set(ics_ref.final_states) == set(ics_unref.final_states)
    for f_state in ics_ref.final_states:
        np.testing.assert_allclose(ics_ref.for_state(f_state), ics_unref.for_state(f_state), rtol=1e-12)
    p_ref = pp.probability(ref_blocks, initial=init_sel)
    p_unref = pp.probability(unref_blocks, initial=init_sel)
    idx_ref_m0 = next(i for i, b in enumerate(p_ref.blocks) if b.two_M == 0)
    idx_unref_m0 = next(i for i, b in enumerate(p_unref.blocks) if b.two_M == 0)
    for f_state in p_ref.final_states:
        np.testing.assert_allclose(p_ref.for_state(f_state)[idx_ref_m0], p_unref.for_state(f_state)[idx_unref_m0], rtol=1e-12)

    # Directional DCS integral over (theta, phi) == directional ICS, and azimuthal average matches numerical phi integral.
    cos_t, wt_t = roots_legendre(32)
    theta = np.arccos(cos_t)
    phi = np.linspace(0.0, 2.0 * np.pi, 33)
    inc = (0.7, 0.4)
    dcs_dir = pp.dcs(ref_blocks, initial=init_sel, theta=theta, phi=phi, incident_angle=inc)
    dcs_avg = pp.dcs(ref_blocks, initial=init_sel, theta=theta, incident_angle=inc, azimuthal_average=True)
    ics_dir = pp.ics(ref_blocks, initial=init_sel, incident_angle=inc)
    assert dcs_dir.axes == ("final", "energy", "theta", "phi")
    assert dcs_avg.axes == ("final", "energy", "theta")
    phi_avg_num = np.trapezoid(dcs_dir.values, phi, axis=-1) / (2.0 * np.pi)
    np.testing.assert_allclose(phi_avg_num, dcs_avg.values, rtol=1e-11, atol=1e-12)
    dcs_int = 2.0 * np.pi * np.sum(dcs_avg.values * wt_t[None, None, :], axis=-1)
    np.testing.assert_allclose(dcs_int, ics_dir.values, rtol=1e-11, atol=1e-12)

    # Polar average of directional ICS (phi_i=0) equals isotropic ICS.
    ics_iso = pp.ics(ref_blocks, initial=init_sel)
    ics_polar_avg = np.zeros_like(ics_iso.values)
    cos_i, wt_i = roots_legendre(16)
    for ti, wi in zip(np.arccos(cos_i), wt_i, strict=True):
        ics_polar_avg += 0.5 * wi * pp.ics(ref_blocks, initial=init_sel, incident_angle=(float(ti), 0.0)).values
    np.testing.assert_allclose(ics_polar_avg, ics_iso.values, rtol=1e-11, atol=1e-12)

    # FieldScanResult with real scan_fields (reflection + collision mode) and field/energy/M filtering!
    def pes_fn(R: float, coords: np.ndarray) -> np.ndarray:
        return 0.01 * np.exp(-0.5 * (R - 4.0)) * _anisotropic_scalar_pes(np.cos(coords[2]), np.cos(coords[3]), coords[4])

    pes = PESWrapper(interaction=pes_fn)
    strengths_kvcm = (0.0, 5.0, 10.0)
    scan_plus = ticc.scan_fields(
        sigma,
        sigma,
        resp,
        resp,
        strengths_kvcm,
        [0.015, 0.035],
        boundaries=(4.0, 4.4),
        half_steps=(0.1,),
        two_M=0,
        lmax=1,
        reflection_symmetry=1,
        electric_strength_unit="kV/cm",
        potential=pes,
        reduced_mass=mu,
        n_theta_X=6,
        n_theta_Y=6,
        n_phi=6,
    )
    scan_minus = ticc.scan_fields(
        sigma,
        sigma,
        resp,
        resp,
        strengths_kvcm,
        [0.015, 0.035],
        boundaries=(4.0, 4.4),
        half_steps=(0.1,),
        two_M=0,
        lmax=1,
        reflection_symmetry=-1,
        electric_strength_unit="kV/cm",
        potential=pes,
        reduced_mass=mu,
        n_theta_X=6,
        n_theta_Y=6,
        n_phi=6,
    )
    ics_scan = pp.ics([scan_plus, scan_minus], initial=init_sel)
    assert ics_scan.axes == ("field", "final", "energy")
    assert ics_scan.values.shape[0] == 3
    assert ics_scan.values.shape[2] == 2
    ics_sub = pp.ics(
        [scan_plus, scan_minus],
        initial=init_sel,
        field_range=(4.0, 11.0),
        field_unit="kV/cm",
        energy_indices=[1],
        M_max=0,
    )
    assert set(ics_sub.final_states) == set(ics_scan.final_states)
    for f_state in ics_sub.final_states:
        np.testing.assert_allclose(ics_sub.for_state(f_state), ics_scan.for_state(f_state)[1:3, 1:2], rtol=1e-13)
    dcs_sub = pp.dcs(
        [scan_plus, scan_minus],
        initial=init_sel,
        theta=theta,
        fields=[5.0],
        field_unit="kV/cm",
        energy_indices=[0],
    )
    assert dcs_sub.axes == ("field", "final", "energy", "theta")
    assert dcs_sub.values.shape[0] == 1 and dcs_sub.values.shape[2] == 1
    prob_sub = pp.probability([scan_plus, scan_minus], initial=init_sel, field_indices=[0, 2], energy_indices=[1])
    assert prob_sub.axes == ("field", "block", "final", "energy")
    assert prob_sub.values.shape[0] == 2 and prob_sub.values.shape[3] == 1

    # Collision-mode scan with energy_scope="collision" filtering
    scan_col = ticc.scan_fields(
        sigma,
        sigma,
        resp,
        resp,
        (0.0, 5.0),
        [0.015, 0.035],
        boundaries=(4.0, 4.4),
        half_steps=(0.1,),
        two_M=0,
        lmax=0,
        incident_channel=0,
        electric_strength_unit="kV/cm",
        potential=pes,
        reduced_mass=mu,
        n_theta_X=4,
        n_theta_Y=4,
        n_phi=4,
    )
    ics_col_sub = pp.ics(scan_col, initial=init_sel, energy_range=(0.02, 0.05), energy_scope="collision")
    assert ics_col_sub.axes == ("field", "final", "energy")
    assert ics_col_sub.values.shape[0] == 2 and ics_col_sub.values.shape[2] == 1
    np.testing.assert_allclose(ics_col_sub.collision_energies_au, 0.035, rtol=1e-12)

    # Combined molecule_exchange=+-1 + reflection_symmetry=+-1 at two_M=0 preserves eta across recombination.
    exch_ref_m0 = [r for r in build_field_blocks(dressed, energies, reflection=True, exch=True) if r.basis.two_M == 0]
    exch_unref_m0 = []
    for eta in (1, -1):
        b_exch = ticc.build_FSElectricChannels(dressed, dressed, two_M=0, lmax=1, molecule_exchange=eta)
        S_exch = [np.zeros((b_exch.n_channel, b_exch.n_channel), dtype=np.complex128) for _ in energies]
        for r in exch_ref_m0:
            if r.basis.molecule_exchange == eta and r.basis.reflection is not None:
                Q = r.basis.reflection.transform
                for e_idx in range(energies.size):
                    S_exch[e_idx] += Q @ r.Smat[e_idx] @ Q.T
        exch_unref_m0.append(
            ScatteringResult(
                basis=b_exch,
                Etot=energies,
                Y_propagated=np.zeros((energies.size, b_exch.n_channel, b_exch.n_channel)),
                asymptotic_transform=np.eye(b_exch.n_channel),
                L=np.asarray([c.l for c in b_exch], dtype=np.float64),
                Smat=tuple(S_exch),
                reduced_mass=mu,
            )
        )
    ics_ex_ref = pp.ics(exch_ref_m0, initial=init_sel, exchange_weights=(0.5, 0.5))
    ics_ex_un = pp.ics(exch_unref_m0, initial=init_sel, exchange_weights=(0.5, 0.5))
    for f_state in ics_ex_ref.final_states:
        np.testing.assert_allclose(ics_ex_ref.for_state(f_state), ics_ex_un.for_state(f_state), rtol=1e-12)
    dcs_ex_ref = pp.dcs(exch_ref_m0, initial=init_sel, theta=theta, exchange_weights=(0.5, 0.5))
    dcs_ex_un = pp.dcs(exch_unref_m0, initial=init_sel, theta=theta, exchange_weights=(0.5, 0.5))
    for f_state in dcs_ex_ref.final_states:
        np.testing.assert_allclose(dcs_ex_ref.for_state(f_state), dcs_ex_un.for_state(f_state), rtol=1e-12)

    # Flat list of electric ScatteringResult blocks at 2 distinct strengths auto-groups into a field axis.
    flat_multi = [scan_plus.points[0].result, scan_minus.points[0].result, scan_plus.points[2].result, scan_minus.points[2].result]
    ics_auto = pp.ics(flat_multi, initial=init_sel)
    assert ics_auto.axes == ("field", "final", "energy")
    assert ics_auto.values.shape[0] == 2
    assert set(ics_auto.final_states) == set(ics_scan.final_states)
    for f_state in ics_auto.final_states:
        np.testing.assert_allclose(ics_auto.for_state(f_state), ics_scan.for_state(f_state)[[0, 2]], rtol=1e-13)
    ics_auto_f = pp.ics(flat_multi, initial=init_sel, fields=[10.0], field_unit="kV/cm")
    assert set(ics_auto_f.final_states) == set(ics_scan.final_states)
    for f_state in ics_auto_f.final_states:
        np.testing.assert_allclose(ics_auto_f.for_state(f_state), ics_scan.for_state(f_state)[2:3], rtol=1e-13)


def test_postprocess_delves_reactive_ics_and_dcs() -> None:
    rng = np.random.default_rng(12)
    masses = (1.0, 1.0, 1.0)
    energy = np.array([0.45])
    cos_t, wt_t = roots_legendre(48)
    theta = np.arccos(cos_t)

    def make_delves_results(free: bool) -> list[ReactiveScatteringResult]:
        out = []
        for J in (0, 1):
            for P in (1, -1):
                qns_3 = build_delves_qns(masses, J, P, 0, jmax=1, K_cut=J)
                # Keep arrangements 1 and 2 only to keep test compact; v=0 for all
                qns = tuple((a, 0, j, K) for (a, j, K) in qns_3 if a in (1, 2))
                if not qns:
                    continue
                n = len(qns)
                e_arr = np.asarray([0.05 + 0.02 * j * (j + 1) + 0.01 * (a - 1) for (a, _, j, _) in qns], dtype=np.float64)
                db = DelvesBasis(
                    mass=masses,
                    Jtot=J,
                    system_parity=P,
                    exchange_parity=0,
                    jmax=1,
                    K_cut=J,
                    E_max=1.0,
                    rho_min=1.0,
                    scaled_r_max=5.0,
                    n_sine=1,
                    n_vib_quad=4,
                    n_gamma_quad=4,
                    angular_qns=tuple((a, j, K) for (a, _, j, K) in qns),
                    qns=qns,
                    energies=e_arr,
                    s_coefficients=np.zeros((1, n)),
                )
                abasis = DelvesAsymptoticBasis(
                    qns=qns,
                    energies=e_arr,
                    s_coefficients=np.zeros((1, n)),
                    rho_match=8.0,
                    theta_coefficients=np.zeros((1, n)),
                    theta_energies=e_arr,
                )
                B, L_vec = get_delves_frame_transform(db, abasis)
                S_sf = np.eye(n, dtype=np.complex128) if free else _symmetric_unitary(rng, n, scale=0.8)
                S_sf_phased = S_sf * np.exp(-0.5j * np.pi * (L_vec[:, None] + L_vec[None, :]))
                S_bf = B @ S_sf_phased @ B.T
                if P == -1:
                    S_bf *= -1.0
                out.append(
                    ReactiveScatteringResult(
                        basis=abasis,
                        Etot=energy,
                        Y_propagated=np.zeros((1, n, n)),
                        Y_asymptotic=np.zeros((1, n, n)),
                        Smat=(S_bf,),
                        rho_final=8.0,
                        surface_rho=7.5,
                        radial_points=np.array([7.5, 8.0]),
                        Jtot=J,
                        system_parity=P,
                        exchange_parity=0,
                        mass=masses,
                    )
                )
        return out

    # Free propagation (S_SF = I) must yield zero T-matrix probability, ICS, and DCS for j=0 and j=1!
    free_res = make_delves_results(free=True)
    for j0 in (0, 1):
        np.testing.assert_allclose(pp.probability(free_res, initial={"a": 1, "v": 0, "j": j0}, kind="tmatrix").values, 0.0, atol=1e-13)
        np.testing.assert_allclose(pp.ics(free_res, initial={"a": 1, "v": 0, "j": j0}).values, 0.0, atol=1e-13)
        np.testing.assert_allclose(pp.dcs(free_res, initial={"a": 1, "v": 0, "j": j0}, theta=theta).values, 0.0, atol=1e-13)

    # Interacting reactive/inelastic/elastic: int DCS dOmega == ICS, and product vs reactant reverses angle iff reactive!
    int_res = make_delves_results(free=False)
    ics_d = pp.ics(int_res, initial={"a": 1, "v": 0, "j": 1})
    dcs_prod = pp.dcs(int_res, initial={"a": 1, "v": 0, "j": 1}, theta=theta, reactive_angle="product")
    dcs_reac = pp.dcs(int_res, initial={"a": 1, "v": 0, "j": 1}, theta=theta, reactive_angle="reactant")
    for f_idx, f_state in enumerate(ics_d.final_states):
        dcs_int = 2.0 * np.pi * float(np.sum(wt_t * dcs_prod.values[f_idx, 0]))
        np.testing.assert_allclose(dcs_int, ics_d.values[f_idx, 0], rtol=1e-11, atol=1e-12)
        if f_state.get("a") == 1:
            np.testing.assert_allclose(dcs_prod.values[f_idx], dcs_reac.values[f_idx], rtol=1e-13)
        else:
            np.testing.assert_allclose(dcs_prod.values[f_idx, 0], dcs_reac.values[f_idx, 0, ::-1], rtol=1e-12)


def test_postprocess_rates_analytic_benchmarks_and_warnings() -> None:
    mu = 1000.0
    st = pp.StateKey(kind="closed_shell", fields=(("j_X", 0), ("j_Y", 0)))
    # 1. Constant cross section sigma_0 on log grid and linear grid
    sigma_0 = 12.5
    e_log = np.geomspace(1.0e-8, 1.0e-1, 600)
    ics_const = pp.ICSResult(
        kind="total",
        initial_state=st,
        final_states=(st,),
        energies_au=e_log,
        collision_energies_au=e_log,
        reduced_mass=mu,
        values=np.full_like(e_log, sigma_0),
        unit="bohr2",
        axes=("energy",),
        partial_waves=(0.0,),
    )
    k_coll = pp.collision_rate(ics_const, unit="au")
    np.testing.assert_allclose(k_coll.values, np.sqrt(2.0 * e_log / mu) * sigma_0, rtol=1e-13)
    temps = np.array([1.0, 10.0, 100.0, 500.0])
    k_therm_log = pp.rate(ics_const, temps, unit="au", quadrature="log_trapezoid")
    k_exact = np.sqrt(8.0 * temps * K2AU / (np.pi * mu)) * sigma_0
    np.testing.assert_allclose(k_therm_log.values, k_exact, rtol=5e-4)

    e_lin = np.linspace(1.0e-7, 5.0e-2, 8000)
    ics_lin = pp.ICSResult(
        kind="total",
        initial_state=st,
        final_states=(st,),
        energies_au=e_lin,
        collision_energies_au=e_lin,
        reduced_mass=mu,
        values=np.full_like(e_lin, sigma_0),
        unit="bohr2",
        axes=("energy",),
        partial_waves=(0.0,),
    )
    k_therm_lin = pp.rate(ics_lin, np.array([50.0, 200.0]), unit="cm3/s", quadrature="trapezoid")
    np.testing.assert_allclose(k_therm_lin.in_unit("m3/s"), k_therm_lin.values * (AU2M3S / AU2CM3S), rtol=1e-13)
    np.testing.assert_allclose(k_therm_lin.in_unit("au"), np.sqrt(8.0 * np.array([50.0, 200.0]) * K2AU / (np.pi * mu)) * sigma_0, rtol=5e-4)

    # 2. Bethe 1/v law: sigma = c / v -> k(T) = c independent of T across decades!
    c_val = 2.5e-2
    velocities = np.sqrt(2.0 * e_log / mu)
    ics_bethe = pp.ICSResult(
        kind="state_to_state",
        initial_state=st,
        final_states=(st,),
        energies_au=e_log,
        collision_energies_au=e_log,
        reduced_mass=mu,
        values=(c_val / velocities)[None, :],
        unit="bohr2",
        axes=("final", "energy"),
        partial_waves=(0.0,),
    )
    np.testing.assert_allclose(pp.collision_rate(ics_bethe, unit="au").values[0], c_val, rtol=1e-13)
    k_bethe = pp.rate(ics_bethe, np.array([1.0, 10.0, 100.0]), unit="au")
    np.testing.assert_allclose(k_bethe.values[0], c_val, rtol=5e-4)

    # 3. 2D (field, energy) ICSResult -> (field, temperature) RateResult + truncation warning
    ics_2d = pp.ICSResult(
        kind="total",
        initial_state=st,
        final_states=(st,),
        energies_au=np.stack([e_log, e_log], axis=0),
        collision_energies_au=np.stack([e_log, e_log], axis=0),
        reduced_mass=mu,
        values=np.stack([np.full_like(e_log, sigma_0), np.full_like(e_log, 2.0 * sigma_0)], axis=0),
        unit="bohr2",
        axes=("field", "energy"),
        partial_waves=(0.0,),
        strengths_au=np.array([0.0, 1.0e-5]),
    )
    k_2d = pp.rate(ics_2d, np.array([10.0, 1.0e6]), unit="au", warn_truncation=True)
    assert k_2d.axes == ("field", "temperature")
    assert k_2d.values.shape == (2, 2)
    np.testing.assert_allclose(k_2d.values[1, 0], 2.0 * k_2d.values[0, 0], rtol=1e-13)
    assert any("tail truncation" in w for w in k_2d.warnings)


def test_postprocess_smatrix_archive_roundtrip_and_filtering(tmp_path: Path) -> None:
    diatom = _rotational_diatom(jmax=2, rot_B=0.01)
    pes = PESWrapper(interaction=lambda R, coords: 0.05 * np.exp(-0.5 * (R - 2.2)) * (1.0 + 0.5 * np.cos(coords[1])))
    energies = (0.04, 0.08, 0.14)
    exact_res = _solve_a_bc_blocks(diatom, pes, energies, J_list=(0, 1))
    nncc_res = _solve_a_bc_blocks(diatom, pes, energies, J_list=(1,), approx=ticc.Approx.NNCC, K_delta=1)

    p_exact = tmp_path / "exact.ptsm"
    p_nncc = tmp_path / "nncc.ptsm"
    pp.save_smatrix(p_exact, exact_res)
    pp.save_smatrix(p_nncc, nncc_res)

    # Confirm pickle-free ZIP contents
    with zipfile.ZipFile(p_exact, "r") as zf:
        names = zf.namelist()
        assert "metadata.toml" in names
        assert tomllib.loads(zf.read("metadata.toml").decode())["version"] == 2
        assert not any(n.endswith(".json") for n in names)
        assert not any(n.endswith(".pkl") or n.endswith(".pickle") for n in names)

    loaded_exact = pp.load_smatrix(p_exact)
    theta = np.linspace(0.0, np.pi, 19)
    np.testing.assert_allclose(pp.probability(loaded_exact, initial={"j": 0}).values, pp.probability(exact_res, initial={"j": 0}).values, rtol=1e-13)
    np.testing.assert_allclose(pp.ics(loaded_exact, initial={"j": 0}).values, pp.ics(exact_res, initial={"j": 0}).values, rtol=1e-13)
    np.testing.assert_allclose(
        pp.dcs(loaded_exact, initial={"j": 0}, theta=theta).values,
        pp.dcs(exact_res, initial={"j": 0}, theta=theta).values,
        rtol=1e-13,
    )

    # Energy-filtered load via glob pattern
    loaded_sub = pp.load_smatrix(str(tmp_path / "exact*.ptsm"), energy_indices=[1, 2])
    np.testing.assert_allclose(
        pp.ics(loaded_sub, initial={"j": 0}).values,
        pp.ics(exact_res, initial={"j": 0}, energy_indices=[1, 2]).values,
        rtol=1e-13,
    )

    # NNCC roundtrip
    loaded_nncc = pp.load_smatrix(p_nncc)
    np.testing.assert_allclose(pp.ics(loaded_nncc, initial={"j": 0}).values, pp.ics(nncc_res, initial={"j": 0}).values, rtol=1e-13)

    # FieldScanResult roundtrip with field & energy filtering
    vib = VibPODVR(np.array([2.0]), np.array([0.0]), np.ones((1, 1)))
    sigma = build_spin_monomer(build_diatom_fs_basis(vib, (0,), 0, 0, FSConstants(B=0.01)))
    resp = _response(2.0, 0.2)
    scan = ticc.scan_fields(
        sigma,
        sigma,
        resp,
        resp,
        (0.0, 5.0),
        energies[:2],
        boundaries=(4.0, 4.4),
        half_steps=(0.1,),
        two_M=0,
        lmax=0,
        electric_strength_unit="kV/cm",
        potential=PESWrapper(interaction=lambda R, coords: np.zeros(coords.shape[1])),
        reduced_mass=4.0,
        n_theta_X=4,
        n_theta_Y=4,
        n_phi=4,
    )
    with pytest.raises(ValueError, match="Inconsistent reduced_mass"):
        pp.save_smatrix(tmp_path / "invalid.ptsm", replace(scan, reduced_mass=8.0))
    p_scan = tmp_path / "scan.ptsm"
    pp.save_smatrix(p_scan, scan)
    loaded_scan = pp.load_smatrix(p_scan, field_indices=[1], energy_indices=[0])
    np.testing.assert_allclose(
        pp.ics(loaded_scan, initial={"m_X": 0, "alpha_X": 0, "m_Y": 0, "alpha_Y": 0}).values,
        pp.ics(scan, initial={"m_X": 0, "alpha_X": 0, "m_Y": 0, "alpha_Y": 0}, field_indices=[1], energy_indices=[0]).values,
        rtol=1e-13,
    )

    # Shift total energies by a different entrance threshold at each field.
    points = []
    for index, point in enumerate(scan.points):
        threshold = (index + 1) * 0.01
        shifted = scan.energies + threshold
        points.append(replace(point, result=replace(point.result, Etot=shifted), energies=shifted, incident_threshold=threshold, incident_channel=0))
    collision = replace(scan, points=tuple(points), energy_mode="collision")
    full = tmp_path / "collision.ptsm"
    subset = tmp_path / "subset.ptsm"
    pp.save_smatrix(full, collision)
    pp.save_smatrix(subset, collision, energy_range=(0.07, 0.09))
    for filtered in (
        pp.load_smatrix(full, energies=0.08),
        pp.load_smatrix(full, energy_indices=[1]),
        pp.load_smatrix(subset),
    ):
        saved = filtered[0]
        assert saved.energy_mode == "collision"
        np.testing.assert_array_equal(saved.energies, [0.08])
        for group, point in zip(saved.blocks_by_field, points, strict=True):
            np.testing.assert_array_equal(group[0].Etot, point.result.Etot[1:])
            np.testing.assert_array_equal(group[0].Smat[0], point.result.Smat[1])


def test_postprocess_public_exports_and_unit_conversions() -> None:
    assert "postprocess" in ticc.__all__
    for name in ("AU2S", "S2AU", "AU2ANG2", "AU2CM2", "AU2M2", "AU2CM3S", "AU2M3S"):
        assert name in ticc.__all__
    assert ticc.AU2S * ticc.S2AU == pytest.approx(1.0)
    assert ticc.energy_from_au(ticc.energy_to_au(25.0, "cm-1"), "cm-1") == pytest.approx(25.0)
    assert ticc.electric_field_from_au(ticc.electric_field_to_au(3.5, "kV/cm"), "kV/cm") == pytest.approx(3.5)
    np.testing.assert_allclose(ticc.electric_field_from_au(1.0, "kV/cm"), AU2KVCM)
    assert ticc.cross_section_from_au(1.0, "A2") == pytest.approx(ticc.AU2ANG2)
    assert ticc.dcs_from_au(1.0, "cm2/sr") == pytest.approx(ticc.AU2CM2)
    assert ticc.rate_from_au(1.0, "cm3/s") == pytest.approx(ticc.AU2CM3S)
    assert ticc.rate_from_au(1.0, "m3/s") == pytest.approx(ticc.AU2M3S)
    with pytest.raises(ValueError, match="Unsupported cross section unit"):
        ticc.cross_section_from_au(1.0, "barn")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported DCS unit"):
        ticc.dcs_from_au(1.0, "barn/sr")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported rate unit"):
        ticc.rate_from_au(1.0, "L/s")  # type: ignore[arg-type]
