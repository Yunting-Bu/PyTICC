from dataclasses import replace
from typing import get_type_hints

import numpy as np
import pytest
from loguru import logger
from scipy.special import roots_legendre

import pyticc as ticc
from pyticc.basis.rovib import RovibBasis
from pyticc.scattering import atom_diatom
from pyticc.scattering.solver import build_k_blocks


def _rovib() -> RovibBasis:
    return RovibBasis(
        grids=np.array([1.5]),
        E_vj=np.zeros((1, 1)),
        WF_vj=np.ones((1, 1, 1)),
    )


def _rotational_rovib(jmax: int) -> RovibBasis:
    return RovibBasis(
        grids=np.array([1.5]),
        E_vj=np.zeros((1, jmax + 1)),
        WF_vj=np.ones((1, 1, jmax + 1)),
    )


def _diatom(rovib: RovibBasis) -> ticc.DiatomBasis:
    return ticc.DiatomBasis(rovib=rovib, energy_zero=0.0)


def _solve_atom(
    diatom: ticc.DiatomBasis,
    pes: ticc.PESWrapper,
    *,
    Jtot: int = 0,
    energies: tuple[float, ...] = (0.1,),
    n_theta: int = 4,
    approx: ticc.Approx = ticc.Approx.EXACT,
    K_delta: int = 1,
    boundaries: tuple[float, ...] = (3.0, 3.2),
    half_steps: tuple[float, ...] = (0.1,),
    propagation: ticc.Propagation | None = None,
    channel: ticc.ChannelSpec | None = None,
) -> ticc.ScatteringResult | ticc.CoupledStatesResult:
    system = ticc.build_system(
        ticc.prepare_atom(),
        diatom,
        Jtot=Jtot,
        system_parity=1,
        approx=approx,
        K_delta=K_delta,
        channel=channel,
        potential=pes,
        reduced_mass=2.0,
    )
    potential_grid = ticc.prepare_potential(system, boundaries, half_steps, n_theta=n_theta)
    runtime = ticc.Propagation() if propagation is None else propagation
    return ticc.solve(system, energies, potential_grid, runtime)


def test_common_setup_tools_are_available_from_top_level() -> None:
    np.testing.assert_allclose(ticc.energy_to_au(315775.02480407, "K"), 1.0, rtol=1e-13)
    np.testing.assert_allclose(ticc.energy_to_au(-627.5094740631, "kcal/mol"), -1.0, rtol=1e-13)
    assert ticc.CM2AU * ticc.AU2CM == 1.0
    np.testing.assert_allclose(
        [
            ticc.K2AU * ticc.AU2K,
            ticc.KCAL2AU * ticc.AU2KCAL,
            ticc.HZ2AU * ticc.AU2HZ,
            ticc.KHZ2AU * ticc.AU2KHZ,
            ticc.MHZ2AU * ticc.AU2MHZ,
            ticc.GHZ2AU * ticc.AU2GHZ,
        ],
        1.0,
    )
    assert ticc.reduced_mass(2.0, 2.0) == 1.0
    assert callable(ticc.build_sine_dvr)
    assert callable(ticc.prepare_diatom)
    assert callable(ticc.prepare_diabatic_diatom)
    assert callable(ticc.prepare_magnetic)
    assert callable(ticc.prepare_electric)
    assert callable(ticc.prepare_triatom)
    assert "solve" in ticc.__all__
    assert "ScatteringType" in ticc.__all__
    assert "build_k_blocks" not in ticc.__all__
    assert "report" in ticc.__all__
    assert "postprocess" in ticc.__all__
    assert "get_Wmat" not in ticc.__all__
    for legacy_name in ("run_atom_diatom", "run_diatom_diatom", "run_atom_triatom", "run_diabatic_atom_diatom"):
        assert not hasattr(ticc, legacy_name)
    system = ticc.build_system(ticc.AtomSpec(), _diatom(_rovib()), Jtot=0, system_parity=1)
    assert system.scattering_type is ticc.ScatteringType.ATOM_DIATOM


def test_prepare_atom_selects_ordinary_channels_without_losing_structure() -> None:
    _check_unified_diatoms()
    partner = _diatom(_rovib())
    atom = ticc.prepare_atom()
    assert atom.is_atom and atom.blocks[0].two_f == 0
    system = ticc.build_system(atom, partner, Jtot=0, system_parity=1)
    assert system.scattering_type is ticc.ScatteringType.ATOM_DIATOM
    assert isinstance(system.monomer_X, ticc.AtomSpec)
    with pytest.raises(ValueError, match="together"):
        ticc.prepare_atom(S=1)
    for structured in (
        ticc.prepare_atom(1, 1, -1, (0, 1, 2), (0.0, 7.076, 27.44)),
        ticc.prepare_atom(nuclear=ticc.NuclearSpinSpec((0.5,))),
        ticc.prepare_atom(atom_parity=-1),
        ticc.prepare_atom(energy_zero=1.0),
    ):
        with pytest.raises(ValueError, match="structureless atom"):
            ticc.build_system(structured, partner, Jtot=0, system_parity=1)


def test_solve_atom_diatom_returns_complete_scattering_result() -> None:
    rovib = _rovib()
    diatom = _diatom(rovib)
    pes = ticc.PESWrapper(interaction=lambda RR, coordinates: np.zeros(coordinates.shape[1]))

    result = _solve_atom(diatom, pes, energies=(0.1, 0.2))

    assert isinstance(result, ticc.ScatteringResult)
    assert result.basis.n_channel == 1
    assert result.Y_propagated.shape == (2, 1, 1)
    assert len(result.Smat) == 2
    assert result.open_channel_indices[0].tolist() == [0]
    assert result.timing is not None
    assert result.timing.wall_seconds >= 0.0
    assert result.timing.cpu_seconds >= 0.0
    np.testing.assert_allclose(np.abs(result.Smat[0]), 1.0, atol=1.0e-13)


def test_prepare_potential_logs_start_and_completion() -> None:
    diatom = _diatom(_rovib())
    pes = ticc.PESWrapper(interaction=lambda RR, coordinates: np.zeros(coordinates.shape[1]))
    system = ticc.build_system(
        ticc.AtomSpec(),
        diatom,
        Jtot=0,
        system_parity=1,
        potential=pes,
        reduced_mass=2.0,
    )
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
    try:
        ticc.prepare_potential(system, (3.0, 3.2), (0.1,), n_theta=4, processes=1)
    finally:
        logger.remove(sink)

    assert any("Potential preparation started" in message and "radial_points=3" in message for message in messages)
    assert any("Potential preparation complete" in message and "wall=" in message for message in messages)


def test_solve_atom_diatom_uses_half_angle_rule_for_rotational_exchange_parity() -> None:
    rovib = _rovib()
    diatom = _diatom(rovib)
    sampled_angles: list[np.ndarray] = []

    def interaction(RR: float, coordinates: np.ndarray) -> np.ndarray:
        sampled_angles.append(np.unique(coordinates[1]))
        return np.zeros(coordinates.shape[1])

    _solve_atom(
        diatom,
        ticc.PESWrapper(interaction=interaction),
        channel=ticc.ChannelSpec(exchange_parity_Y=1),
    )

    full_cos_theta, _ = roots_legendre(8)
    assert sampled_angles
    np.testing.assert_allclose(sampled_angles[0], np.sort(np.arccos(full_cos_theta[:4])))


def test_solve_diatom_diatom_returns_complete_scattering_result() -> None:
    rovib_X = _rovib()
    rovib_Y = _rovib()
    diatom_X = _diatom(rovib_X)
    diatom_Y = _diatom(rovib_Y)
    pes = ticc.PESWrapper(interaction=lambda RR, coordinates: np.zeros(coordinates.shape[1]))

    system = ticc.build_system(
        diatom_X,
        diatom_Y,
        Jtot=0,
        system_parity=1,
        potential=pes,
        reduced_mass=2.0,
    )
    potential_grid = ticc.prepare_potential(
        system,
        (3.0, 3.2),
        (0.1,),
        n_theta_X=3,
        n_theta_Y=3,
        n_phi=4,
    )
    result = ticc.solve(system, [0.1], potential_grid, ticc.Propagation())

    assert isinstance(result, ticc.ScatteringResult)
    assert result.basis.n_channel == 1
    assert result.Y_asymptotic.shape == (1, 1, 1)
    assert result.Smat[0].shape == (1, 1)
    np.testing.assert_allclose(np.abs(result.Smat[0]), 1.0, atol=1.0e-13)


def test_solve_rejects_potential_grid_from_another_scattering_type() -> None:
    diatom = _diatom(_rovib())
    pes = ticc.PESWrapper(interaction=lambda RR, coordinates: np.zeros(coordinates.shape[1]))
    system = ticc.build_system(
        ticc.AtomSpec(),
        diatom,
        Jtot=0,
        system_parity=1,
        potential=pes,
        reduced_mass=2.0,
    )
    potential_grid = ticc.prepare_potential(system, (3.0, 3.2), (0.1,), n_theta=4)
    wrong_grid = replace(potential_grid, scattering_type=ticc.ScatteringType.DIATOM_DIATOM)

    with np.testing.assert_raises_regex(TypeError, "cannot use"):
        ticc.solve(system, [0.1], wrong_grid, ticc.Propagation())


def test_solve_atom_diatom_cs_returns_independent_K_blocks() -> None:
    rovib = _rotational_rovib(2)
    diatom = _diatom(rovib)
    pes = ticc.PESWrapper(interaction=lambda RR, coordinates: np.zeros(coordinates.shape[1]))

    result = _solve_atom(diatom, pes, Jtot=2, n_theta=6, approx=ticc.Approx.CS)

    assert isinstance(result, ticc.CoupledStatesResult)
    system = ticc.build_system(
        ticc.AtomSpec(),
        diatom,
        Jtot=2,
        system_parity=1,
        approx=ticc.Approx.CS,
        potential=pes,
        reduced_mass=2.0,
    )
    hamiltonian = atom_diatom.build_hamiltonian(system, n_theta=6)
    assert [block.K_values for block in build_k_blocks(hamiltonian)] == [(0,), (1,), (2,)]
    assert [block.block.K_values for block in result.blocks] == [(0,), (1,), (2,)]
    from pyticc.cli import _format_toml_report

    report = _format_toml_report(result, include_summary=True, include_smatrix=True)
    assert all(f"K = {k}\n" in report for k in range(3))
    assert report.count("Re(S)") == 3
    for block in result.blocks:
        Smat = block.Smat_asymptotic[0]
        np.testing.assert_allclose(Smat.conj().T @ Smat, np.eye(Smat.shape[0]), atol=1.0e-12)
        Smat_BF = block.Smat_BF[0]
        np.testing.assert_allclose(Smat_BF.conj().T @ Smat_BF, np.eye(Smat_BF.shape[0]), atol=1.0e-12)


def test_solve_atom_diatom_nncc_reuses_one_prepared_pes_grid() -> None:
    rovib = _rotational_rovib(4)
    diatom = _diatom(rovib)
    calls = 0

    def interaction_many(RR: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.zeros((RR.size, coordinates.shape[1]))

    pes = ticc.PESWrapper(
        interaction=lambda RR, coordinates: np.zeros(coordinates.shape[1]),
        interaction_many=interaction_many,
    )
    result = _solve_atom(diatom, pes, Jtot=4, n_theta=8, approx=ticc.Approx.NNCC)

    assert isinstance(result, ticc.CoupledStatesResult)
    assert [block.block.K_values for block in result.blocks] == [(0, 1, 2), (1, 2, 3), (2, 3, 4)]
    assert calls == 2
    owned_indices = sorted(index for block in result.blocks for index in block.block.owned_channel_indices)
    assert owned_indices == list(range(result.basis.n_channel))

    evaluated_R: list[np.ndarray] = []

    def interaction_many_window(RR: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
        evaluated_R.append(RR.copy())
        return np.zeros((RR.size, coordinates.shape[1]))

    pes_window = ticc.PESWrapper(
        interaction=lambda RR, coordinates: np.zeros(coordinates.shape[1]),
        interaction_many=interaction_many_window,
    )
    result_window = _solve_atom(
        diatom,
        pes_window,
        Jtot=4,
        n_theta=8,
        approx=ticc.Approx.NNCC,
        boundaries=(3.0, 3.4),
        propagation=ticc.Propagation(memory_mb=1.0e-6),
    )

    assert isinstance(result_window, ticc.CoupledStatesResult)
    assert len(result_window.blocks) == 3
    assert len(evaluated_R) == 2
    np.testing.assert_allclose(evaluated_R[0], [3.0])
    np.testing.assert_allclose(evaluated_R[1], [3.1, 3.2, 3.3, 3.4])


def _check_unified_diatoms() -> None:
    """Compare every scalar channel, matrix and amplitude with direct PODVR construction."""
    from pyticc.basis.monomer import prepare_Diatom
    from pyticc.scattering.solver import _build_hamiltonian

    def curve(r):
        return 0.13 * (r - 2.0) ** 2

    def surface(R, q):
        radial = q[0] if len(q) == 2 else q[0] + q[1]
        return 1e-4 * np.exp(-((R - 4.5) ** 2)) * (1 + 0.3 * np.cos(q[-1]) ** 2 + 0.15 * radial)

    params = dict(potential=curve, r=(1.0, 3.0), n_dvr=45, n_podvr=6, mass=1000.0, vmax=1)
    ref = prepare_Diatom(**params, jmax=2)
    mol = ticc.prepare_diatom(**params, jmax=2)
    np.testing.assert_array_equal(mol.Eint, ref.Eint)
    np.testing.assert_array_equal(mol.rovib.WF_vj, ref.rovib.WF_vj)
    assert not np.allclose(mol.fs.radial(0, 0), mol.fs.radial(0, 2))
    assert np.isinf(ticc.prepare_diatom(**params, j_values=(0, 2)).Eint[:, 1]).all()
    atom = ticc.prepare_atom()
    pes = ticc.PESWrapper(interaction=surface)
    for pair, eta in ((False, 0), (True, 0), (True, 1), (True, -1)):
        kwargs = dict(
            Jtot=1, system_parity=-1, molecule_exchange=eta, potential=pes, reduced_mass=2000.0, channel=ticc.ChannelSpec(E_X_cut=0.01, E_Y_cut=0.01)
        )
        old = ticc.build_system(ref if pair else atom, ref, **kwargs)
        new = ticc.build_system(mol if pair else atom, mol, **kwargs)
        assert new.basis.channels == old.basis.channels
        orders = dict(n_theta_X=5, n_theta_Y=5, n_phi=6) if pair else dict(n_theta=6)
        grid = ticc.prepare_potential(old, (4.0, 5.0), (0.05,), **orders)
        np.testing.assert_allclose(_build_hamiltonian(old, grid).V(4.0), _build_hamiltonian(new, grid).V(4.0), atol=1e-15, rtol=0)
        cfg = ticc.Propagation(device="cpu")
        for approx in (ticc.Approx.EXACT,) if pair else tuple(ticc.Approx):
            a, b = [ticc.solve(replace(system, approx=approx), [0.003], grid, cfg) for system in (old, new)]
            if approx is ticc.Approx.EXACT:
                np.testing.assert_allclose(a.Smat, b.Smat, atol=1e-12, rtol=0)
            else:
                for left, right in zip(a.blocks, b.blocks, strict=True):
                    np.testing.assert_allclose(left.Smat_asymptotic, right.Smat_asymptotic, atol=1e-12, rtol=0)

    fs = ticc.prepare_diatom(**params, jmax=1.5, Lambda=1, S=0.5, constants=ticc.FSConstants(B=1e-4))
    mixed = ticc.build_system(mol, fs, Jtot=0.5, system_parity=1, potential=pes, reduced_mass=2000.0)
    assert mixed.two_J == 1 and mixed.n_channel > 0
    hfs = ticc.prepare_diatom(**params, jmax=1, I=(0, 0.5), f_values=(0.5,))
    assert all(block.two_f == 1 for block in hfs.blocks)
    for invalid in (True, -1, 1.25, 1.5, np.inf):
        with pytest.raises(ValueError):
            ticc.prepare_diatom(**params, jmax=invalid)
    with pytest.raises(ValueError):
        ticc.prepare_diatom(**params, jmax=2, S=1)


def test_contracted_dimension_and_total_angular_momentum():
    params = dict(potential=lambda r: 0.13 * (r - 2) ** 2, r=(1.0, 3.0), mass=1000.0, n_dvr=40, vmax=1, jmax=2)
    for constants in (None, ticc.FSConstants(B=0.001)):
        with pytest.raises(ValueError, match="n_podvr"):
            ticc.prepare_diatom(**params, n_podvr=1, constants=constants)
    mol = ticc.prepare_diatom(**params, n_podvr=2)
    np.testing.assert_allclose(np.linalg.norm(mol.rovib.WF_vj, axis=0), 1.0)
    for x in (ticc.prepare_atom(), mol):
        with pytest.raises(ValueError, match="Jtot"):
            ticc.build_system(x, mol, Jtot=1.5, system_parity=1)


def test_toml_quantum_numbers_and_sparse_levels(tmp_path):
    from pyticc.input.spin_resolved import _build_diatom

    params = dict(r=[1.0, 3.0], n_dvr=40, n_podvr=4, vmax=0)

    def build(basis, spin):
        return _build_diatom(("H", "F"), params | basis, spin, lambda r: 0.13 * (r - 2) ** 2, tmp_path)[0]

    for legacy in ("two_S", "nuclear_two_spins", "two_lambda_abs"):
        with pytest.raises(ValueError, match=legacy):
            build({"jmax": 2}, {legacy: 2})
    for basis, spin in (({"j_values": [0, 2]}, {}), ({}, {"j_values": [0, 2]})):
        assert [b.f for b in build(basis, spin).blocks] == [0, 2]
    with pytest.raises(ValueError, match="j_values"):
        build({"j_values": [0, 2]}, {"jmax": 2})
    with pytest.raises(ValueError, match="jmax"):
        build({"jmax": 2}, {"jmax": 3})
    path = tmp_path / "input.toml"
    path.write_text("Jtot=0\n[spin.atom]\ntwo_S=1\n")
    with pytest.raises(ValueError, match="spin.atom.two_S"):
        ticc.run(path)


def test_field_interfaces_use_physical_projections():
    _check_custom_axial_operators()
    atom = ticc.prepare_atom(L=0, S=0.5, j_levels=(0.5,), level_energies=(0.0,))
    electric = ticc.prepare_electric(atom, strength=10.0, unit="kV/cm", m_values=(-0.5,))
    magnetic = ticc.prepare_magnetic(atom, constants=ticc.AtomZeemanConstants(), strength=10.0, unit="G", m_values=(-0.5,))
    assert type(electric) is ticc.Electric and electric.is_atom
    assert type(magnetic) is ticc.Magnetic and magnetic.is_atom
    assert type(electric.block(-0.5)) is ticc.ElectricBlock
    assert type(magnetic.block(-0.5, 1)) is ticc.MagneticBlock
    assert electric.electric_strength == ticc.electric_field_to_au(10.0, "kV/cm")
    np.testing.assert_array_equal(electric.stark_matrix(-0.5), np.zeros((1, 1)))
    np.testing.assert_array_equal(electric.block(-0.5).coefficients, np.eye(1))
    assert electric.m_values == (-0.5,)
    assert magnetic.m_parity_keys == ((-0.5, 1),)
    assert electric.block(-0.5).m == magnetic.block(-0.5, 1).m == -0.5
    with pytest.raises(KeyError):
        magnetic.block(-1, 1)
    with pytest.raises(ValueError):
        ticc.prepare_electric(atom, strength=0.0, m_values=(0.25,))
    assert ticc.allowed_total_spins(0.5, 0.5) == (0, 1)
    assert ticc.NuclearSpinSpec((0.5, 1)).I_values == (0.5, 1.5)


def test_electric_integral_axes():
    params = dict(potential=lambda r: 0.13 * (r - 2) ** 2, r=(1.0, 3.0), mass=1000.0, n_dvr=40, n_podvr=4, vmax=0, jmax=3)
    for constants, shape in ((None, (1, 4, 1, 4)), (ticc.FSConstants(B=0.001), (1, 1))):
        mol = ticc.prepare_diatom(**params, constants=constants)
        dipoles = ticc.prepare_dipole_integrals(mol, None)
        assert dipoles.shape == shape
        basis = ticc.prepare_electric(mol, strength=1.0, unit="kV/cm", unit_dipoles=dipoles)
        assert type(basis) is ticc.Electric and basis.is_diatom
        assert type(basis.block(0)) is ticc.ElectricBlock
        assert basis.dipole_integrals.shape == shape


def test_public_monomer_types():
    for prepare, result in (
        (ticc.prepare_atom, ticc.Monomer),
        (ticc.prepare_diatom, ticc.Monomer),
        (ticc.prepare_diabatic_diatom, ticc.DiabaticDiatom),
        (ticc.prepare_triatom, ticc.Triatom),
        (ticc.prepare_delves, ticc.Delves),
        (ticc.prepare_electric, ticc.Electric),
        (ticc.prepare_magnetic, ticc.Magnetic),
    ):
        assert get_type_hints(prepare)["return"] is result
        assert prepare.__name__ in ticc.__all__
        assert result.__name__ in ticc.__all__


def _check_custom_axial_operators():
    from pyticc.tensor import derive

    atom = ticc.prepare_atom(L=0, S=0.5, j_levels=(0.5,), level_energies=(0.0,))
    magnetic = derive("Magnetic", "g*B*Sz + a*B**2*Fz**2")
    assert magnetic.parameters == {"g": "constant", "a": "constant"}
    terms = magnetic.bind({"g": 1.0, "a": 2.0})
    for field in (-0.01, 0.0, 0.01):
        dressed = ticc.prepare_magnetic(atom, strength=field, field_terms=terms)
        for m in (-0.5, 0.5):
            np.testing.assert_allclose(dressed.block(m, 1).energies, [m * field + 2 * (m * field) ** 2], atol=1e-16)
        reduced = derive("Magnetic", "d*B*T(1)").bind({"d": [[np.sqrt(1.5)]]})
        pure = ticc.prepare_magnetic(atom, strength=field, field_terms=reduced)
        np.testing.assert_allclose(pure.block(0.5, 1).energies, [field * 0.5], atol=1e-16)
    with pytest.raises(ValueError, match="Electric"):
        ticc.prepare_electric(atom, strength=1.0, field_terms=terms)
    for basis, expr in (("Electric", "E*Fz"), ("Magnetic", "B*C(1)"), ("Electric", "d*E*T(2)"), ("Magnetic", "g*E*Sz")):
        with pytest.raises(ValueError):
            derive(basis, expr)
    molecule = ticc.prepare_diatom(potential=lambda r: 0.13 * (r - 2) ** 2, r=(1.0, 3.0), mass=1000.0, n_dvr=40, n_podvr=4, vmax=0, jmax=3)
    stark = derive("Electric", "-mu*E*C(1) - a*E**2*C(2)/2").bind({"mu": 0.3, "a": 2.0})
    response = ticc.ElectricResponseTable(r=np.linspace(0.5, 3.5, 5), mu_z=np.full(5, 0.3), alpha_xx=-np.ones(5), alpha_zz=np.full(5, 2.0))
    for strength in (-1e-4, 0.0, 1e-4):
        custom = ticc.prepare_electric(molecule, strength=strength, field_terms=stark)
        reference = ticc.prepare_electric(molecule, response, strength=strength)
        for m in custom.m_values:
            np.testing.assert_allclose(custom.stark_matrix(m), reference.stark_matrix(m), atol=1e-16)
            np.testing.assert_allclose(custom.block(m).energies, reference.block(m).energies, atol=1e-16)
    shift = derive("Electric", "a*E**2").bind({"a": 1.0}, unit="MHz")
    atom_field = ticc.prepare_electric(atom, strength=0.1, field_terms=shift)
    np.testing.assert_allclose(atom_field.block(0.5).energies, [0.01 * ticc.MHZ2AU], atol=1e-20)
    wrong = derive("Electric", "d*E*T(1)").bind({"d": [[1.0]]})
    with pytest.raises(ValueError, match="parity"):
        ticc.prepare_electric(atom, strength=0.1, field_terms=wrong)

    # Off-diagonal reduced matrix between j=0 and 1, ordered by block and tau.
    two = ticc.prepare_diatom(potential=lambda r: 0.13 * (r - 2) ** 2, r=(1.0, 3.0), mass=1000.0, n_dvr=40, n_podvr=4, vmax=0, jmax=1)
    tensor = derive("Electric", "d*E*T(1)")
    offdiag = tensor.bind({"d": [[0.0, -1.0], [1.0, 0.0]]})
    mixed = ticc.prepare_electric(two, strength=0.01, field_terms=offdiag)
    np.testing.assert_allclose(mixed.stark_matrix(0), 0.01 * np.array([[0.0, 1.0], [1.0, 0.0]]) / np.sqrt(3), atol=1e-15)
    with pytest.raises(ValueError, match="Hermitian"):
        ticc.prepare_electric(two, strength=0.01, field_terms=tensor.bind({"d": [[0.0, 1.0], [1.0, 0.0]]}))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"fine_structure": {}}, "fine_structure"),
        ({"dd_ele_ele_coeff": 1.0}, "dd_ele_ele_coeff_au_bohr3"),
        ({"monomer_X": {"zeeman": {}}}, "spin.atom.zeeman"),
        ({"monomer_Y": {"zeeman": {}}}, "spin.diatom.zeeman"),
        ({"type": "typo", "spin": {}}, "Incompatible type"),
        ({"type": "AB+CD", "spin": {}}, "Incompatible type"),
        ({"type": "A+BC_magnetic", "electric": {}}, "Incompatible type"),
    ],
)
def test_reject_obsolete_or_conflicting_input(settings, message):
    from pyticc.input.driver import _resolve_scattering_type

    with pytest.raises(ValueError, match=message):
        _resolve_scattering_type({"atom": "Ar", "diatom": ["H", "F"], **settings})


def test_reject_mismatched_diatom_pair_field():
    from pyticc.input.driver import _resolve_scattering_type

    with pytest.raises(ValueError, match="Incompatible type"):
        _resolve_scattering_type({"type": "A+BC_electric", "diatom_X": ["H", "H"], "diatom_Y": ["H", "F"], "electric": {}})
