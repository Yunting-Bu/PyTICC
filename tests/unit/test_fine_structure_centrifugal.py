import runpy
import tomllib
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from pyticc.basis.podvr import VibPODVR
from pyticc.match.asymptotic import get_Bmat_spin_BF_to_SF
from pyticc.plugins import load_plugin
from pyticc.spin import (
    FSConstants,
    build_diatom_fs_basis,
    build_primitive_states,
    build_spin_channels,
    build_spin_monomer,
    effective_hamiltonian,
    prepare_structureless_atom,
)
from pyticc.tensor import Coupling, E, T, derive, dot, hc, signed_block, sym


def test_fine_structure_tensor_derivation_and_half_integer_parity_boundary(tmp_path: Path) -> None:
    _check_tensor_derivation(tmp_path)
    _check_plugin(tmp_path)
    _check_guide()
    vib = VibPODVR(np.array([2.0]), np.array([0.0]), np.ones((1, 1)))
    diatom_fs = build_diatom_fs_basis(vib, (1, 3), 2, 1, FSConstants())
    diatom = build_spin_monomer(diatom_fs)
    atom = prepare_structureless_atom()
    basis = build_spin_channels(atom, diatom, two_J=1, system_parity=1)

    _, orbital_angular_momenta = get_Bmat_spin_BF_to_SF(basis)

    for channel, orbital_angular_momentum in zip(basis, orbital_angular_momenta, strict=True):
        block = diatom.blocks[channel.block_Y]
        expected = 0 if (block.two_f, block.parity) == (1, 1) else 1 if block.parity == -1 else 2
        assert orbital_angular_momentum == expected


def _check_tensor_derivation(tmp_path: Path) -> None:
    n2 = dot("N", "N")
    p = -hc(E(-2) * T(2, 2, "N", "S"))
    q = hc(E(-2) * T(2, 2, "N", "N"))
    for two_S in (0, 1, 2, 3):
        for two_j in (two_S % 2 + 2, two_S % 2 + 6):
            states = build_primitive_states((0,), (two_j,), 2, two_S)
            block = signed_block(states)
            for op, constants in (
                (p, FSConstants(P=1)),
                (q, FSConstants(Q=1)),
                (n2, FSConstants(B=1)),
                (T(1, 0, "l") * T(1, 0, "S"), FSConstants(A=1)),
                (dot("N", "S"), FSConstants(gamma=1)),
            ):
                actual = derive("hund_a", op).operator.matrix(block)
                np.testing.assert_allclose(actual, effective_hamiltonian(states, constants), atol=1e-13)

    states = build_primitive_states((0,), (7,), 2, 3)
    block = signed_block(states)
    result = derive("hund_a", sym(n2, p))
    assert r"\frac{1}{2}" in result.markdown and r"D(-1,1,-2)" in result.markdown
    path = tmp_path / "pd.py"
    result.write(path)
    assert path.with_suffix(".md").read_text(encoding="utf-8") == result.markdown
    with pytest.raises(FileExistsError):
        result.write(path)
    generated = runpy.run_path(str(path))["operator"]
    expected_n = effective_hamiltonian(states, FSConstants(B=1))
    expected_p = effective_hamiltonian(states, FSConstants(P=1))
    expected = (expected_n @ expected_p + expected_p @ expected_n) / 2
    np.testing.assert_allclose(generated.matrix(block), expected, atol=1e-13)
    np.testing.assert_allclose(effective_hamiltonian(states, FSConstants(), fs_terms=[generated.term(1)]), expected, atol=1e-13)
    with pytest.raises(ValueError, match="parity"):
        derive("hund_a", T(1, 0, "S")).operator.matrix(block)
    with pytest.raises(ValueError, match="Omega"):
        derive("hund_a", T(1, 1, "S"))
    with pytest.raises(ValueError, match="Hermitian"):
        derive("hund_a", E(-2) * T(2, 2, "j", "S")).operator.matrix(block)
    with pytest.raises(ValueError, match="ranks"):
        derive("diatom_hfs", dot("spin", "Q1"))

    states = build_primitive_states((0,), (6,), 4, 2)
    nn = Coupling(2, "N", "N")
    op = hc(E(-4) * T(4, 4, nn, nn)) * 2
    np.testing.assert_allclose(
        derive("hund_a", op).operator.matrix(signed_block(states)), effective_hamiltonian(states, FSConstants(Q=1)), atol=1e-12
    )


def _check_plugin(tmp_path: Path) -> None:
    definitions = {"rot": "B*N**2 - D*N**4", "so": "A*l[0]*S[0]", "sr": "gamma*dot(N,S)", "ss": "2*sqrt(6)/3*lambda_ss*T(2,S,S)[0]"}
    result = derive("HundCaseA", definitions)
    params = dict(B=3.0, D=0.001, A=-12.0, gamma=0.07, lambda_ss=0.03)
    assert result.parameters == dict.fromkeys(params, "constant")
    assert sp.Symbol("gamma") in result.expr.free_symbols
    path = result.export(tmp_path / "spin")
    with (path / "definition.toml").open("rb") as file:
        definition = tomllib.load(file)
    assert definition == {"basis": "HundCaseA", "operators": definitions}
    assert (path / "derivation.md").read_text(encoding="utf-8") == result.markdown
    with chdir(tmp_path), redirect_stdout(StringIO()) as output:
        report = result.show(steps=True)
        checks = result.validate()
        assert output.getvalue() == ""
        assert report is not None
        assert report == tmp_path.resolve() / "derivation.md"
        assert checks == tmp_path.resolve() / "validation.md"
        assert report.read_bytes() == (path / "derivation.md").read_bytes()
        assert checks.read_bytes() == (path / "validation.md").read_bytes()
        assert "Expansion and selection rules" in result.markdown
        assert "Tensor plugin validation" in checks.read_text(encoding="utf-8")
        assert result.show(steps=True) == report
        second = derive("Atom_FS", "A*dot(l,S)")
        assert second.show(steps=True) == tmp_path.resolve() / "derivation-2.md"
        with pytest.raises(FileExistsError):
            second.show(path=report)
        assert report.read_text(encoding="utf-8") == result.markdown
    with pytest.raises(FileExistsError):
        result.export(path)
    terms = load_plugin(path, params, unit="MHz")
    module = runpy.run_path(str(path / "kernel.py"))
    states = build_primitive_states((0,), (6,), 2, 2)
    expected = effective_hamiltonian(states, FSConstants.from_unit("MHz", **params))
    actual = effective_hamiltonian(states, FSConstants(), fs_terms=terms)
    np.testing.assert_allclose(actual, expected, atol=1e-22)
    prepared = module["prepare"](signed_block(states))
    np.testing.assert_allclose(module["evaluate"](prepared, params, unit="MHz"), expected, atol=1e-22)
    for invalid in ("__import__('sys')", "a*b*N**2", "T(3,S,S)[0]", "E(-2)*S[1]", "a.__class__"):
        with pytest.raises(ValueError):
            derive("HundCaseA", invalid)
    with pytest.raises(ValueError, match="Expected tensor parameters"):
        load_plugin(path, {"B": 1})
    with pytest.raises(ValueError, match="basis"):
        load_plugin(path, params, expected=("atom_fs",))
    with pytest.raises(ValueError, match="Hermitian"):
        derive("HundCaseA", "E(-2)*T(2,N,S)[+2]").export(tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
    pi_states = build_primitive_states((0,), (3,), 2, 1)
    rotation = effective_hamiltonian(pi_states, FSConstants(B=1))
    distortion = derive(
        "HundCaseA",
        {
            "p_distortion": "-p_D/2*anti(N**2,hc(E(-2)*T(2,N,S)[+2]))",
            "q_distortion": "q_D/2*anti(N**2,hc(E(-2)*T(2,N,N)[+2]))",
        },
    )
    folder = distortion.export(tmp_path / "pd")
    for p, q in ((1, 0), (0, 1)):
        terms = load_plugin(folder, {"p_D": p, "q_D": q})
        actual = effective_hamiltonian(pi_states, FSConstants(), fs_terms=terms)
        doubling = effective_hamiltonian(pi_states, FSConstants(P=p, Q=q))
        np.testing.assert_allclose(actual, (rotation @ doubling + doubling @ rotation) / 2, atol=1e-13)

    csv = tmp_path / "parameters.csv"
    csv.write_text("v,p_D,q_D,unit\n0,1000,0,kHz\n1,2,0,MHz\n", encoding="utf-8")
    term, _ = load_plugin(folder, parameters_csv=csv)
    assert term.value(v=1) == pytest.approx(2 * term.value(v=0), abs=1e-25)
    with pytest.raises(ValueError, match="v=2"):
        term.value(v=2)


def _check_guide() -> None:
    from pyticc.tensor.guide import _operations, _Table, examples
    from pyticc.tensor.registry import BASES

    table = next(section for section in _operations(None) if isinstance(section, _Table))
    html = table.html()
    header_style = html.split('<th scope="col" style="')[1].split('"')[0]
    assert "text-align:left" in header_style
    assert html.count(f'style="{header_style}"') == len(table.headings) * (len(table.rows) + 1)

    with redirect_stdout(StringIO()) as output:
        derive()
        derive(operators=True)
    overview = output.getvalue()
    assert "Nuclear spin" in overview and "comm(A,B)" in overview and "T(k,A,B)[q]" in overview
    for public, key in BASES.items():
        assert public in overview
        with redirect_stdout(StringIO()) as detail:
            derive(basis=public)
            derive(basis=public, operators=True)
        for _, expression in examples(key):
            assert expression in detail.getvalue()
            assert derive(public, expression).parts
    for basis, op in [
        ("AtomAtom_FS", "a(R)*dot(N_X,S_Y)"),
        ("DiatomDiatom_FS", "a(R)*dot(I1_X,S_Y)"),
        ("AtomDiatom_HFS", "a(R)*dot(I2_X,S_Y)"),
        ("DiatomDiatom_FS", "a(R,r,theta)"),
    ]:
        with pytest.raises(ValueError):
            derive(basis, op)
