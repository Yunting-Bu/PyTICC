"""Exercise the additional physical adapters with small real bases."""

from pathlib import Path

import numpy as np
import pytest
from pyticc_ui.pipeline import run_project
from pyticc_ui.schema import default_project


@pytest.mark.parametrize(
    "name",
    ["A+BC_diabatic", "A+BC_electric", "A+BC_fine_structure", "A+B_fine_structure", "A+BC_both_fs", "AB+CD_fine_structure", "A+BCD", "hyperfine"],
)
def test_other_adapters_run_with_real_bases(name: str, tmp_path: Path, visible_inputs):
    provider = tmp_path / "model.py"
    provider.write_text("""import numpy as np
import pyticc as t
from pyticc.pes.spin_resolved_atom_diatom import AtomDiatomOrbitalState

def make_pes(kind):
    monomer = lambda r: 0.12 * (r - 1.7)**2
    scalar = lambda R, q: np.zeros(q.shape[1])
    orbital = lambda R, q: np.zeros((q.shape[1],1,1,1))
    if kind == 'A+BC_diabatic':
        return t.DiabaticPESWrapper(n_state=2, monomer=lambda r: np.stack((monomer(r),monomer(r)+1e-4),axis=-1),
                                   interaction=lambda R,q: np.zeros((q.shape[1],2,2)))
    if kind == 'A+BC_fine_structure':
        return t.LambdaPES(lambda R,q: np.zeros((q.shape[1],2)), monomer_Y=monomer)
    if kind == 'A+B_fine_structure':
        return t.SpinResolvedAtomAtomPES(lambda R: np.zeros((1,1,1)),(0,),t.atom_atom_orbital_states(0,0))
    if kind == 'A+BC_both_fs':
        return t.SpinResolvedAtomDiatomPES(orbital,(0,),(AtomDiatomOrbitalState(0,0),),monomer_Y=monomer)
    if kind == 'AB+CD_fine_structure':
        return t.SpinResolvedDiatomDiatomPES(orbital,(0,),(t.OrbitalState(0,0),),monomer_X=monomer,monomer_Y=monomer)
    if kind == 'A+BCD':
        return t.PESWrapper(scalar,monomer_Y=lambda q: 0.1*((q[0]-1.8)**2+(q[1]-1.8)**2))
    return t.PESWrapper(scalar,monomer_X=monomer,monomer_Y=monomer)
""")
    project = default_project(name, tmp_path)
    project.sections["pes"].update(loader="python", factory="model.py:make_pes", kwargs=repr({"kind": name}))
    project.sections["quadrature"] = {key: "True" if key == "delta_symmetry" else "3" for key in project.sections["quadrature"]}
    project.sections["grid"].update(boundaries="(3.0, 3.4)", half_steps="(0.1,)")
    project.sections["channels"].update(E_X_cut="", E_Y_cut="", K_cut="", two_K_cut="", exchange_parity_X="0")
    project.sections["energy"].update(values="[300.0, 500.0]")
    project.sections["propagation"].update(device="cpu")
    for side in ("X", "Y"):
        values = project.sections[f"monomer_{side}"]
        values.update(r="(0.5, 3.0)", n_dvr="12", n_podvr="2", jmax="1", vmax="0", masses_amu="", potential="", energy_zero="")
        if values["kind"] == "FS atom":
            values.update(two_L="0", two_S="0", two_j_levels="(0,)", level_energies="(0.0,)")
        if values["kind"] in ("FS diatom", "HFS diatom"):
            values.update(two_lambda_abs="0", two_S="0", two_jmax="2", constants="{'unit':'cm-1','B':2.0}")
        if values["kind"] == "HFS diatom":
            hfs = tmp_path / "hfs.csv"
            hfs.write_text("v,nucleus,constant,value,unit\n0,1,spin_rotation,1,kHz\n")
            values.update(nuclear_spins="(1,1)", hfs_constants=str(hfs))
        if values["kind"] == "Electric diatom":
            response = tmp_path / "electric.csv"
            response.write_text("r,mu_z,alpha_xx,alpha_zz,beta_zzz,beta_xxz\n0.4,1,0,0,0,0\n3.5,1,0,0,0,0\n")
            values.update(response=str(response), lmax="1", electric_strength="1e-5")
        if values["kind"] == "Triatom":
            values.update(r="((1.3,2.3),(1.3,2.3))", n_dvr="(4,4)", n_podvr="(1,1)", vmax="(0,0)", n_theta="3", j1max="0", j2max="0", tmax="0")
    project = visible_inputs(project)
    output = tmp_path / "run"
    output.mkdir()
    artifacts = run_project(project, "all", output, lambda *_: None)
    assert artifacts["channel_count"] > 0
    if name == "hyperfine":
        assert not (output / "smatrix.npz").exists()
        assert "f_X" in (output / "channels.txt").read_text()
    else:
        with np.load(output / "smatrix.npz", allow_pickle=False) as archive:
            assert archive["S_energy_0"].dtype.kind == "c"
        text = (output / "smatrix.txt").read_text()
        assert "Re(S)" in text and "Im(S)" in text
        assert "'" in text


def test_reactive_delves_preparation_and_propagation(tmp_path, visible_inputs):
    from pyticc.constants import AMU2AU, AU2CM

    provider = tmp_path / "reactive.py"
    provider.write_text("""import numpy as np
from pyticc import TotalPES
def make_pes():
    def potential(bonds):
        displacement=(bonds-2.0)/0.5
        return np.sum(np.exp(-2*displacement)-2*np.exp(-displacement),axis=0)
    return TotalPES(potential)
""")
    project = default_project("A+BC_Delves", tmp_path)
    project.sections["pes"].update(loader="python", factory="reactive.py:make_pes")
    project.sections["monomer_X"].update(energy_zero="", masses_amu=repr([10 / AMU2AU] * 3))
    project.sections["channels"].update(jmax="0", E_Y_cut=str(-0.2 * AU2CM), K_cut="0", exchange_parity_Y="1")
    project.sections["grid"].update(boundaries="('rho_min',8.0)", half_steps="(1.0,)")
    project.sections["energy"].update(kind="total", unit="au", values="[-0.1]")
    project.sections["propagation"].update(device="cpu")
    project = visible_inputs(project)
    output = tmp_path / "run"
    output.mkdir()
    result = run_project(project, "all", output, lambda *_: None)
    assert result["result"]["result_type"] == "ReactiveScatteringResult"
    assert "a'" in (output / "smatrix.txt").read_text()
    with np.load(output / "smatrix.npz", allow_pickle=False) as archive:
        matrix = archive["S_energy_0"]
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=2e-13)
    project.set("channels", "E_Y_cut", "")
    invalid_output = tmp_path / "unlimited"
    invalid_output.mkdir()
    with pytest.raises(ValueError, match="Delves requires a finite channel maximum energy"):
        run_project(project, "channels", invalid_output, lambda *_: None)
