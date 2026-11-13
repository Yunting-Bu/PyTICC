"""Compare actual UI calculations with the public Python workflow."""

import json
import time

import numpy as np
import pytest
from pyticc_ui.jobs import Job, start_job
from pyticc_ui.monomers import atomic_masses
from pyticc_ui.pipeline import run_project
from pyticc_ui.providers import load_potential
from pyticc_ui.schema import monomer_defaults


@pytest.mark.parametrize(
    "target,future_sections",
    [
        ("monomers", ("channels", "grid", "quadrature", "energy", "propagation")),
        ("channels", ("grid", "quadrature", "energy", "propagation")),
        ("grid", ("energy", "propagation")),
    ],
)
def test_preparation_does_not_require_later_inputs(project, tmp_path, target, future_sections):
    for section in future_sections:
        project.sections[section] = dict.fromkeys(project.sections[section], "")
    directory = tmp_path / "preparation"
    directory.mkdir()
    artifacts = run_project(project, target, directory, lambda *_: None)
    assert (directory / "levels_X.txt").is_file()
    assert "energy" not in artifacts
    assert not (directory / "input_energies.npy").exists()
    assert not (directory / "smatrix.npz").exists()
    if target in ("channels", "grid"):
        assert artifacts["channel_count"] > 0
    if target == "grid":
        assert artifacts["grid"]["points"] > 0


@pytest.mark.parametrize("system_name,approx", [("AB+CD", "exact"), ("A+BC", "exact"), ("AB+CD", "cs"), ("AB+CD", "nncc")])
def test_pipeline_matches_python(project, tmp_path, system_name, approx, visible_inputs):
    import pyticc as ticc

    project.system = system_name
    project.set("channels", "approx", approx)
    if system_name == "A+BC":
        project.sections["monomer_X"] = monomer_defaults("Atom", "X")
        project.sections["quadrature"] = {"n_theta": "3"}
    for side in ("X", "Y"):
        project.sections[f"monomer_{side}"].update(masses_amu="", potential="", energy_zero="")
    project.sections["channels"].update(E_X_cut="", E_Y_cut="", K_cut="")
    project = visible_inputs(project)
    bundle = load_potential(project)
    monomers = {}
    masses = {}
    for side in ("X", "Y"):
        atoms = atomic_masses(project, side)
        masses[side] = atoms.sum()
        if side == "X" and system_name == "A+BC":
            monomers[side] = ticc.AtomSpec()
        else:
            monomers[side] = ticc.prepare_Diatom(
                getattr(bundle.potential, f"monomer_{side}"), r=(0.5, 3), n_dvr=12, n_podvr=2, vmax=0, jmax=1, mass=ticc.reduced_mass(*atoms)
            )
    system = ticc.build_ScattSystem(
        monomers["X"],
        monomers["Y"],
        Jtot=0,
        system_parity=1,
        approx=ticc.Approx(approx),
        channel=ticc.ChannelSpec(),
        potential=bundle.potential,
        reduced_mass=ticc.reduced_mass(masses["X"], masses["Y"]),
    )
    angles = {key: 3 for key in project.sections["quadrature"]}
    grid = ticc.prepare_potential(system, (3, 3.4), (0.1,), **angles)
    expected = ticc.solve(system, np.array([300, 500]) * ticc.CM2AU, grid, ticc.Propagation(device="cpu"))
    directory = tmp_path / "run"
    directory.mkdir()
    artifacts = run_project(project, "all", directory, lambda *_: None)
    with np.load(directory / "smatrix.npz", allow_pickle=False) as archive:
        if approx == "exact":
            for index, matrix in enumerate(expected.Smat):
                np.testing.assert_allclose(archive[f"S_energy_{index}"], matrix, atol=1e-12)
            assert (directory / "smatrix.txt").read_text() == ticc.report.smatrix(expected)
        else:
            for block_index, block in enumerate(expected.blocks):
                for index, matrix in enumerate(block.Smat_asymptotic):
                    np.testing.assert_allclose(archive[f"S_block_{block_index}_energy_{index}"], matrix, atol=1e-12)
                assert (directory / f"smatrix_block_{block_index}.txt").read_text() == ticc.report.smatrix(expected, block_index=block_index)
    for side in ("X", "Y"):
        assert f"Monomer {side}:" in (directory / f"levels_{side}.txt").read_text()
    assert artifacts["channel_count"] > 0
    assert json.loads((directory / "result.json").read_text())["S_index_order"] == "outgoing,incoming"
    bundle.close()


def test_worker_progress_reconnect_and_read_cache(project):
    job = start_job(project)
    try:
        deadline = time.monotonic() + 60
        while job.status().get("status") in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.1)
        state = job.status()
        assert state["status"] == "complete", (state, (job.directory / "run.log").read_text())
        reconnected = Job(job.directory)
        assert reconnected.artifacts()["result"]["matrices"]
        events = reconnected.events()
        assert any("Potential preparation complete:" in event["text"] for event in events)
        assert any("Propagation:" in event["text"] for event in events)
        assert reconnected.events() == []
        project.set("grid", "source", "read")
        second = start_job(project)
        job = second
        deadline = time.monotonic() + 60
        while job.status().get("status") in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.1)
        assert job.status()["status"] == "complete", (job.directory / "run.log").read_text()
    finally:
        job.cancel(force=True)


def test_cancel_worker_and_descendants(project):
    import psutil

    provider = project.workspace / "model.py"
    provider.write_text("""import subprocess, sys, time
from pathlib import Path
def make_pes():
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    Path(__file__).with_name('child.pid').write_text(str(child.pid))
    time.sleep(60)
""")
    job = start_job(project)
    child_file = project.workspace / "child.pid"
    try:
        deadline = time.monotonic() + 15
        while not child_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child_file.exists(), (job.directory / "run.log").read_text()
        child_pid = int(child_file.read_text())
        job.cancel()
        deadline = time.monotonic() + 5
        while job.status().get("status") in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.05)
        assert job.status()["status"] == "cancelled"
        assert not psutil.pid_exists(child_pid) or psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE
    finally:
        job.cancel(force=True)


@pytest.mark.parametrize("exchange", [1, -1])
def test_shared_identical_monomer_and_forbidden_block(project, tmp_path, exchange):
    project.sections["monomer_X"].update(jmax="0")
    project.sections["monomer_Y"].update(elements="['H','H']", reuse_X="True")
    project.set("channels", "molecule_exchange", str(exchange))
    output = tmp_path / "exchange"
    output.mkdir()
    result = run_project(project, "all", output, lambda *_: None)
    assert result["channel_count"] == (1 if exchange == 1 else 0)
    with np.load(output / "smatrix.npz", allow_pickle=False) as archive:
        assert archive["S_energy_0"].shape == ((1, 1) if exchange == 1 else (0, 0))
