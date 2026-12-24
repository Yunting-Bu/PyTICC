"""Regression tests for native input, job artifacts and offline analysis."""

import asyncio
import csv
import tomllib
from pathlib import Path

import numpy as np
import pytest
from pyticc_ui.analysis import analysis_fields, analyze, state_options
from pyticc_ui.app import PyTICCApp
from pyticc_ui.config import load_project, read_toml, save_project
from pyticc_ui.jobs import recent_jobs, start_job
from pyticc_ui.native import edited_input, examples
from pyticc_ui.schema import fields
from textual.widgets import DataTable, Input, Select, TextArea

import pyticc as ticc


@pytest.mark.parametrize("name", examples())
def test_example_roundtrip(name: str, tmp_path: Path) -> None:
    """Every editable example retains its full input and relative-path base."""
    path = examples()[name]
    original = read_toml(path)
    project = load_project(path.parents[1])
    for step in range(5):
        fields(project, step)
    assert edited_input(project) == original
    save_project(project, tmp_path / "copy.toml")
    copy = load_project(tmp_path / "copy.toml")
    assert copy.base_dir == path.parent
    assert edited_input(copy) == original


def test_plugin_edit() -> None:
    """An edit nested in a plugin table is isolated from the rest of the input."""
    project = load_project(examples()["custom_tensor"])
    item = next(f for f in fields(project, 1) if f.label == "p_D")
    project.set(item.section, item.key, "1.25")
    expected = read_toml(examples()["custom_tensor"])
    expected["spin"]["diatom"]["plugins"][0]["parameters"]["p_D"] = 1.25
    assert edited_input(project) == expected
    project.set(item.section, item.key, "oops")
    with pytest.raises(ValueError, match="p_D"):
        edited_input(project)


def test_staged(project, completed_job) -> None:
    """Grid cache and matrix archive are interoperable with the current core."""
    archive = completed_job.directory / "smatrix.ptsm"
    data = ticc.postprocess.load_smatrix(archive)
    assert data[0].Smat[0].size
    assert completed_job.artifacts()["channels"]
    grid = next(project.path(project.get("grid", "directory")).glob("*.ptg"))
    assert len(ticc.load_potential_grid(grid).radial_points) > 1


def test_observables(completed_job, tmp_path: Path) -> None:
    """Check state labels, coordinates and values across all supported observables."""
    path = completed_job.directory / "smatrix.ptsm"
    project = load_project(path)
    initial = state_options(path)[0][1]
    project.set("analysis", "initial", initial)
    data = ticc.postprocess.load_smatrix(path)
    pp = ticc.postprocess
    selected = tomllib.loads(f"state = {{ {initial} }}")["state"]
    ics = pp.ics(data, initial=selected, unit="A2")
    for name, reference in (
        ("Probability", pp.probability(data, initial=selected)),
        ("ICS", ics),
        ("DCS", pp.dcs(data, initial=selected, theta=np.linspace(0, np.pi, 181), unit="A2/sr")),
        ("Collision rate", pp.collision_rate(ics)),
        ("Thermal rate", pp.rate(ics, temperatures=[1, 10, 100, 300])),
    ):
        project.set("analysis", "quantity", name)
        analysis_fields(project)
        out = tmp_path / name
        out.mkdir()
        analyze(project, out)
        with (out / "observable.csv").open() as stream:
            headers, *rows = csv.reader(stream)
        assert headers[0] == "initial"
        np.testing.assert_array_equal([float(row[-1]) for row in rows], reference.values.ravel())


def test_native_worker(tmp_path: Path) -> None:
    """Compare archived S matrices with a direct calculation of the same input."""
    source = examples()["CaHe_3P"]
    project = load_project(source)
    project.set("output", "directory", str(tmp_path))
    job = start_job(project)
    assert job.process.wait(timeout=60) == 0, (job.directory / "run.log").read_text()
    assert job.status()["status"] == "complete"
    assert job.directory.name.startswith("CaHe_3P-Scattering_")
    assert job.description[:2] == ("CaHe_3P", "Scattering")
    assert job.events() and not job.events()
    assert recent_jobs(project)[0].directory == job.directory
    archive = job.directory / "smatrix.ptsm"
    reference = ticc.run(source)
    np.testing.assert_allclose(ticc.postprocess.load_smatrix(archive)[0].Smat, reference.Smat, rtol=1e-12, atol=1e-14)
    project.set("analysis", "archive", str(archive))
    project.set("analysis", "initial", state_options(archive)[0][1])
    analysis_fields(project)
    job = start_job(project, "analysis")
    assert job.process.wait(timeout=60) == 0, (job.directory / "run.log").read_text()
    assert job.artifacts()["reports"]["Probability"] == "observable.csv"


def test_terminal(completed_job) -> None:
    """Navigate native forms, switch to an offline archive, and pick a state."""

    async def exercise() -> None:
        app = PyTICCApp(load_project(examples()["H2HF_electric"]))
        async with app.run_test(size=(80, 26)) as pilot:
            await pilot.press("alt+3")
            await pilot.pause()
            assert app.step == 2
            identifier = next(k for k, f in app._fields.items() if f.label == "strength")
            app.query_one(f"#{identifier}", Input).value = "13.25"
            await pilot.click("#edit-input")
            await pilot.pause()
            assert tomllib.loads(app.screen.query_one("#input-code", TextArea).text)["electric"]["strength"] == 13.25
            await pilot.click("#apply-input")
            await pilot.pause()
            await app.replace_project(load_project(completed_job.directory / "smatrix.ptsm"))
            await pilot.pause()
            await pilot.click("#states")
            await pilot.pause()
            select = app.screen.query_one("#state-initial", Select)
            select.value = state_options(completed_job.directory / "smatrix.ptsm")[0][1]
            await pilot.click("#use-states")
            await pilot.pause()
            assert app.project.get("analysis", "initial") == select.value
            app.query_one("#field-analysis-quantity", Select).value = "Thermal rate"
            await pilot.pause()
            assert app.query_one("#field-analysis-temperatures", Input).value
            await pilot.click("#analyze")
            await pilot.pause()
            assert app.job is not None
            assert await asyncio.to_thread(app.job.process.wait, timeout=30) == 0
            await app.poll_job()
            await pilot.pause()
            assert app.step == 5
            assert "temperature_K" in app.query_one("#report", TextArea).text

    asyncio.run(exercise())


@pytest.mark.parametrize("magnetic", [False, True])
def test_field_scan(project, tmp_path: Path, magnetic: bool) -> None:
    """A two-field calculation preserves field labels through filtering and CSV export."""
    from pyticc_ui.config import write_toml
    from pyticc_ui.pipeline import run_project

    path = examples()["ArHF_electric"]
    data = read_toml(path)
    model = tmp_path / "model.py"
    with model.open("a") as stream:
        stream.write("\npes = make_pes()\n")
    data["pes"] = {"loader": "python", "path": "model.py"}
    data["electric"] = {"unit": "kV/cm", "strength": 0.0, "response_csv": str(path.parent / "HF_ele.csv")}
    if magnetic:
        data.pop("electric")
        data.update(type="A+BC_magnetic", system_parity=1, magnetic={"unit": "G", "strength": 0.0})
    data["basis"].update(r=[1.2, 2.4], n_dvr=12, n_podvr=2)
    data["spin"]["diatom"]["jmax"] = 1
    data["quadrature"]["n_theta"] = 4
    data["potential_grid"].update(boundaries=[4.0, 4.4], half_steps=[0.1])
    data["propagation"]["device"] = "cpu"
    data["lmax"] = 1
    source = tmp_path / "input.toml"
    write_toml(source, data)
    out = tmp_path / "scan"
    out.mkdir()
    scan = load_project(source)
    strength = next(field for field in fields(scan, 2) if field.label == "strength")
    scan.set(strength.section, strength.key, "[0.0, 5.0]")
    artifacts = run_project(scan, "all", out, lambda *_: None)
    assert "Field scan" in artifacts["reports"]
    archive = out / "smatrix.ptsm"
    selected = load_project(archive)
    analysis_fields(selected)
    selected.set("analysis", "initial", state_options(archive)[0][1])
    selected.set("analysis", "field_range", "[4, 6]")
    analyze(selected, tmp_path)
    with (tmp_path / "observable.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    np.testing.assert_allclose([float(row["field_G" if magnetic else "field_kV_cm"]) for row in rows], 5.0)
    if magnetic:
        selected.sections["analysis"].update(field_unit="mT", field_range="[0.4, 0.6]")
        analyze(selected, tmp_path)
        with (tmp_path / "observable.csv").open() as stream:
            converted = list(csv.DictReader(stream))
        assert len(converted) == len(rows)
        np.testing.assert_allclose([float(row["field_mT"]) for row in converted], 0.5)


@pytest.mark.parametrize("approx", ["cs", "nncc"])
def test_coupled_states(project, tmp_path: Path, approx: str) -> None:
    """K blocks remain individually viewable and archived."""
    from pyticc_ui.pipeline import run_project

    project.set("channels", "approx", approx)
    project.set("channels", "J", "1")
    project.set("channels", "system_parity", "-1")
    artifacts = run_project(project, "all", tmp_path, lambda *_: None)
    assert "K blocks" in artifacts["reports"]
    data = ticc.postprocess.load_smatrix(tmp_path / "smatrix.ptsm")
    assert len(data[0].k_blocks) == len([label for label in artifacts["reports"] if label.startswith("S matrix")])


@pytest.mark.parametrize(
    "system", ["AB+CD_hyperfine", "A+B_hyperfine", "A+BC_hyperfine", "A+BC_electric", "A+BC_magnetic", "AB+CD_electric", "AB+CD_magnetic"]
)
def test_staged_spin_propagation(system: str, project, tmp_path: Path, visible_inputs) -> None:
    """Exercise the staged spin and field adapters with a tiny model."""
    from pyticc_ui.pipeline import run_project
    from pyticc_ui.schema import default_project

    model = default_project(system, tmp_path)
    for section in ("pes", "grid", "energy"):
        model.sections[section] = project.sections[section]
    model.sections["quadrature"] = dict.fromkeys(model.sections["quadrature"], "3")
    if system.endswith("_hyperfine"):
        constants = Path(__file__).resolve().parents[1] / "data/hyperfine"
        if system == "A+B_hyperfine":
            with (tmp_path / "model.py").open("a") as stream:
                stream.write(
                    "\ndef atom_pes():\n    from pyticc.pes.spin_resolved import SpinResolvedPES, orbital_product_states\n"
                    "    return SpinResolvedPES(lambda R: np.array([[[1e-5]],[[2e-5]]])*np.exp(-R), (0,1), orbital_product_states((0,), (0,)))\n"
                )
            model.set("pes", "factory", "model.py:atom_pes")
            from pyticc_ui.operators import attach, targets

            from pyticc.tensor import derive

            derive("Atom_HFS", "b*dot(S,I1)").export(tmp_path / "contact")
            derive("AtomAtom_HFS", "a(R)*dot(S_X,S_Y)").export(tmp_path / "spin_pair")
            (tmp_path / "coupling.py").write_text("def a(r): return 1e-6/r**3\n")
            attach(model, targets(model, 1, "X")[1], {"path": "contact", "parameters": {"b": 20.0, "unit": "MHz"}})
            attach(model, targets(model, 2, "X")[0], {"path": "spin_pair", "parameters": {"a": "coupling.py:a"}})
        if system == "A+BC_hyperfine":
            model.set("channels", "J", "0.5")
        for side in ("X", "Y"):
            if model.get(f"monomer_{side}", "kind") == "HFS atom":
                model.sections[f"monomer_{side}"].update(
                    elements="['H']", L="0", S="0.5", j_levels="[0.5]", level_energies="[0.0]", nuclear_spin="0.5", hfs_constants="{'fermi':1420.4}"
                )
                continue
            model.sections[f"monomer_{side}"].update(
                n_dvr="12",
                n_podvr="2",
                jmax="0.5",
                f_values="[0.5]",
                constants=str(constants / "no_fine_structure.csv"),
                hfs_constants=str(constants / "no_hyperfine.csv"),
            )
    else:
        response = examples()["ArHF_electric"].parent / "HF_ele.csv"
        for side in "XY" if system.startswith("AB") else "Y":
            model.sections[f"monomer_{side}"].update(
                n_dvr="12", n_podvr="2", jmax="1", r="(1.2,2.4)", constants="{'B': 20.559}", response=str(response)
            )
        model.sections["channels"].update(lmax="1", strength="1e-5")
        if system == "A+BC_magnetic":
            from pyticc.tensor import derive

            derive("Magnetic", "g*B*Sz").export(tmp_path / "zeeman")
            model.sections["monomer_Y"].update(S="1", field_plugins='[{path="zeeman",parameters={g=1.0}}]')
        if system == "AB+CD_electric":
            from pyticc.tensor import derive

            derive("Electric", "-mu*E*C(1)").export(tmp_path / "stark")
            derive("DiatomDiatom_FS", "-sqrt(6)*d(R)*dot(C(2,R),T(2,mu_X,mu_Y))").export(tmp_path / "pair")
            (tmp_path / "coeff.py").write_text("def d(r): return 0.01/r**3\n")
            model.sections["monomer_Y"].update(response="", field_plugins='[{path="stark",parameters={mu=0.5}}]')
            model.set("channels", "interaction_plugins", '[{path="pair",parameters={d="coeff.py:d"}}]')
    model = visible_inputs(model)
    run_project(model, "all", tmp_path, lambda *_: None)
    assert ticc.postprocess.load_smatrix(tmp_path / "smatrix.ptsm")[0].Smat[0].size
    if system == "AB+CD_electric":
        from pyticc_ui.cache import fingerprint

        before = fingerprint(model)
        (tmp_path / "coeff.py").write_text("def d(r): return 0.02/r**3\n")
        assert fingerprint(model) != before


def test_task_and_entrance_tables(project, completed_job, tmp_path: Path) -> None:
    """Display the saved run and physical thresholds without changing the selected reference."""
    from pyticc_ui.config import write_toml
    from pyticc_ui.dialogs import JobPicker
    from pyticc_ui.energy import total_energies
    from pyticc_ui.pipeline import run_project
    from pyticc_ui.reports import entrance_cells

    write_toml(completed_job.directory / "status.toml", {"status": "complete", "target": "all", "started_at": "2026-12-23T03:30:00+00:00"})
    save_project(project, completed_job.directory / "project.toml")
    project.name = "Current project"
    project.set("energy", "kind", "collision")
    records = completed_job.artifacts()["channels"]

    async def exercise() -> None:
        app = PyTICCApp(project)
        async with app.run_test(size=(80, 24)) as pilot:
            app.push_screen(JobPicker([completed_job]), app.select_job)
            await pilot.pause()
            table = app.screen.query_one(DataTable)
            assert table.get_row_at(0)[:3] == ["H2HF-demo", "Scattering", "complete"]
            await pilot.press("enter")
            await pilot.pause()
            assert app.job is completed_job
            await pilot.press("alt+5")
            await pilot.pause()
            await pilot.click("#select-entrance")
            await pilot.pause()
            table = app.screen.query_one(DataTable)
            headers = [str(col.label) for col in table.columns.values()]
            assert headers == ["n", "E_int (cm⁻¹)", "v_X", "j_X", "v_Y", "j_Y", "j_XY", "K"]
            row = table.get_row_at(1)
            assert row[0] == "2"
            assert float(row[1]) == pytest.approx(records[1]["threshold"] * ticc.AU2CM, abs=5.1e-7)
            await pilot.press("down", "enter")
            await pilot.pause()
            assert project.get("energy", "entrance_key").endswith(":" + records[1]["key"])
            assert "cm⁻¹" in project.get("energy", "entrance_label")

    asyncio.run(exercise())
    selected = tmp_path / "selected"
    selected.mkdir()
    run_project(project, "all", selected, lambda *_: None)
    assert read_toml(selected / "artifacts.toml")["energy"]["reference_hartree"] == records[1]["threshold"]
    _, energies = total_energies(project, records[1]["threshold"])
    np.testing.assert_allclose(ticc.postprocess.load_smatrix(selected / "smatrix.ptsm")[0].Etot, energies)
    row = entrance_cells({"index": 0, "threshold": 0.0, "identity": {"two_m_X": -1, "alpha_X": 2, "parity_X": 1, "l": 0, "m_l": 0}}, "A+BC_magnetic")
    assert row["m_X"] == "-0.5" and row["α_X"] == "2" and row["ε_X"] == "1"


def test_start_page() -> None:
    """Open examples without a dialog and expand project details without losing edits."""

    async def exercise() -> None:
        app = PyTICCApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            assert app.focused.id == "start-arhf"
            assert not app.query(Input)
            assert not app.query_one("#step-actions").display
            await pilot.press("enter")
            await pilot.pause()
            assert app.project.name == "ArHF" and app._active_job is None
            assert not app.query("#field-project-workspace")
            assert app.query_one("#run-stage").display
            atom = next(k for k, f in app._fields.items() if f.label == "atom")
            app.query_one("#" + atom, Input).value = "Ne"
            await pilot.click("#details")
            await pilot.pause()
            assert app.query_one("#field-project-workspace", Input)
            assert edited_input(app.project)["atom"] == "Ne"
            await pilot.press("ctrl+n")
            await pilot.pause()
            app.query_one("#start-examples", Select).value = "MgNH_magnet"
            await pilot.pause()
            assert app.project.system == "A+BC_magnetic"
            await pilot.press("ctrl+n")
            await pilot.pause()
            app.query_one("#field-project-system", Select).value = "A+BC"
            await pilot.pause()
            assert app.project.workspace == Path.cwd()
            assert app.project.get("output", "directory") == "results"
            assert not app.query("#field-pes-wrapper")
            app.query_one("#field-pes-loader", Select).value = "sources"
            await pilot.pause()
            assert app.query_one("#field-pes-wrapper", Input)
            assert not app.query("#field-pes-lapack")
            await pilot.click("#details")
            await pilot.pause()
            assert app.query_one("#field-pes-lapack", Select)

    asyncio.run(exercise())


def test_hyperfine_menu(tmp_path: Path) -> None:
    """Select each geometry and check that only applicable restrictions are editable."""
    from pyticc_ui.config import write_toml
    from pyticc_ui.schema import default_project

    async def exercise() -> None:
        app = PyTICCApp()
        async with app.run_test(size=(100, 32)) as pilot:
            app.query_one("#field-project-system", Select).value = "A+B"
            await pilot.pause()
            app.query_one("#field-project-model", Select).value = "Hyperfine"
            await pilot.pause()
            assert app.project.system == "A+B_hyperfine"
            assert not app.query("#field-pes-loader")
            for geometry in ("A+BC", "AB+CD"):
                app.query_one("#field-project-geometry", Select).value = geometry
                await pilot.pause()
                assert app.project.system == geometry + "_hyperfine"
                assert app.query_one("#field-project-model", Select).value == "Hyperfine"
            app.query_one("#field-project-geometry", Select).value = "A+BCD"
            await pilot.pause()
            assert not app.query("#field-project-model")

    asyncio.run(exercise())
    old = default_project("AB+CD_hyperfine", tmp_path).to_dict()
    old["ui"]["system"] = "hyperfine"
    write_toml(tmp_path / "old.toml", old)
    restored = load_project(tmp_path / "old.toml")
    assert restored.system == "AB+CD_hyperfine"
    assert "molecule_exchange" not in {item.key for item in fields(restored, 2)}
    restored.set("monomer_Y", "reuse_X", "True")
    assert "molecule_exchange" in {item.key for item in fields(restored, 2)}
    model = default_project("A+BC", tmp_path)
    assert not {"vmin_X", "exchange_parity_X", "molecule_exchange"} & {item.key for item in fields(model, 2)}
    model.set("grid", "source", "read")
    assert not {"save", "processes"} & {item.key for item in fields(model, 3)}


def test_field_forms(tmp_path: Path) -> None:
    """Switch field types in the terminal and migrate an older electric project."""
    from pyticc_ui.schema import default_project

    async def exercise() -> None:
        app = PyTICCApp()
        async with app.run_test(size=(100, 32)) as pilot:
            app.query_one("#field-project-system", Select).value = "A+BC"
            await pilot.pause()
            app.query_one("#field-project-model", Select).value = "Magnetic field"
            await pilot.pause()
            await pilot.press("alt+3")
            await pilot.pause()
            assert app.query_one("#field-channels-system_parity", Select)
            app.query_one("#field-channels-field_unit", Select).value = "mT"
            await pilot.pause()
            app.query_one("#field-channels-strength", Input).value = "2.5"
            await pilot.press("alt+2")
            await pilot.pause()
            assert app.query_one("#field-monomer_X-zeeman", Input)
            assert app.project.get("channels", "strength") == "2.5"
            assert app.project.get("channels", "field_unit") == "mT"
            await pilot.press("alt+1")
            await pilot.pause()
            app.query_one("#field-project-geometry", Select).value = "AB+CD"
            await pilot.pause()
            app.query_one("#field-project-model", Select).value = "Electric field"
            await pilot.pause()
            await pilot.press("alt+3")
            await pilot.pause()
            assert app.query_one("#field-channels-reflection_symmetry", Select)
            assert not app.query("#field-channels-system_parity")
            assert app.query_one("#operator").display
            assert not app.query("#field-channels-interaction_plugins")
            await pilot.click("#details")
            await pilot.pause()
            assert app.query_one("#field-channels-interaction_plugins", Input)
            assert not app.project.get("channels", "field_unit")

    asyncio.run(exercise())
    project = default_project("A+BC_electric", tmp_path)
    del project.sections["channels"]["strength"]
    project.set("monomer_Y", "electric_strength", "1e-5")
    save_project(project, tmp_path / "old.toml")
    restored = load_project(tmp_path / "old.toml")
    assert restored.get("channels", "strength") == "1e-5"
    assert restored.get("channels", "field_unit") == "au"


def test_native_energy_preview(tmp_path: Path) -> None:
    """Freeze generated collision energies in the native input without rewriting its source."""

    async def exercise() -> None:
        project = load_project(examples()["ArHD_approx"])
        app = PyTICCApp(project)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.click("#step-4")
            await pilot.pause()
            await pilot.click("#edit-energies")
            await pilot.pause()
            editor = app.screen
            editor.query_one("#energy-code", TextArea).load_text("np.linspace(1, 3, 3)")
            await editor.apply_grid()
            await pilot.pause()
            save_project(project, tmp_path / "edited.toml")
            saved = load_project(tmp_path / "edited.toml")
            assert saved.native["collision_energies_cm"] == [1, 2, 3]
            assert saved.get("generator", "collision_energies_cm") == "np.linspace(1, 3, 3)"

    asyncio.run(exercise())


def test_operator_editor(tmp_path: Path) -> None:
    """Compose Stark terms in the terminal and compare with direct tensor matrix elements."""
    from pyticc.plugins.loader import configured_terms
    from pyticc.tensor import derive

    project = load_project(examples()["ArHF_electric"])
    project.workspace = tmp_path
    original = read_toml(examples()["ArHF_electric"])
    from pyticc_ui.operators import attach, targets

    identical = load_project(examples()["OHOH_2Pi_electric"])
    identical.native["molecule_exchange"] = 1
    for target in targets(identical, 1, "X"):
        attach(identical, target, {"path": "sample", "parameters": {}})
    for part in ("spin", "electric"):
        key = "diatom" if part == "spin" else "plugins"
        assert identical.native[part][key + "_X"] == identical.native[part][key + "_Y"]

    async def exercise() -> None:
        app = PyTICCApp(project)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("alt+2")
            await pilot.pause()
            await pilot.click("#operator")
            await pilot.pause()

            async def add(name: str) -> None:
                assert await pilot.click("#op-add")
                await pilot.pause()
                app.screen.query_one("#prompt-value", Input).value = name
                assert await pilot.click("#prompt-ok")
                await pilot.pause()

            async def keys(*tokens):
                for token in tokens:
                    key = next(b for b in app.screen.query(".op-key") if b.name == token)
                    assert await pilot.click(f"#{key.id}")

            formula = app.screen.query_one("#op-expression", Input)
            await keys("-", "mu", "*", "E", "*", "C(", "1", ")", "-", "a", "*", "E", "**", "2", "*", "C(", "2", ")", "/", "2")
            assert formula.value == "-mu*E*C(1)-a*E**2*C(2)/2"
            formula.selection = (1, 3)
            await keys("c")
            assert formula.value.startswith("-c*E")
            await pilot.press("backspace")
            await add("E")
            assert not app.screen.query("#op-custom-0")
            await add("dip_HF")
            await add("dip_HF")
            assert not app.screen.query("#op-custom-1")
            await keys("dip_HF")
            assert formula.value == "-dip_HF*E*C(1)-a*E**2*C(2)/2"
            await pilot.click("#op-derive")
            await pilot.pause()
            for i, value in enumerate(("0.5", "2.0")):
                app.screen.query_one(f"#op-value-{i}", Input).value = value
            app.screen.query_one("#op-path", Input).value = "stark"
            await pilot.click("#op-use")
            await pilot.pause()
            assert app.dirty
            await pilot.press("alt+3")
            await pilot.pause()
            await pilot.click("#operator")
            await pilot.pause()
            await add("my_so")
            await keys("my_so(R)", "*", "dot(", "L", ",", "S_Y", ")")
            await pilot.click("#op-derive")
            await pilot.pause()
            (tmp_path / "coeff.py").write_text("def xi(r): return 1e-5/r**3\n")
            app.screen.query_one("#op-value-0", Input).value = "coeff.py:xi"
            app.screen.query_one("#op-path", Input).value = "pair"
            await pilot.click("#op-use")
            await pilot.pause()

    asyncio.run(exercise())
    save_project(project, tmp_path / "project.toml")
    data = edited_input(load_project(tmp_path / "project.toml"))
    assert data["spin"]["interaction"]["plugins"][0]["parameters"]["my_so"] == "coeff.py:xi"
    terms = configured_terms({"plugins": data["electric"]["plugins_Y"]}, tmp_path, ("Electric",))
    direct = derive("Electric", "-mu*E*C(1) - a*E**2*C(2)/2").bind({"mu": 0.5, "a": 2.0})
    assert data["spin"]["diatom"] == original["spin"]["diatom"]
    free = ticc.prepare_diatom(lambda r: 0.1 * (r - 1.5) ** 2, r=(1.0, 2.2), mass=1800, n_dvr=12, n_podvr=2, vmax=0, jmax=2)
    actual = ticc.prepare_electric(free, strength=1e-4, field_terms=terms)
    expected = ticc.prepare_electric(free, strength=1e-4, field_terms=direct)
    for x, y in zip(actual.blocks, expected.blocks, strict=True):
        np.testing.assert_allclose(x.energies, y.energies, rtol=1e-13, atol=1e-15)
