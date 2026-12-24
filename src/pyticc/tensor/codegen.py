"""Emit versioned, auditable PyTICC numerical plugins and validate before publishing."""

from __future__ import annotations

import runpy
import tempfile
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

from .registry import BASES

if TYPE_CHECKING:
    from .api import Result
    from .field import FieldResult


def _quote(text: str) -> str:
    # TOML basic strings, including multiline operator sources.
    return '"' + "".join({"\\": r"\\", '"': r"\""}.get(ch, f"\\u{ord(ch):04x}" if ord(ch) < 32 or ord(ch) == 127 else ch) for ch in text) + '"'


def _definition(result: Result | FieldResult) -> str:
    lines = [f"basis = {_quote(result.basis)}", "", "[operators]"]
    lines.extend(f"{_quote(name)} = {_quote(source)}" for name, source in result.definitions)
    return "\n".join(lines) + "\n"


def _manifest(result: Result, backend: str) -> str:
    basis = BASES[result.basis]
    lines = ["version = 1", 'kernel = "kernel.py"', f'basis = "{basis}"', f'backend = "{backend}"']
    for p in result.parts:
        lines.extend(["", "[[terms]]", f"name = {_quote(p.label)}", f"parameter = {_quote(p.parameter)}", f"kind = {_quote(p.kind)}"])
    return "\n".join(lines) + "\n"


def _source(result: Result, backend: str, optimize: bool) -> str:
    if backend not in ("auto", "numpy", "jax"):
        raise ValueError("Expected backend auto, numpy or jax")
    lines = [
        '"""Angular matrices in bra/ket order. See derivation.md for the numbered factors."""',
        "",
        "from collections.abc import Mapping",
        "from typing import Any",
        "",
        "from pyticc.plugins import runtime",
        "from pyticc.tensor import Operator",
        "from pyticc.tensor.blocks import Evaluator, Matrix",
        "",
        "",
    ]
    seen = {}
    definitions = []
    for i, p in enumerate(result.parts):
        source = p.angular.function
        if optimize and source in seen:
            lines.extend([f"angular_{i} = angular_{seen[source]}", "", ""])
        else:
            lines.extend([source.replace("def matrix(", f"def angular_{i}("), "", ""])
            seen[source] = i
        definitions.append(f"    ({p.parameter!r}, {p.kind!r}, Operator({p.angular.operator.basis!r}, angular_{i})),")
    lines.extend(
        [
            "KERNELS = (",
            *definitions,
            ")",
            "",
            "",
            "def prepare(context: Evaluator | runtime.ChannelContext) -> tuple:",
            '    """Precompute angular factors on one symmetry block."""',
            "    return runtime.prepare(context, KERNELS)",
            "",
            "",
            'def evaluate(prepared: tuple, parameters: Mapping[str, Any], *, R=None, indices=None, unit="au", v=None, device=None) -> Any:',
            '    """Return Hartree matrices in [bra, ket] or [R, bra, ket] order. R is in bohr."""',
        ]
    )
    if backend == "jax":
        lines.extend(["    if device is None:", "        import jax", "        device = jax.devices()[0]"])
    elif backend == "numpy":
        lines.extend(["    if device is not None:", '        raise ValueError("NumPy kernels do not take a device")'])
    lines.extend(["    return runtime.evaluate(KERNELS, prepared, parameters, R=R, indices=indices, unit=unit, v=v, device=device)", ""])
    return "\n".join(lines)


def _check(result: Result, directory: Path, backend: str, optimize: bool) -> str:
    from .validation import check_module

    module = directory / "kernel.py"
    module.write_text(_source(result, backend, optimize), encoding="utf-8")
    return check_module(result, runpy.run_path(str(module)), backend)


def validate(result: Result) -> str:
    """Generate a temporary module and compare it with the interpreted operator."""
    with tempfile.TemporaryDirectory() as tmp:
        return _check(result, Path(tmp), "auto", True)


def export(result: Result | FieldResult, path: Path, backend: str, optimize: bool) -> Path:
    """Publish the five files only after numerical and TOML checks pass."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        directory = Path(tmp) / "plugin"
        directory.mkdir()
        from .field import FieldResult

        if isinstance(result, FieldResult):
            from .field_codegen import write_field_kernel

            manifest, report = write_field_kernel(result, directory, backend, optimize)
        else:
            report = _check(result, directory, backend, optimize)
            manifest = _manifest(result, backend)
        for name, source in (
            ("definition.toml", _definition(result)),
            ("plugin.toml", manifest),
            ("derivation.md", result.markdown),
            ("validation.md", report),
        ):
            if name.endswith(".toml"):
                tomllib.loads(source)
            (directory / name).write_text(source, encoding="utf-8")
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        directory.rename(path)
    return path
