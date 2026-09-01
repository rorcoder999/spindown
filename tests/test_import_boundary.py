"""The foundational architecture test. Written before any physics, per CLAUDE.md.

The single most common way a student ADCS simulator produces beautiful and
meaningless results is that the flight software can reach the true state -- a
controller that reads the true quaternion, or an estimator whose propagation
model is literally the same function object as the truth propagator. Then
everything converges perfectly and the simulation proves nothing.

This test makes the separation a structural property of the repository rather
than a matter of discipline. It parses every module under each package and
resolves every import (absolute and relative) to an absolute dotted name, then
asserts the declared layering.

If this test is red, no result produced by the simulator means anything.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

#: package -> packages it is forbidden to import from.
#:
#: ``common`` is convention-only mathematics and sits below everything, so it is
#: forbidden from importing any project package at all -- that is exactly what
#: makes it safe for both sides of the boundary to depend on it.
FORBIDDEN = {
    "flight": {"truth", "hardware", "calibration", "campaign", "analysis", "validation"},
    "truth": {"flight", "hardware", "campaign", "analysis", "validation"},
    "hardware": {"flight", "campaign", "analysis", "validation"},
    "common": {"truth", "flight", "hardware", "calibration", "campaign", "analysis", "validation"},
}

#: Narrow, deliberate exemptions, matched as prefixes so that importing a name
#: *out of* an allowed module is allowed too. ``flight`` may name the pure
#: dataclasses that describe a measurement or an actuator command, because those
#: are the wire format of the boundary itself -- but nothing that computes
#: anything.
ALLOWED_PREFIXES = {
    ("flight", "hardware.interfaces"),
}

PROJECT_PACKAGES = set(FORBIDDEN) | {"calibration", "campaign", "analysis", "validation"}


def module_name_for(path: Path) -> str:
    """Dotted module name of ``path`` relative to the repository root."""
    rel = path.relative_to(REPO_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def iter_python_modules(package: str):
    """Yield ``(module_name, path)`` for every module in ``package``."""
    root = REPO_ROOT / package
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*.py")):
        yield module_name_for(path), path


def resolve_relative(module_name, is_package, level, node_module):
    """Resolve a ``from ... import`` with ``level`` leading dots to an absolute name."""
    parts = module_name.split(".")
    if not is_package:
        parts = parts[:-1]
    if level > 1:
        parts = parts[: len(parts) - (level - 1)]
    if node_module:
        parts = parts + node_module.split(".")
    return ".".join(parts)


def imports_of(path: Path, module_name: str) -> set:
    """Every absolute dotted name imported by ``path``, relative imports resolved.

    For ``from pkg import name`` both ``pkg`` and ``pkg.name`` are recorded,
    because the AST cannot tell a submodule from an ordinary attribute. Without
    the second form, ``from common import launder`` would be recorded only as
    ``common`` and the transitive walk would never open the laundering module.
    Recording the extra candidate is harmless: a name that is not a module
    simply never resolves against the module index.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    is_package = path.name == "__init__.py"
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = resolve_relative(module_name, is_package, node.level, node.module)
            elif node.module:
                base = node.module
            else:
                continue
            found.add(base)
            for alias in node.names:
                if alias.name != "*":
                    found.add(f"{base}.{alias.name}")
    return found


def violations_in(package: str) -> list:
    """Human-readable descriptions of every layering violation inside ``package``."""
    banned = FORBIDDEN[package]
    out = []
    for module_name, path in iter_python_modules(package):
        for imported in sorted(imports_of(path, module_name)):
            top = imported.split(".")[0]
            if top not in banned:
                continue
            if any(
                pkg == package and (imported == allowed or imported.startswith(allowed + "."))
                for pkg, allowed in ALLOWED_PREFIXES
            ):
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            out.append(f"{rel}: {module_name} imports {imported}")
    return out


@pytest.mark.parametrize("package", sorted(FORBIDDEN))
def test_layering_is_respected(package):
    found = violations_in(package)
    assert not found, (
        f"{package}/ violated its import boundary:\n  "
        + "\n  ".join(found)
        + f"\n\n{package}/ may not import from: {sorted(FORBIDDEN[package])}"
    )


def test_flight_cannot_reach_truth_even_transitively():
    """A module flight is allowed to import must not itself drag truth in.

    Direct-import checking is not enough: ``flight`` importing ``common`` would
    be a laundering route if ``common`` imported ``truth``. The ``common`` rule
    above forbids that, and this test states the transitive property explicitly
    so the intent survives future edits to the rule table.
    """
    index = {}
    for pkg in PROJECT_PACKAGES:
        for name, path in iter_python_modules(pkg):
            index[name] = path

    reachable = set()
    seen = set()
    frontier = [name for name, _ in iter_python_modules("flight")]

    while frontier:
        name = frontier.pop()
        if name in seen:
            continue
        seen.add(name)
        path = index.get(name)
        if path is None:
            continue
        for imported in imports_of(path, name):
            if imported.split(".")[0] not in PROJECT_PACKAGES:
                continue
            reachable.add(imported)
            frontier.append(imported)

    leaked = sorted(m for m in reachable if m.split(".")[0] == "truth")
    assert not leaked, f"flight/ can reach truth/ transitively via: {leaked}"


# --- the detector must have teeth -------------------------------------------
# A boundary test that silently passes because its parser is broken is worse
# than no boundary test. These cases prove the extractor sees each import form.


@pytest.mark.parametrize(
    "source, module_name, expected",
    [
        ("import truth.dynamics", "flight.control.bdot", "truth.dynamics"),
        ("from truth.dynamics import RigidBody", "flight.control.bdot", "truth.dynamics"),
        ("from ...truth import dynamics", "flight.control.bdot", "truth"),
        ("from .. import estimation", "flight.control.bdot", "flight"),
        ("from . import helpers", "flight.control.bdot", "flight.control"),
        ("def f():\n    import truth.orbit as o\n    return o", "flight.modes", "truth.orbit"),
    ],
)
def test_extractor_sees_every_import_form(tmp_path, source, module_name, expected):
    planted = tmp_path / "planted.py"
    planted.write_text(source, encoding="utf-8")
    assert expected in imports_of(planted, module_name)


def test_extractor_records_submodules_named_in_a_from_import(tmp_path):
    """``from common import launder`` must record ``common.launder``, not just
    ``common``, or the transitive walk cannot follow the laundering route."""
    planted = tmp_path / "planted.py"
    planted.write_text("from common import launder", encoding="utf-8")
    found = imports_of(planted, "flight.estimation.user")
    assert "common" in found
    assert "common.launder" in found


def test_allowed_prefix_covers_names_imported_out_of_the_allowed_module():
    """The interfaces exemption has to survive ``from hardware.interfaces import X``,
    which now also records ``hardware.interfaces.X``."""
    allowed = {a for p, a in ALLOWED_PREFIXES if p == "flight"}
    assert "hardware.interfaces" in allowed
    for candidate in ("hardware.interfaces", "hardware.interfaces.MagnetometerSample"):
        assert any(
            candidate == a or candidate.startswith(a + ".") for a in allowed
        ), f"{candidate} should be permitted for flight/"
    assert not any(
        "hardware.sensors.magnetometer".startswith(a + ".") or "hardware.sensors.magnetometer" == a
        for a in allowed
    ), "a sensor implementation must never be permitted for flight/"


def test_extractor_resolves_relative_imports_correctly():
    # ``from . import x`` inside flight/control/__init__.py resolves to
    # flight.control, not flight -- an off-by-one here would hide violations.
    assert resolve_relative("flight.control", True, 1, None) == "flight.control"
    assert resolve_relative("flight.control.bdot", False, 1, None) == "flight.control"
    assert resolve_relative("flight.control.bdot", False, 2, "truth") == "flight.truth"
    assert resolve_relative("flight.control.bdot", False, 3, "truth") == "truth"


def test_every_declared_package_actually_exists():
    # Guards against the boundary quietly passing because a package was renamed
    # and the rule table now points at nothing.
    for package in FORBIDDEN:
        assert (REPO_ROOT / package).is_dir(), f"declared package {package}/ is missing"
        assert any(iter_python_modules(package)), f"{package}/ contains no modules to check"
