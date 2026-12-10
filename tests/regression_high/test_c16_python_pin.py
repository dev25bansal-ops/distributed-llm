"""Regression tests for HIGH fix C16: python version pin must be bounded.

History: the pin was ``>=3.10`` with no upper bound, which admitted
Python 3.14 while that interpreter's environment was broken (M1) —
installs resolved fine and then failed at import. The fix then pinned
``<3.13``, but that premise expired: M1 is fixed and 3.14 is verified
end-to-end (full test suite + live MI300X inference on 3.14).

The durable invariant this test locks in, independent of which specific
versions are currently admitted:

  1. ``requires-python`` has BOTH a floor and a cap — an unbounded spec
     admits the next broken interpreter sight-unseen, which is the
     original C16 defect.
  2. The floor is the oldest version the project supports (>=3.11).
  3. The running interpreter is inside the declared band (the band is
     derived from the spec, not hardcoded).
"""

from __future__ import annotations

import re
import sys

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


def _spec_bounds() -> tuple[tuple[int, int], tuple[int, int]]:
    """Parse (floor, cap) (major, minor) bounds from requires-python."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    spec = data["project"]["requires-python"]
    floor_m = re.search(r">=\s*(\d+)\.(\d+)", spec)
    cap_m = re.search(r"<\s*(\d+)\.(\d+)", spec)
    assert floor_m, f"requires-python has no >= floor: {spec!r}"
    assert cap_m, f"requires-python has no < cap (unbounded above): {spec!r}"
    floor = (int(floor_m.group(1)), int(floor_m.group(2)))
    cap = (int(cap_m.group(1)), int(cap_m.group(2)))
    return floor, cap


@pytest.mark.skipif(tomllib is None, reason="tomllib unavailable")
def test_requires_python_is_bounded():
    floor, cap = _spec_bounds()
    # Floor is the project's supported minimum; cap must sit strictly
    # above it (a cap at/below the floor would admit nothing).
    assert floor == (3, 11)
    assert cap > floor


@pytest.mark.skipif(tomllib is None, reason="tomllib unavailable")
def test_current_interpreter_within_supported_range():
    floor, cap = _spec_bounds()
    current = (sys.version_info.major, sys.version_info.minor)
    assert floor <= current < cap, (
        f"running interpreter {current} is outside the declared "
        f"requires-python band [{floor}, {cap}) — either the pin or the "
        f"verification environment is wrong"
    )
