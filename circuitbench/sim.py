"""Run ngspice on a parsed netlist.

Safety: the deck is rebuilt from parsed components (Netlist.to_spice). Raw model
text never reaches ngspice, so a model cannot slip in `.control` / `shell` /
`.include` lines. ngspice also runs in an empty temp directory with a timeout.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .netlist import Netlist

_LINE = re.compile(r"^\s*([\w#()]+)\s*=\s*([-+0-9.eE]+)\s*$")
_WARN = re.compile(r"^(warning|error)\b.*", re.IGNORECASE)


@dataclass
class OpResult:
    ok: bool
    voltages: dict[str, float] = field(default_factory=dict)  # node -> volts
    currents: dict[str, float] = field(default_factory=dict)  # source -> amps
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def ngspice_available() -> bool:
    return shutil.which("ngspice") is not None


def run_op(nl: Netlist, timeout: float = 10.0) -> OpResult:
    """DC operating point. ok=False if it can't run or ngspice reports an error."""
    if not nl.components:
        return OpResult(False, error="empty netlist")
    if any(c.unknown_value for c in nl.components):
        return OpResult(False, error="netlist has a missing value")
    deck = nl.to_spice("op") + ".control\nop\nprint all\n.endc\n.end\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "deck.cir"
        path.write_text(deck)
        try:
            proc = subprocess.run(
                ["ngspice", "-b", str(path)], cwd=tmp, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return OpResult(False, error="timeout")
    res = OpResult(ok=True)
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if m := _LINE.match(line):
            key, val = m.group(1).lower(), float(m.group(2))
            if key.endswith("#branch"):
                res.currents[key.removesuffix("#branch")] = val
            else:
                res.voltages[key.removeprefix("v(").removesuffix(")")] = val
        elif w := _WARN.match(line.strip()):
            res.warnings.append(w.group(0))
    if not res.voltages:
        res.ok = False
        res.error = "no operating point produced"
    elif any(w.lower().startswith("error") for w in res.warnings):
        res.ok = False
        res.error = "ngspice reported an error"
    return res


def voltages_match(a: OpResult, b: OpResult, rtol: float = 1e-3, atol: float = 1e-6) -> bool:
    """Do the two circuits produce the same set of node voltages (names ignored)?

    A WEAK check on purpose: different circuits can give the same voltages (e.g.
    a divider replaced by a single source of the output voltage). It is reported
    for comparison and to show why it can't be the main reward.
    """
    if not (a.ok and b.ok):
        return False
    va, vb = sorted(a.voltages.values()), sorted(b.voltages.values())
    if len(va) != len(vb):
        return False
    return all(abs(x - y) <= atol + rtol * max(abs(x), abs(y)) for x, y in zip(va, vb))
