"""The BPG0 population system and the fixed fitting and evaluation datasets."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Var:
    name: str
    desc: str
    """The dataset's own `symbol_descs` entry, word for word: the scientist is
    told what SR-Scientist's agent is told."""


@dataclass(frozen=True)
class System:
    id: str
    output: Var
    inputs: tuple[Var, ...]
    box: tuple[tuple[float, float], ...]
    """Per input, the range the table and the held-out points are drawn from."""
    beyond: tuple[tuple[float, float], ...]
    """Per input, the dataset's out-of-range region."""
    f: Callable[..., float]

    def __call__(self, *x: float) -> float:
        return float(self.f(*x))

    def inside(self, x: list[float]) -> bool:
        return all(lo <= v <= hi for v, (lo, hi) in zip(x, self.box))


def _bpg0(t: float, P: float) -> float:
    return (
        0.9539969835279999 * (1 - P / 96.90688297671034) * P
        + 0.9539969835279999 * P**0.333333333333333
    )


SYSTEMS: dict[str, System] = {
    s.id: s
    for s in [
        System(
            id="BPG0",
            output=Var("dP_dt", "Population growth rate"),
            inputs=(Var("t", "Time"), Var("P", "Population at time t")),
            box=((1.0, 54.1), (1.0, 101.4)),
            beyond=((54.11, 60.0), (101.3, 101.4)),
            f=_bpg0,
        ),
    ]
}


HELDOUT_FILE = Path(__file__).with_name("heldout.json")
DATA_FILE = Path(__file__).with_name("data.json")


def _points(path: Path, system: System) -> list[tuple[list[float], float]]:
    rows = json.loads(path.read_text())[system.id]
    names = [v.name for v in system.inputs]
    return [([row[n] for n in names], row[system.output.name]) for row in rows]


def heldout(system: System) -> list[tuple[list[float], float]]:
    """The system's held-out points, as (inputs, output) pairs."""
    return _points(HELDOUT_FILE, system)


def data(system: System) -> list[tuple[list[float], float]]:
    """The scientist's table of the system, as (inputs, output) pairs."""
    return _points(DATA_FILE, system)
