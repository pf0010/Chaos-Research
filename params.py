"""The one place a run parameter is defined.

Every parameter a sweep can vary is described once here: the short key that
names files, the run_control.py flag that sets it, how it is written into a
filename, and how it is shown to a reader. Filenames, the sweep csv, the
manifest and the figure captions all derive from this table, so adding a
parameter is a single edit rather than four consistent ones.

Filenames built from it look like

    T100p0_la1p000_lam0p100_reg-on_int-rk4.png

Fixed decimal places so a directory sorts in numeric order, `p` instead of `.`
so the name survives \\includegraphics, and an explicit token for every value so
`int-euler` is distinguishable from a run that predates the flag.

Nothing here imports torch or matplotlib; sweep.py leans on that.
"""

import itertools
import math
from dataclasses import dataclass
from typing import Any, Callable

DEFAULT_EFFORT_WEIGHT = 0.07
# per window. A sliding window has about 221 of them per Lyapunov time, so this
# spends what 600 iterations per back-to-back window used to
DEFAULT_ITERS = 3

TRUE_WORDS = {"1", "true", "on", "yes"}
FALSE_WORDS = {"0", "false", "off", "no"}


def decimal_tag(value, places=3):
    """0.1 -> '0p100'. Fixed width sorts; no dot keeps LaTeX happy."""
    return f"{float(value):.{places}f}".replace(".", "p")


def _decimal(places):
    return lambda value: decimal_tag(value, places)


def parse_bool(text):
    lowered = str(text).strip().lower()

    if lowered in TRUE_WORDS:
        return True
    if lowered in FALSE_WORDS:
        return False

    # a numeric axis (`--sweep rk4=0:1:1`) arrives as a float
    try:
        return bool(float(lowered))
    except ValueError:
        raise ValueError(f"expected a boolean, got {text!r}") from None


def _optional(parse):
    """Let None -- written to the csv as an empty cell -- mean "not set"."""

    def parse_or_none(text):
        if text is None or str(text).strip() in ("", "None"):
            return None

        return parse(text)

    return parse_or_none


@_optional
def _parse_vector(text):
    if isinstance(text, (list, tuple)):
        return tuple(float(c) for c in text)

    return tuple(float(part) for part in str(text).split("|"))


@dataclass(frozen=True)
class Param:
    name: str  # canonical: the csv column and the run_control.py dest
    key: str  # short: what appears in a filename
    flag: str  # run_control.py's short flag (for a bool, the one that flips it)
    label: str  # for captions and axis titles
    default: Any
    parse: Callable[[Any], Any]  # text -> value, for the cli and the csv
    fmt: Callable[[Any], str]  # value -> filename token body
    show: Callable[[Any], str] = str  # value -> caption text
    sweepable: bool = True
    # set by the flag's presence, not by a value. Which way the flag pushes is
    # the default's business: -npe turns the penalty off, -euler turns rk4 off
    is_flag: bool = False
    nargs: int = 1
    # whether a sweep can vary this *within* one batched training run. Only a
    # parameter that leaves the shape of the computation alone can: it rides
    # along as a per-element tensor. Anything that changes the step count or
    # the integrator splits the grid into separate runs instead.
    batchable: bool = False
    # whether a smaller value is a prefix of the run at a larger one. Such a
    # parameter costs neither a group nor a lane: the lane is trained once, to
    # the largest value in its group, and every other value is read off it
    nested: bool = False


PARAMS = (
    Param(
        "initial_condition",
        "ic",
        "-ic",
        "initial condition",
        # None is a random start on the attractor, drawn from `seed`; a run
        # writes the start it drew back here, so a finished run always says
        # where it began
        None,
        _parse_vector,
        lambda v: "-".join(decimal_tag(c) for c in v),
        show=lambda v: f"({','.join(f'{c:.4g}' for c in v)})",
        nargs=3,
        # an ensemble of starts costs one run, not one run each: training.py
        # already expands state0 to (batch, 3), which is a no-op when the
        # caller hands it one start per lane, and the evaluation rollout
        # broadcasts the same way
        batchable=True,
    ),
    Param(
        "seed",
        "seed",
        "-seed",
        "random-start seed",
        # None draws one from entropy; the run records the one it drew
        None,
        _optional(lambda v: int(float(v))),
        lambda v: f"{int(v):d}",
        # a start per lane, like initial_condition, so an ensemble of random
        # starts is one batched run
        batchable=True,
    ),
    Param(
        "learning_rate",
        "lr",
        "-lr",
        "learning rate",
        0.05,
        float,
        _decimal(4),
        batchable=True,
    ),
    Param(
        "lookahead",
        "la",
        "-la",
        "lookahead window (Lyapunov times)",
        1.0,
        float,
        _decimal(3),
        # a shorter window rides along a longer one: every lane integrates to
        # the longest window in the batch and its loss is masked back to its
        # own. The extra steps are free -- see kernels.py on how little of the
        # GPU a grid this size occupies -- and max() beats sum()
        batchable=True,
    ),
    Param(
        "duration",
        "T",
        "-T",
        "run duration (Lyapunov times)",
        100.0,
        float,
        _decimal(1),
        # a receding-horizon run to 9 Lyapunov times is the start of the run
        # to 10, so a sweep over it trains the longest one only
        nested=True,
    ),
    Param(
        "stride",
        "st",
        "-st",
        "window stride (steps)",
        1,
        lambda v: int(float(v)),
        lambda v: f"{int(v):d}",
    ),
    Param(
        "iters",
        "iters",
        "-i",
        "training iterations per window",
        DEFAULT_ITERS,
        lambda v: int(float(v)),
        lambda v: f"{int(v):d}",
    ),
    Param(
        "effort_weight",
        "lam",
        "-lam",
        "λ (control-effort penalty)",
        DEFAULT_EFFORT_WEIGHT,
        float,
        _decimal(3),
        batchable=True,
    ),
    Param(
        "penalize_effort",
        "reg",
        "-npe",
        "effort penalty",
        True,
        parse_bool,
        lambda v: "on" if v else "off",
        show=lambda v: "on" if v else "off",
        is_flag=True,
    ),
    Param(
        "rk4",
        "int",
        "-euler",
        "integrator",
        True,
        parse_bool,
        lambda v: "rk4" if v else "euler",
        show=lambda v: "on" if v else "off",
        is_flag=True,
    ),
)

BY_NAME = {param.name: param for param in PARAMS}
BY_KEY = {param.key: param for param in PARAMS}
SWEEPABLE = [param.name for param in PARAMS if param.sweepable]
BATCHABLE = [param.name for param in PARAMS if param.batchable]
NESTED = [param.name for param in PARAMS if param.nested]
# what a batched run has to hold fixed, and so what sweep.py groups the grid by
SHAPING = [
    param.name for param in PARAMS if not param.batchable and not param.nested
]
# what a sweep measured, written after the parameters in every csv row: the
# fraction of time x > 0, and the time average of |u| that bought it
RESULT_COLUMNS = ("success", "mean_abs_u")
# names a parameter used to go by. Sweeps from before a rename carry the old
# name in their csv header and manifest, so readers map it through here
RENAMED = {
    "train_horizon": "lookahead",
    "th": "lookahead",
    "plot_horizon": "duration",
    "ph": "duration",
}


def resolve(name):
    """Accept either the canonical name or the short key."""
    name = name.strip()
    name = RENAMED.get(name, name)

    if name in BY_NAME:
        return BY_NAME[name]
    if name in BY_KEY:
        return BY_KEY[name]

    known = ", ".join(f"{p.name} ({p.key})" for p in PARAMS)
    raise SystemExit(f"unknown parameter {name!r}; known parameters: {known}")


def defaults():
    return {param.name: param.default for param in PARAMS}


def run_values(**overrides):
    """A full parameter dict: the defaults with whatever the caller knows."""
    values = defaults()
    values.update({k: v for k, v in overrides.items() if v is not None})

    return values


def token(name, value):
    param = BY_NAME[name]
    text = param.fmt(value)
    # a word value gets a dash so `reg-on` reads; a number doesn't need one,
    # since the first digit already marks where the key ends
    separator = "" if text[:1].isdigit() else "-"

    return f"{param.key}{separator}{text}"


def stem(values, keys):
    """'la1p000_lam0p100' — the filename body for one run.

    `keys` is what varies across the batch this run belongs to; anything held
    constant stays out of the name and goes in the sweep manifest instead.
    Sorted by short key, so the same parameter set always yields one name.
    """
    keys = [k if k in BY_NAME else resolve(k).name for k in keys]
    missing = [k for k in keys if k not in values]

    if missing:
        raise KeyError(f"no value for {', '.join(missing)}")

    # an unset value names nothing: a run from a given start has no seed
    keys = [k for k in keys if values[k] is not None]

    ordered = sorted(keys, key=lambda name: BY_NAME[name].key)

    return "_".join(token(name, values[name]) for name in ordered) or "run"


def shown(values, names=None):
    """{name: caption text} in registry order, for settings_caption."""
    names = names if names is not None else [p.name for p in PARAMS]

    return {
        name: BY_NAME[name].show(values[name])
        for name in names
        if values.get(name) is not None
    }


def csv_value(name, value):
    param = BY_NAME[name]

    if value is None:
        return ""
    if param.nargs > 1:
        return "|".join(str(c) for c in value)
    if param.is_flag:
        return int(bool(value))

    return value


def resolve_start(values):
    """Where a run begins: (start, seed), the seed None for a given start.

    A given initial_condition wins as it is. Otherwise the start is a random
    point on the attractor drawn from `seed`, and a missing seed is drawn from
    entropy first, so the one returned always reproduces the start.
    """
    given = values.get("initial_condition")
    seed = values.get("seed")

    if given is not None and seed is not None:
        raise SystemExit(
            "initial_condition and seed both set a start; give one or the other"
        )

    if given is not None:
        return tuple(float(c) for c in given), None

    # imported here so params.py stays free of torch
    import numpy as np

    from lorenz import random_attractor_state

    seed = draw_seed() if seed is None else seed

    return random_attractor_state(np.random.default_rng(seed)), seed


def law_seed(seed):
    """The seed a run's first law is drawn from: its start's.

    A run from a given start has no seed and takes 0, so it too begins from the
    same law every time, and an ensemble of given starts shares one.
    """
    return 0 if seed is None else int(seed)


def draw_seed():
    """A fresh seed, small enough to read off a caption and type back in."""
    import numpy as np

    return int(np.random.SeedSequence().entropy % 2**31)


def frange(start, stop, step):
    """Inclusive of stop, with a tolerance so 0.15 isn't dropped by float error.

    The tolerance is a billionth of a step, not a share of one: anything
    looser lets a range whose span is not a whole number of steps run past its
    stop, and `0:0.5:0.2` would train 0.6.
    """
    if step <= 0:
        raise SystemExit(f"step must be positive, got {step}")

    count = math.floor((stop - start) / step + 1e-9)

    return [round(start + n * step, 6) for n in range(count + 1)]


def parse_range(text, spec):
    """'0.05:0.15:0.01' -> the inclusive list of values it names."""
    parts = text.split(":")

    if len(parts) != 3:
        raise SystemExit(f"expected start:stop:step, got {text!r} in {spec!r}")

    try:
        start, stop, step = (float(part) for part in parts)
    except ValueError:
        raise SystemExit(f"non-numeric range in {spec!r}") from None

    return frange(start, stop, step)


def parse_vector_axis(rhs, nargs, spec):
    """'0:0.5:0.1|1|1.05,2|0|0.5' -> the list of vectors it names.

    A component is either a number or a start:stop:step range, and the ranges
    within one vector are taken as a product, so a line -- or a plane -- drawn
    through state space is a single axis rather than one axis per component.
    Commas join independent vectors, so a handful of literal starts and a swept
    line can be asked for together.
    """
    values = []

    for part in rhs.split(","):
        if not part.strip():
            continue

        components = part.split("|")

        if len(components) != nargs:
            raise SystemExit(
                f"expected {nargs} components separated by | in {part!r}, "
                f"got {len(components)}"
            )

        try:
            spans = [
                parse_range(component, spec)
                if ":" in component
                else [float(component)]
                for component in components
            ]
        except ValueError:
            raise SystemExit(f"non-numeric component in {part!r}") from None

        values.extend(itertools.product(*spans))

    return values


def parse_axis(spec):
    """'lam=0.05:0.15:0.01', 'rk4=0,1' or 'ic=0:0.5:0.1|1|1.05' -> (name, values)."""
    name, sep, rhs = spec.partition("=")

    if not sep or not rhs.strip():
        raise SystemExit(f"expected NAME=SPEC, got {spec!r}")

    param = resolve(name)

    if not param.sweepable:
        raise SystemExit(f"{param.name} cannot be swept")

    # a vector parameter spells out its own components, so a colon inside one
    # of them is a range over that component, not over the parameter
    if param.nargs > 1:
        values = parse_vector_axis(rhs, param.nargs, spec)
    else:
        raw = (
            parse_range(rhs, spec)
            if ":" in rhs
            else [part for part in rhs.split(",") if part.strip()]
        )

        try:
            values = [param.parse(value) for value in raw]
        except ValueError as err:
            raise SystemExit(f"bad value in {spec!r}: {err}") from None

    if not values:
        raise SystemExit(f"{spec!r} produced no values")

    # a grid point asked for twice is trained twice and drawn over itself; the
    # tag check below would catch it, but blaming the formatter would be a lie
    if len(set(values)) != len(values):
        raise SystemExit(f"{spec!r} names the same value more than once")

    # a range that steps past its own resolution would name two runs the same
    tags = [param.fmt(value) for value in values]

    if len(set(tags)) != len(tags):
        raise SystemExit(
            f"{spec!r} has values that format to the same filename token "
            f"(e.g. {sorted(t for t in tags if tags.count(t) > 1)[0]}); "
            f"widen the step or give {param.name} more decimal places in params.py"
        )

    return param.name, values
