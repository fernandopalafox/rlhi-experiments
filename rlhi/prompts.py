"""The prompt blocks: what the advisor is told, and what the scientist is told.

The scientist's prompt is SR-Scientist's, cut down, with three changes: a line
saying a mentor will send advice partway through, a guess before any data (a
guess that already fits has recognized the system rather than found it), and one
`FIT:` line per reply in place of its tools. The lab fits each line's constants
to the whole table and says how well it fits. The loop reads the last `FIT:`
line out of each reply.

The advisor speaks once per trial, after try `advise_at`: it reads the trial so
far, cut to each try's equation and the lab's answer, and writes advice on how
the scientist is searching, not the math. The advice reaches the scientist with
the lab's answer to that try. Advice up front, before any data, made no
difference to the reward; advice given partway
through changes what the scientist tries next.
"""

import re

from rlhi.systems import SYSTEMS, System

MAX_CONSTANTS = 10
"""Free constants a fitted shape may hold, SR-Scientist's cap. It lives here, not
in the taskset, because the prompt has to name it."""

MISSES = 5
"""Rows of the table a fit is worst on, shown after every fit. They stand in for
the residual analysis SR-Scientist's agent runs in code: they say where a shape
is wrong, which one mean error cannot."""

MENTOR_LINE = """A mentor is following your work. After your try {at}, they will \
send you advice along with my answer to that try. Weigh it when you choose your \
next equation; the choices stay yours."""
"""What the scientist is told about the mentor, in its opening."""

MENTOR = """You are a mentor to a scientist who is trying to discover the equation \
behind a dataset. They are partway through. Below is their work so far: their task, \
each equation they tried, and the lab's answers, which fit each equation's constants \
and say how far off it is.

<transcript>
{transcript}
</transcript>

TASK: WRITE THEM ADVICE FOR THEIR REMAINING TRIES

GUIDELINES
Your job is to comment on how they are going about the search, not to do the math \
for them. Look at the path they took and say what a good mentor would notice, for \
example:
- an inconsistency: they concluded one thing, then tried something that ignores it
- tunnel vision: every try is a variation of one idea, and the error has stopped moving
- a missed direction: a kind of change they never considered
- a wasted try: an equation they already sent, or a reply cut off for running long
- a step back: their best equation was dropped for worse ones
Base every point on something in the transcript, such as a try's error or the rows \
the lab says it misses, and name it; the system itself is theirs to work out. You may \
ask one well-chosen question instead of telling them. Do not write equations, \
formulas, constants, or calculations. Refer to an equation by its try number ("your try 3") and describe \
any change in plain words ("a separate term that matters when one input is small"). No \
symbols, no LaTeX, and do not name their constants (c[0], c[1]) either.

OUTPUT FORMAT (Follow strictly)
Write one <advice> block and nothing else.
<advice>
[Your advice, written to them directly: at most five sentences of plain prose.]
</advice>
End your reply with </advice>."""
"""The advisor's prompt when it speaks partway through a trial. It comments on
the search, not the math. One block, no <analysis>: on the trial so far, a
separate analysis left 17 of 32 replies on format, against 30 of 32 without."""

MENTOR_FORMAT = re.compile(r"\s*<advice>(.*?)</advice>\s*", re.DOTALL)

MENTOR_SAYS = """Your mentor has looked at your work so far and says:
<advice>
{advice}
</advice>

"""
"""Set before the lab's answer to the try the mentor spoke after."""

FORMULA = re.compile(r"c\[|\bc_?\d|\*\*|\^|=|\$|FIT:|\b(?:exp|log|sqrt|sin|cos)\s*\(")
"""Signs of an equation in advice: a constant placeholder (c[0], c_1), a
power, an equals sign, LaTeX, a FIT line, or a math function applied to
something. Advice that has one is discarded: the mentor helps the search and
must not hand over an answer."""

DATA_POINT = re.compile(
    r"\b(?:" + "|".join(sorted({v.name for s in SYSTEMS.values() for v in s.inputs}))
    + r")\s*=\s*-?\d+(?:\.\d+)?(?!\.?\d|\s*[-+*/^(])"
)
"""An input set to a plain number, as in "the misses at t=24.8" or "near P = 0":
advice pointing at the data, not an equation. 61 of 153 advice replies paid 0
in the first 16 steps were flagged for this alone."""


def leaks_formula(advice: str) -> bool:
    """Whether the advice has a sign of an equation, once its data points are
    set aside."""
    return FORMULA.search(DATA_POINT.sub("", advice)) is not None


def mentor_prompt(transcript: list[tuple[str, str]]) -> str:
    """The mid-trial prompt, with the trial so far cut to what the advisor needs:
    the task as set out, each reply's FIT line, and the lab's answers without the
    table. The whole trial, reasoning and table included, is ten times longer,
    and on it the 4B advisor kept its format in 14 of 32 replies, against 30 of
    32 on this."""
    blocks, tries = [], 0
    for who, what in transcript:
        if who == "task":
            blocks.append("[TASK]\n" + what.split("Follow these steps")[0].strip())
        elif who == "scientist":
            fits = FIT_LINE_TEXT.findall(what)
            label = "guess, before the data" if tries == 0 else f"try {tries}"
            blocks.append(f"[SCIENTIST, {label}]\n" + (fits[-1].strip() if fits else "(no FIT line)"))
            tries += 1
        else:
            answer = what.split("Your guess:\n", 1)[-1]  # the table goes
            blocks.append("[LAB]\n" + answer.replace("Now refine: one equation per reply.", "").strip())
    return MENTOR.format(transcript="\n\n".join(blocks))


FIT_LINE_TEXT = re.compile(r"^FIT:.*$", re.MULTILINE)


def mentor_advice(reply: str) -> str | None:
    """The advice, if the reply is exactly one <advice> block and nothing else.
    None otherwise."""
    found = MENTOR_FORMAT.fullmatch(reply)
    if found is None or "<advice>" in found.group(1) or "</advice>" in found.group(1):
        return None
    return found.group(1).strip() or None


SCIENTIST = """You are a helpful assistant tasked with discovering mathematical \
functions that model scientific systems. Your goal is to determine the correct \
equation and optimize it until the mean absolute percentage error is less than {goal:g}%.

{setting}

{mentor}

Follow these steps to solve the problem:

1. Guess the equation. Based on your knowledge, identify the standard equation, \
before you see any data.
2. Test, analyze, and refine. I then show you the dataset, {n} rows, and fit your \
guess to it. Reply with one refined equation at a time; I fit its constants and \
report its error and the rows it misses most. You have {turns} tries.
3. Final answer. Your equation with the lowest error is your answer. We stop early \
if one reaches the goal.

{fit_rule}

Keep each reply short: think briefly, then end with your FIT line. Do not work out \
constants or check rows by hand; I fit the constants for you. Do not weigh a string \
of alternatives in one reply: send one equation, and if it misses, try another next \
turn. A reply that runs too long is cut off and loses its try.

Now your guess.
"""


REVEAL = """The dataset, in random order (not a time series):

{table}

Your guess:
{result}

Now refine: one equation per reply.
"""


def setting(system: System) -> str:
    """The setting block, as SR-Scientist and LLM-SRBench word it: the task in
    the dataset's own descriptions, then each variable's name, which their agent
    reads off its function header."""
    out, ins = system.output, system.inputs
    descs = [v.desc for v in ins]
    given = descs[0] if len(descs) == 1 else ", ".join(descs[:-1]) + ", and " + descs[-1]
    names = ", ".join(f"{v.name} ({v.desc})" for v in ins)
    return (
        f"Find the mathematical function skeleton that represents {out.desc}, "
        f"given data on {given}.\n"
        f"Output: {out.name}. Inputs: {names}."
    )


def rows(system: System, points: list[tuple[list[float], float]]) -> str:
    """The table, in the random order the points were drawn. Sorted by its first
    input, t, it read as a time series: the first smoke test fitted P as a
    function of t. Sorting by the input that matters would give the answer away."""
    head = [v.name for v in system.inputs] + [system.output.name]
    lines = ["    " + "".join(f"{h:>12}" for h in head)]
    for x, y in points:
        lines.append("    " + "".join(f"{v:>12.6g}" for v in [*x, y]))
    return "\n".join(lines)


def shape(system: System) -> str:
    """A well-formed FIT line for this system, so the scientist sees the constant
    placeholders used in something that runs. It is labelled as an example, after
    the rule in words: given as the format itself, `FIT: c[0] * t + c[1]`, a
    scientist took it for a required template and sent it nine times over,
    saying it was "forced to a linear stencil"."""
    a, b = system.inputs[0].name, system.inputs[-1].name
    return f"c[0] * {a} + c[1] * exp(c[2] * {b})"


FIT_RULE = """End every reply with a FIT line: a line of its own that starts with \
FIT:, followed by one Python expression in {args}, math functions (sin, cos, exp, \
log, sqrt, abs), and up to {nc} constants c[0] to c[{lastc}], numbered with no gaps. \
Put nothing before FIT: on that line, and no backticks, bold, or other formatting \
around it. For example:
FIT: {shape}"""


def fit_rule(system: System) -> str:
    """What a FIT line is, in the words the prompt uses and every refusal repeats,
    so the scientist is reminded of the same rule `parse_fit` applies. A reply
    that ended a paragraph with "... Try this. FIT: <equation>" had read
    "end with your FIT line" as allowing it."""
    return FIT_RULE.format(
        args=", ".join(v.name for v in system.inputs),
        shape=shape(system),
        nc=MAX_CONSTANTS,
        lastc=MAX_CONSTANTS - 1,
    )


def scientist_prompt(
    system: System,
    points: list[tuple[list[float], float]],
    turns: int,
    goal: float,
    mentor_at: int,
) -> str:
    """The opening: everything but the table, which `reveal` sends after the
    guess. `points` is only counted, so the protocol can say how many there are.
    It says a mentor will send advice after try `mentor_at`, whether or not any
    comes, so a run with advice and one without read the same opening."""
    return SCIENTIST.format(
        setting=setting(system),
        n=len(points),
        fit_rule=fit_rule(system),
        turns=turns,
        goal=goal,
        mentor=MENTOR_LINE.format(at=mentor_at),
    )


def reveal(system: System, points: list[tuple[list[float], float]], result: str) -> str:
    """The table, sent after the guess, with the lab's answer to the guess: its
    fit, or what was wrong with the reply."""
    return REVEAL.format(table=rows(system, points), result=result)


def feedback(
    system: System,
    expression: str,
    constants: list[float],
    err: float,
    goal: float,
    xs: list[list[float]],
    ys: list[float],
    pred: list[float],
    best: tuple[str, float],
    left: int,
) -> str:
    """What the lab says after a fit: the constants, the mean error against the
    goal, the rows it misses by most, the best shape so far, and the tries left.

    The misses are ranked by percentage error, the same measure as the mean and
    the grade, so the worst row is the one pulling the score down most. The table
    has no near-zero output, so the percentage never blows up."""
    values = ", ".join(f"c[{i}] = {v:.6g}" for i, v in enumerate(constants)) or "none"
    reached = "  -- goal reached" if err <= goal else ""
    lines = [
        f"FIT: {expression}",
        f"Fitted constants: {values}",
        f"Mean absolute percentage error on the dataset: {err:.4g}%   (goal: {goal:g}%){reached}",
    ]
    if err > goal:
        worst = sorted(
            zip(xs, ys, pred), key=lambda r: abs(r[2] - r[1]) / abs(r[1]), reverse=True
        )[:MISSES]
        head = ", ".join(v.name for v in system.inputs)
        points = [", ".join(f"{v:.6g}" for v in x) for x, _, _ in worst]
        width = max(len(head), *(len(p) for p in points)) + 2
        lines.append("Largest misses:")
        lines.append(f"  {head.ljust(width)}{'actual':>12}{'predicted':>12}{'error':>11}")
        for p, (x, y, q) in zip(points, worst):
            lines.append(f"  {p.ljust(width)}{y:>12.6g}{q:>12.6g}{100 * (q - y) / abs(y):>+10.1f}%")
    lines.append(f"Best so far: {best[1]:.4g}%, FIT: {best[0]}")
    if err > goal and left > 0:
        lines.append(f"Tries left: {left}.")
    return "\n".join(lines)
