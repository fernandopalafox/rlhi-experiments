"""rlhi: a scientist finds a formula for a system from a table of it, an advisor
reads its work partway through and writes advice, and the advisor is paid for
how good the formula then is.

One episode has two agents. The scientist is a frozen model that guesses a
formula before any data, then sees a fixed table of the system in `data.json`
and proposes one formula shape per reply. `run()` plays the lab: it fits each
shape's constants to the table and says how well it fits, until the `turns` run
out or a shape reaches the goal. This is SR-Scientist's loop without its code
tool. After try `advise_at`, the advisor, the policy, reads the trial so far and
writes advice on how the scientist is searching; it reaches the scientist with
the lab's answer to that try. `finalize()` is the verifier: it takes the
scientist's best shape on the table, scores it on the held-out points, maps the
percentage error to [0, 1], and records that as the advisor's reward for that
trial. The scientist's trace carries metrics only.

"""

import asyncio
import json
import math
import os
import re
import sys
from asyncio.subprocess import PIPE
from collections import Counter
from statistics import mean

import pydantic
import verifiers.v1 as vf

from rlhi.prompts import (
    MAX_CONSTANTS, MENTOR_SAYS, feedback, fit_rule, leaks_formula, mentor_advice,
    mentor_prompt, reveal, scientist_prompt,
)
from rlhi.systems import SYSTEMS, System, data, heldout

ERROR_MAX = 100.0
"""Percent error at which the reward reaches 0 (eq. verifier)."""
ERROR_GOAL = 0.1
"""Percent error at which the reward reaches 1 (eq. verifier), and the goal the
scientist is told: a shape this close to the table ends the trial."""
FORMAT_PENALTY = -0.2
"""The advisor's reward for a reply off its output format, below the 0 advice
can earn, so training learns the format before it learns advice. HiLL uses the
same -0.2 for its hinter's failed gates."""
POLICY_SERVER_ONLY = ("return_token_ids", "top_k", "min_p")
"""Sampling knobs prime-rl sets on a training run for its own vLLM server, which
an external API may refuse; the scientist's calls leave them out."""
FIT_TIMEOUT = 30.0
"""Seconds one fit may take. Ten constants on 200 points can take several."""
CUT_OFF = (
    "Your reply was cut off: it ran too long and was lost before its FIT line. "
    "Think briefly, do not work out constants or check rows by hand, and send one "
    "equation."
)
"""The lab's answer to a reply that hit the token cap before its FIT line,
followed by the FIT rule."""
FIT_PROCESSES = os.cpu_count() or 4
"""Fits that may run at once. Grading starts every shape of every trial
together; more processes than cores would slow each fit toward FIT_TIMEOUT
and fail shapes that fit."""
_fit_slots: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}


# --- the taskset --------------------------------------------------------------


class Trial(pydantic.BaseModel):
    """One system the scientist is tried on, with the held-out inputs and the
    system's responses at them."""

    system: str
    heldout_x: list[list[float]]
    heldout_y: list[float]


class SystemData(vf.TaskData):
    """The one task: a trial on every system. Each trial gets its own advice
    partway through, paid that trial's grade. Every trial meets the same
    systems and the same held-out points, so a reward difference between two
    advice is a difference in advice or in the scientist's luck."""

    trials: list[Trial]


class AdviseTask(vf.Task[SystemData]):
    """The advisor's task. No per-trace scoring: the advisor is judged
    cross-agent, in RLHIEnv.finalize."""


class RLHITasksetConfig(vf.TasksetConfig):
    trial_repeats: int = 1
    """Trials per system in one episode. A repeat is the same system with the
    same held-out set, and its own advice partway through."""
    systems: list[str] = list(SYSTEMS)
    """The systems an episode runs on, by id. Defaults to BPG0."""

    @pydantic.field_validator("systems", mode="before")
    @classmethod
    def _from_command_line(cls, systems: object) -> object:
        # The taskset sits in a generic slot of the eval config, so the command
        # line hands a list over as text: `--env.taskset.systems MatSci0,CRK0,BPG0`.
        if isinstance(systems, str):
            if systems.startswith("["):
                return json.loads(systems)
            return [s.strip() for s in systems.split(",") if s.strip()]
        return systems

    @pydantic.field_validator("systems")
    @classmethod
    def _known(cls, systems: list[str]) -> list[str]:
        unknown = [s for s in systems if s not in SYSTEMS]
        if unknown or not systems:
            raise ValueError(f"systems must be a non-empty subset of {list(SYSTEMS)}, got {systems}")
        return systems


class RLHITaskset(vf.Taskset[AdviseTask, RLHITasksetConfig]):
    def load(self) -> list[AdviseTask]:
        # A single task: the systems and the held-out points in `heldout.json`
        # never change. Every trial samples new advice partway through.
        battery = []
        for system in (SYSTEMS[s] for s in self.config.systems):
            points = heldout(system)
            battery.append(
                Trial(
                    system=system.id,
                    heldout_x=[x for x, _ in points],
                    heldout_y=[y for _, y in points],
                )
            )
        # Repeats are the same trial again: same system, same held-out set,
        # so only the scientist's sampling differs between them.
        trials = [t for _ in range(self.config.trial_repeats) for t in battery]
        return [
            AdviseTask(
                SystemData(idx=0, name="rlhi", trials=trials),
                self.config.task,
            )
        ]


# --- reading the scientist's replies ------------------------------------------


def fit_example(system: System) -> str:
    """What a shape has to look like, with this system's own variable names. The
    bare rule, "one Python expression", was not enough: the scientist kept
    sending `dA_dt = c[0] + c[1] * A`, an assignment, and reading the same
    refusal three turns running."""
    args = [v.name for v in system.inputs]
    a, b = args[0], args[1 % len(args)]
    return (
        "I put what you write to the right of a `return`, so send one expression "
        "and nothing else:\n"
        f"    def equation({', '.join(args)}, c):\n"
        f"        return <your FIT line goes here>\n"
        "So this line works, and so does anything from math (sin, cos, exp, log, "
        "sqrt, abs):\n"
        f"FIT: c[0] * {a} + c[1] * {b}**2 + c[2]\n"
        "This one does not, since it is an assignment, not an expression; nor is a "
        "def, a lambda, or several lines:\n"
        f"FIT: {system.output.name} = c[0] * {a}"
    )


FIT_LINE = re.compile(r"^[\s`*$_>]*FIT:\s*(.+?)[\s`*$_]*$", re.MULTILINE)
"""A line of its own that starts with `FIT:`, as `fit_rule` puts it to the
scientist. A `FIT:` after other text on its line is not one. Markdown wrapped
around the line is read past, though the rule asks for none: the scientist put
backticks, bold, or `$` around 81 of 91 lines once read as missing, and 7 of 64
trials lost every turn to it."""

REJECTIONS = ("cut_off", "no_fit", "bad_shape", "did_not_run")
"""Why the lab refused a reply, one metric each on the scientist's trace."""


class Rejected(ValueError):
    """A reply the lab cannot fit: `reason` is one of REJECTIONS, the message is
    what the scientist is told."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def parse_fit(text: str, system: System) -> tuple[str, int]:
    """The expression after the last `FIT:` line, and how many free constants it
    uses, which may be none: an equation with its numbers written in is
    evaluated as it stands. Raises Rejected with a message the scientist can
    act on: what was wrong, then the FIT rule from the prompt."""
    rule = fit_rule(system)
    lines = FIT_LINE.findall(text)
    if not lines:
        found = (
            "Your reply has FIT: after other text on its line, so I could not read it."
            if "FIT:" in text
            else "I could not find a FIT line in your reply."
        )
        raise Rejected("no_fit", f"{found}\n{rule}")
    expression = lines[-1].strip().replace("^", "**")
    indices = {int(i) for i in re.findall(r"c\[\s*(\d+)\s*\]", expression)}
    if not indices:
        return expression, 0
    if max(indices) + 1 > MAX_CONSTANTS:
        raise Rejected("bad_shape", f"An equation may use at most {MAX_CONSTANTS} constants, c[0] to c[{MAX_CONSTANTS - 1}].\n{rule}")
    if indices != set(range(max(indices) + 1)):
        raise Rejected("bad_shape", f"Number the constants from c[0] with no gaps; I read {sorted(indices)}.\n{rule}")
    return expression, max(indices) + 1


# --- fitting and grading -------------------------------------------------------

FITTER = """\
import sys, json, math
import numpy
from scipy.optimize import least_squares
expression, names, nc, xs, ys, test = json.load(sys.stdin)
source = "def shape(" + ", ".join(names) + ", c):\\n    return " + expression
namespace = {"math": math, "np": numpy, "numpy": numpy}
namespace.update({k: getattr(math, k) for k in dir(math) if not k.startswith("_")})
exec(source, namespace)
shape = namespace["shape"]
X, Y = numpy.array(xs, dtype=float), numpy.array(ys, dtype=float)


def residual(c):
    out = numpy.array([float(shape(*x, c)) for x in X], dtype=float)
    return numpy.nan_to_num(out - Y, nan=1e12, posinf=1e12, neginf=-1e12)


best = None
# Starts of several sizes and both signs: from starts near 1 alone,
# c[0] * P * (c[1] - P) never reached c[1] = 101 and ran off to c[1] = -2e7.
# An equation with no free constants has nothing to fit: it is evaluated as written.
for start in ([v] * nc for v in (1.0, 0.1, -1.0, 10.0, -10.0, 100.0)) if nc else ():
    try:
        found = least_squares(residual, start, max_nfev=2000 * nc)
    except Exception:
        continue
    if best is None or found.cost < best.cost:
        best = found
if nc and best is None:
    raise SystemExit(1)
c = [float(v) for v in best.x] if nc else []


def predict(points):
    out = []
    for x in points:
        try:
            out.append(float(shape(*x, c)))
        except Exception:
            out.append(float("nan"))
    return out


print(json.dumps([c, predict(X), predict(test)]))
"""


async def fit_shape(
    expression: str,
    system: System,
    nc: int,
    xs: list[list[float]],
    ys: list[float],
    test: list[list[float]] | None = None,
    timeout: float = FIT_TIMEOUT,
) -> tuple[list[float], float, list[float], list[float]] | None:
    """Least-squares fit of `expression`'s free constants `c[0]..c[nc-1]` to the
    points `xs, ys`. Returns the constants, the percentage error on those points,
    the fitted shape's predictions at them, and its predictions at `test`; None
    when the expression does not run. It runs in its own Python process, since
    the expression is the scientist's code."""
    loop = asyncio.get_running_loop()
    slots = _fit_slots.setdefault(loop, asyncio.Semaphore(FIT_PROCESSES))
    async with slots:
        return await _fit_process(expression, system, nc, xs, ys, test, timeout)


async def _fit_process(
    expression: str,
    system: System,
    nc: int,
    xs: list[list[float]],
    ys: list[float],
    test: list[list[float]] | None,
    timeout: float,
) -> tuple[list[float], float, list[float], list[float]] | None:
    names = [v.name for v in system.inputs]
    payload = json.dumps([expression, names, nc, xs, ys, test or []]).encode()
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-c", FITTER, stdin=PIPE, stdout=PIPE, stderr=PIPE
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(payload), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return None
    if proc.returncode != 0:
        if b"ModuleNotFoundError" in err or b"ImportError" in err:
            # The lab itself is broken, not the shape: every shape would read
            # "did not run" and grade 0, as when rlhi went in without scipy
            #.
            raise RuntimeError(f"the fitter cannot import: {err.decode()[-500:]}")
        return None
    constants, pred, pred_test = json.loads(out)
    return constants, error(pred, ys), pred, pred_test


def error(pred: list[float], y: list[float]) -> float:
    """Mean absolute percentage error (eq. error); inf when a prediction is
    not a finite number.

    A target of zero is dropped rather than divided by, as SR-Scientist's
    evaluator does. `heldout.json` holds none, so this changes no held-out
    score; it is here so the one formula cannot produce a nan."""
    if any(not math.isfinite(p) for p in pred):
        return math.inf
    ratios = [abs(p - t) / abs(t) for p, t in zip(pred, y) if abs(t) > 0]
    return 100.0 * sum(ratios) / len(ratios) if ratios else 0.0


def verifier(err: float) -> float:
    """Log-scaled error, 1 at ERROR_GOAL and 0 at ERROR_MAX (eq. verifier)."""
    if err <= 0:
        return 1.0
    scaled = (math.log(ERROR_MAX) - math.log(err)) / (
        math.log(ERROR_MAX) - math.log(ERROR_GOAL)
    )
    return min(1.0, max(0.0, scaled))


def table(system: System) -> tuple[list[list[float]], list[float]]:
    """The scientist's table as inputs and outputs."""
    points = data(system)
    return [x for x, _ in points], [y for _, y in points]


async def grade(
    expressions: list[str], system: System, trial: Trial, guess: str | None
) -> dict[str, float]:
    """Refit every shape the scientist proposed on the table, take the best by
    table error, and score it on the held-out points. This is the answer the lab
    reported as "best so far", recomputed rather than carried, so the grade needs
    no state from the loop. The guess, written before the table was shown, is
    scored too: how far the setting alone got, which the data has to beat."""
    xs, ys = table(system)
    unique = list(dict.fromkeys(expressions))  # the same shape twice fits the same
    fits = await asyncio.gather(
        *(
            fit_shape(
                e,
                system,
                max((int(i) for i in re.findall(r"c\[\s*(\d+)\s*\]", e)), default=-1) + 1,
                xs,
                ys,
                trial.heldout_x,
            )
            for e in unique
        )
    )
    scored = [
        (expression, found[1], error(found[3], trial.heldout_y))
        for expression, found in zip(unique, fits)
        if found is not None
    ]
    if not scored:
        return {"blind_error": ERROR_MAX, "final_error": ERROR_MAX, "table_error": ERROR_MAX}
    blind = {e: held for e, _, held in scored}.get(guess, ERROR_MAX)
    best = min(scored, key=lambda s: s[1])
    return {
        "blind_error": min(blind, ERROR_MAX),
        "final_error": min(best[2], ERROR_MAX),
        "table_error": min(best[1], ERROR_MAX),
    }


# --- the episode ----------------------------------------------------------------


class OffFormat(Exception):
    """An advisor reply off its output format, in an eval. verifiers records it
    on the episode, with the reply in the message, and goes on with the rest."""


class RLHIEnvConfig(vf.EnvConfig):
    advisor: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"}, max_turns=1)
    scientist: vf.AgentConfig = vf.AgentConfig(
        harness={"id": "null"}, sampling={"max_tokens": 4096}
    )
    """The frozen scientist. Its replies are capped by `turns`, not by
    `max_turns`, which stays unset. The per-turn token cap covers a thinking
    model's reasoning plus its answer."""
    turns: int = 10
    """Shapes the scientist may propose. A trial ends after this many replies, or
    as soon as a shape reaches ERROR_GOAL on the table."""
    advise_at: int = 5
    """The try after which the advisor reads the trial so far and writes advice,
    which reaches the scientist with the lab's answer to that try. One advisor
    run per trial, paid that trial's grade; advice with an equation in it is
    discarded and paid 0."""
    advice: str | None = None
    """Fixed advice, sent after try `advise_at` in place of the advisor's, which
    then does not run. "" sends nothing: the no-advice baseline, whose scientist
    reads the same opening, mentor line and all. None runs the advisor."""

    skip_off_format: bool = False
    """Evals: an advisor reply off the output format is an error on its episode,
    which is skipped, with no trials and no reward, and the eval goes on.
    Training leaves it off: there the reply is paid FORMAT_PENALTY, which is how
    the format is learned."""

    @pydantic.field_validator("turns")
    @classmethod
    def _positive(cls, turns: int) -> int:
        if turns < 1:
            raise ValueError("turns must be at least 1")
        return turns

    @pydantic.model_validator(mode="after")
    def _advise_at(self) -> "RLHIEnvConfig":
        if not 1 <= self.advise_at < self.turns:
            raise ValueError(f"advise_at must be from 1 to turns - 1, got {self.advise_at}")
        return self

    @pydantic.model_validator(mode="after")
    def _scientist_off_policy_server(self) -> "RLHIEnvConfig":
        """prime-rl puts knobs only its own vLLM server takes on the whole run's
        sampling, for the advisor. The scientist merges that sampling under its
        own and is served by Prime's API, which refused every call with
        `return_token_ids` on it. Set to None here,
        they are dropped from its calls; a value set in the config wins."""
        sampling = self.scientist.sampling or vf.Sampling()
        extra = {key: None for key in POLICY_SERVER_ONLY} | dict(
            getattr(sampling, "extra_body", None) or {}
        )
        self.scientist = self.scientist.model_copy(
            update={"sampling": sampling.model_copy(update={"extra_body": extra})}
        )
        return self


class RLHIEnv(vf.Env[RLHIEnvConfig]):
    async def setup(self, agents: vf.Agents) -> None:
        agents.scientist.trainable = False

    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        # Every system, concurrently. Each trial is its own scientist run, with
        # its own advisor run partway through; `finalize` pairs them by id.
        await asyncio.gather(
            *(self.trial(trial, agents, i) for i, trial in enumerate(task.data.trials))
        )

    async def trial(self, trial: Trial, agents: vf.Agents, index: int) -> None:
        """One trial: the scientist on this system, with advice after try
        `advise_at`. Every refused reply is counted by its reason, and the counts
        go on the scientist's trace as metrics, so a run says why replies were
        lost without anyone re-reading the messages. The advisor's trace shares
        the trial's id."""
        system = SYSTEMS[trial.system]
        prompt = scientist_prompt(
            system, data(system), self.config.turns, ERROR_GOAL, self.config.advise_at
        )
        scientist_task = vf.Task(vf.TaskData(id=f"trial-{index}", name=trial.system, prompt=prompt))
        transcript = [("task", prompt)]
        best: tuple[str, float] | None = None
        rejected: Counter[str] = Counter()
        async with agents.scientist.interaction(scientist_task) as scientist:
            try:
                # The guess, before any data. It costs none of the `turns`, and
                # whatever came of it, the table follows: a guess that does not
                # parse is not asked for again, since a second ask is a second guess.
                reply = await scientist.turn()
                if reply.terminated:
                    return
                message, best, done = await self.respond(
                    system,
                    reply.last_reply,
                    best,
                    self.config.turns,
                    cut=scientist.trace.is_truncated,
                    rejected=rejected,
                )
                if done:
                    return  # the guess reached the goal: it is the answer
                message = reveal(system, data(system), message)
                transcript += [("scientist", reply.last_reply), ("lab", message)]
                reply = await scientist.turn(message)
                for used in range(1, self.config.turns + 1):
                    if reply.terminated:
                        break
                    message, best, done = await self.respond(
                        system,
                        reply.last_reply,
                        best,
                        self.config.turns - used,
                        cut=scientist.trace.is_truncated,
                        rejected=rejected,
                    )
                    if done or used == self.config.turns:
                        break  # the last reply needs no answer: nothing reads it
                    transcript += [("scientist", reply.last_reply), ("lab", message)]
                    if used == self.config.advise_at:
                        if self.config.advice is None:
                            said = await self.mentor(scientist_task.data, transcript, agents)
                        else:
                            said = self.config.advice.strip() or None
                        if said:
                            message = MENTOR_SAYS.format(advice=said) + message
                    reply = await scientist.turn(message)
            finally:
                scientist.trace.record_metrics(
                    {f"rejected_{r}": float(rejected[r]) for r in REJECTIONS}
                    | {"rejected": float(sum(rejected.values()))}
                )

    async def mentor(
        self, trial: vf.TaskData, transcript: list[tuple[str, str]], agents: vf.Agents
    ) -> str | None:
        """The advisor partway through a trial: it reads the trial so far and
        writes advice. None when there is none to pass on: the run failed, the
        reply is off its format, or the advice has an equation in it."""
        result = await agents.advisor.run(
            vf.Task(vf.TaskData(id=trial.id, name=trial.name, prompt=mentor_prompt(transcript)))
        )
        if not result.ok:
            return None
        said = mentor_advice(result.last_reply)
        if said is None and self.config.skip_off_format:
            raise OffFormat(f"The advisor's reply is off the output format:\n{result.last_reply}")
        if said is None or leaks_formula(said):
            return None
        return said

    async def respond(
        self,
        system: System,
        text: str,
        best: tuple[str, float] | None,
        left: int,
        cut: bool = False,
        rejected: Counter[str] | None = None,
    ) -> tuple[str, tuple[str, float] | None, bool]:
        """The lab's answer to one reply: the fit, or what to fix. Returns the
        message, the best shape so far with its table error, and whether a shape
        reached the goal. `cut` is a reply that hit the token cap: without a
        shape, it is told so, since "end with a FIT line" reads as a forgotten
        line and the next reply runs long again. A refusal adds its reason to
        `rejected`."""
        rejected = Counter() if rejected is None else rejected
        try:
            expression, nc = parse_fit(text, system)
        except Rejected as e:
            if cut:
                reason, message = "cut_off", f"{CUT_OFF}\n{fit_rule(system)}"
            else:
                reason, message = e.reason, str(e)
            rejected[reason] += 1
            return self.refusal(message, best, left), best, False
        xs, ys = table(system)
        found = await fit_shape(expression, system, nc, xs, ys)
        if found is None or not math.isfinite(found[1]):
            rejected["did_not_run"] += 1
            message = f"`{expression}` did not run on the dataset.\n{fit_example(system)}"
            return self.refusal(message, best, left), best, False
        constants, err, pred, _ = found
        if best is None or err < best[1]:
            best = (expression, err)
        message = feedback(system, expression, constants, err, ERROR_GOAL, xs, ys, pred, best, left)
        return message, best, err <= ERROR_GOAL

    def refusal(self, message: str, best: tuple[str, float] | None, left: int) -> str:
        """A reply with no shape to fit still costs a try, so it says how many are
        left, and keeps the best shape in view."""
        lines = [message]
        if best is not None:
            lines.append(f"Best so far: {best[1]:.4g}%, FIT: {best[0]}")
        if left > 0:
            lines.append(f"Tries left: {left}.")
        return "\n".join(lines)

    async def finalize(self, task: vf.Task, episode: vf.Episode) -> None:
        """Each advisor run is paid its own trial's grade, found by the id the
        two traces share. Off its format, it is paid FORMAT_PENALTY; with an
        equation in its advice, 0: both the advisor's own doing, so trained on.
        A trial the scientist did not finish (an API error, a timeout) grades
        nothing about the advice, so its advisor run is marked failed instead,
        and training leaves it out. prime-rl does this for an error but not for
        a timeout: 39 timed-out trials were trained on, graded on what the
        scientist had reached when it stopped."""
        by_agent = episode.by_agent
        trials = {t.system: t for t in task.data.trials}
        scientists = by_agent.get("scientist", [])
        scored = await asyncio.gather(
            *(self.score(trials[s.task.data.name], s) for s in scientists)
        )
        grades, unfinished = {}, set()
        for scientist, metrics in zip(scientists, scored):
            scientist.record_metrics(metrics)
            grades[scientist.task.data.id] = metrics
            if not scientist.ok or scientist.is_timeout:
                unfinished.add(scientist.task.data.id)
        for advisor in by_agent.get("advisor", []):
            said = mentor_advice(advisor.last_reply) if advisor.ok else None
            leaked = said is not None and leaks_formula(said)
            advisor.record_metrics({"format_ok": float(said is not None), "leaked": float(leaked)})
            metrics = grades.get(advisor.task.data.id)
            if advisor.task.data.id in unfinished:
                advisor.errors.append(vf.Error(
                    type="TrialUnfinished", message="the scientist's trial did not finish"
                ))
                advisor.ok = False
            elif said is None:
                if advisor.ok:
                    advisor.record_reward("verifier", FORMAT_PENALTY)
            elif leaked or metrics is None:
                advisor.record_reward("verifier", 0.0)
            else:
                advisor.record_reward("verifier", verifier(metrics["final_error"]))
                advisor.record_metrics(metrics | {"trials": 1.0})

    async def score(self, trial: Trial, scientist: vf.Trace) -> dict[str, float]:
        """One trial's numbers, read off the scientist's trace: every shape it
        proposed that parses, the same way `respond` read them. The first reply
        is the guess, made before the table; it has no guess if it did not parse."""
        system = SYSTEMS[trial.system]
        expressions = []
        guess = None
        for i, m in enumerate(scientist.assistant_messages):
            try:
                expression = parse_fit(m.content or "", system)[0]
            except Rejected:
                continue
            guess = expression if i == 0 else guess
            expressions.append(expression)
        metrics = await grade(expressions, system, trial, guess) if expressions else {
            "blind_error": ERROR_MAX, "final_error": ERROR_MAX, "table_error": ERROR_MAX
        }
        return metrics | {
            "turns_used": float(scientist.num_turns),
            "parsed": float(bool(expressions)),
        } | {
            # Recorded by `trial` as the lab refused; carried here so the
            # advisor's metrics hold their mean over the battery too.
            k: scientist.metrics.get(k, 0.0)
            for k in ["rejected", *(f"rejected_{r}" for r in REJECTIONS)]
        }


__all__ = ["RLHITaskset", "RLHIEnv", "RLHIEnvConfig"]
