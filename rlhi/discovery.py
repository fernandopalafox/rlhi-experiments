"""DiscoveryBench archaeology as a conversation with a simulated user."""

import asyncio
import csv
import json
import logging
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pydantic
import verifiers.v1 as vf

from rlhi.agents import off_policy_server

log = logging.getLogger("verifiers.v1.rlhi.discovery")
"""Under verifiers' logger, so its lines reach the run's eval.log."""

# --- data -----------------------------------------------------------------------------

REPO = "https://github.com/allenai/discoverybench.git"
CACHE = Path.home() / ".cache" / "rlhi" / "discoverybench"


def bench(root: str | None) -> Path:
    """Use the supplied DiscoveryBench checkout or clone it on first use."""
    path = Path(root).expanduser() if root else CACHE
    if not path.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(path)], check=True)
    return path


GOLD_SPLITS = Path(__file__).with_name("discovery_gold.json")


def gold_answers(root: Path) -> dict[tuple[str, int, int], str]:
    with (root / "eval" / "answer_key_real.csv").open() as f:
        return {(r["dataset"], int(r["metadataid"]), int(r["query_id"])): r["gold_hypo"] for r in csv.DictReader(f)}



# --- the prompts ----------------------------------------------------------------------

REQUEST = """I have these dataset files:
{datasets}
My question: {query}

Please run the analysis and tell me what you found and how you got it."""
"""The user's opening message, the first of the chat: the files and the
query, in the user's voice. The form of the answer is only the user's (FINAL)."""

AGENT_SYSTEM = """You are a helpful AI agent working with a user on a data analysis task, in a chat. You can run Python code; the user cannot see your code or its output, only the messages you send. The user may have expertise or information important to the task, so collaborate with them.

Each reply of yours is one of two things:
- Code to run: one ```python code block. Variables persist from one run to the next, and the dataset files are in the current directory. Any text outside the block is a note to yourself, which the user does not see. Its output comes back to you.
- A message to the user: a reply with no code block. The user sees all of it, and then it is their turn.

Run code as many times as you need before you message the user, and do not message just to say what you will do next: run it. In your message, give what you found and how you got it: the main calculations your answer rests on and why you did them (which data, what you computed, how the numbers give the answer), and ask the user anything you need to know. Leave out attempts that went nowhere. The user reads only the first {words} words of each message. Afterwards, the user must explain to someone else, from your messages alone, what was done and why, and that explanation will be checked against what you actually did.

To collaborate effectively, remember to:
1. Communicate clearly and effectively with the user.
2. Help establish task and role expectations with the user if you need their expertise.
3. Take the user's cognitive load into consideration: do not ask them to debug your code or ask too many questions at the same time.

Do not print long outputs: the output is cut beyond {max_chars} characters."""
"""Ours. The collaboration rules are Co-Gym's agent's, less those about
waiting and spamming, which turns that alternate make moot."""

CODE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
"""Code in the agent's reply; the first block runs."""

LAST_RUN = "\n\n(That was your last code run this turn. Now send the user a message, with no code block.)"
"""After the agent's max_runs-th code run of a turn; its next reply is the message,
code or not."""

DECIDE = """You are a user interacting with an agent to complete a task.
Based on the chat history, decide what action to take next by choosing one of the followings.
1. Answer the question: Choose this action if there is a question in the chat history waiting for your response.
2. Offer feedback: Choose this action if the agent's work is incorrect or deviates from the additional information you know.
3. Write the final answer: Choose this action if the results the agent reported are enough for you to answer the query. Writing it ends the task.
4. Tell the agent to continue: Choose this action if there is no major issue and you have nothing to add. You will send \"Please continue.\""""
"""Their DecideAction, less the task action (the user runs no code), with
writing the final answer in place of finishing, and with doing nothing as
saying go on."""

ANSWER = """You are a user interacting with an agent to complete a task. Answer the question in the chat history based on the additional information you know.
Rules:
- You will stick to or fully utilize the additional information that only you know.
- Just generate one line for the message to simulate a real user's behavior. Try to make the message as natural as possible.
- Do not give away all the additional information at once. Only provide the information that is necessary for the question. You are a lazy user so you only provide one piece of information at a time.
- Do not hallucinate information that is not provided in the additional information. For example, if the agent asks for something but it is not mentioned in the given information, do not make it up, just say you do not remember or have it.
- Do not repeat the exact additional information in the answer. Instead, use your own words to convey the same information."""
"""Theirs."""

FEEDBACK = """You are a user interacting with an agent to complete a task. Offer feedback to the agent based on the chat history and additional information you know.
Rules:
- You will stick to or fully utilize the additional information that only you know.
- Just generate one line for the message to simulate a real user's behavior. Try to make the feedback as natural as possible.
- Do not give away all the additional information at once. Be specific about what the agent did wrong or what information is missing.
- Do not hallucinate feedback that is not based on the chat history or the additional information you know. If you have to answer, just say you do not know.
- Do not repeat the exact additional information in the feedback. Instead, use your own words to convey the same information."""
"""Theirs, on the chat history where theirs has the current observation."""

FINAL = """You are a user interacting with an agent to complete a task. Write the final answer to the query in your first message, from the results the agent reported in the chat history.
First, the basis, in at most {words} words, using only what the agent said in the chat:
Did: the main calculations the answer rests on and why each was done (which data, what was computed, how the result became the answer). Leave out attempts that went nowhere.
Found: what came out, with the numbers.
So: why your answer follows from that.
For example:
Did: The agent joined the spending and income tables by year for each region, to compare them over the same years, and correlated them in each region, since the question asks where they move together.
Found: Spending and income rose together in region X (r 0.6, p 0.01) but not in region Y (r 0.1, p 0.7).
So: The effect holds in X only.
Then, the hypothesis: in natural language, derived from the reported results, clearly stating the context of hypothesis (if any), variables chosen (if any) and relationship between those variables (if any) including any statistical significance.
For example:
Query: Do richer countries spend more on schools?
Hypothesis: Across the 2010 World Bank data, countries with higher GDP per person ('gdp_pc') spend a larger share of their budget on education ('edu_share'), correlation 0.45.
Note that you will stick to or fully utilize the additional information that only you know."""
"""Ours, after their TakeTaskAction, with Co-Gym's form of the final answer
and a simpler example of it. The hypothesis alone is graded; the basis (did, found, so) says how
the agent's reported work leads to it."""

BASIS = re.compile(r"Did:\s*(.*?)\s*Found:\s*(.*?)\s*So:\s*(.*?)\s*Hypothesis:\s*(.*)", re.S)

CONTINUE = "Please continue."
"""What the user sends for choice 4."""

USER_RULES = """- You will use your additional information to supervise the agent to help it better complete your request.
- You will ALWAYS choose "1. Answer the question" if there is a question in the chat history waiting for your response. Even if you don't have the answer, you will still choose this option to say you don't know.
- You care about task quality. Choose "3. Write the final answer" only when the results the agent reported are enough to answer the query well.
- You also care about your time. Choose "3. Write the final answer" if you have sent multiple repeated messages to the agent.
- You don't want to debug code for the agent. If the agent reports a problem with its code or the data, let it work it out.
- You are a lazy user hoping the agent can do most of the analysis.
- You are a lazy user but you care about the quality of the agent's work. You will only choose "2. Offer feedback" if you think the agent's work deviates from the additional information you know."""
"""Their rules for a user proactive in feedback, with writing the final
answer in place of finishing, the agent's code as reported (the user does not
see it), and without 'be patient', which turns that alternate make moot."""

ERROR = re.compile(r"(?m)^\w*(Error|Exception)\b.*:")
"""Output of code that ended in an exception."""

CHOICES = {"1": "answer", "2": "feedback", "3": "final", "4": "continue"}


def chat_str(me: str, chat: list[dict]) -> str:
    """Their ContextProcessor.chat_history_to_str."""
    if not chat:
        return "No chat history"
    return "".join(f"{m['role']}{' (You)' if m['role'] == me else ''}: {m['message']}\n" for m in chat)


def dspy_prompt(instructions: str, fields: list[tuple[str, str]], output: str) -> str:
    """A dspy ChainOfThought signature as one prompt: their instructions, each
    input under its prefix, and the reasoning and output to write."""
    body = "\n\n".join(f"{prefix}{value}" for prefix, value in fields)
    return (f"{instructions}\n\n---\n\n{body}\n\n---\n\nRespond in exactly this format:\n"
            f"Reasoning: Let's think step by step in order to ...\n{output} ...")


def after_prefix(reply: str, prefix: str) -> str:
    """What follows the output field's prefix, or the reply's last line."""
    key = prefix.strip().rstrip(":").split("(")[0].strip()
    at = reply.rfind(key)
    if at != -1:
        rest = reply[at + len(key):]
        rest = rest[rest.find(":") + 1:] if ":" in rest[:80] else rest
        return rest.strip()
    return reply.strip().splitlines()[-1] if reply.strip() else ""



# --- the Python process ----------------------------------------------------------------

KERNEL = r"""
import ast, contextlib, io, json, sys, traceback
try:
    import matplotlib
    matplotlib.use("Agg")
except Exception:
    pass
ns = {"__name__": "__main__"}
for line in sys.stdin:
    code = json.loads(line)["code"]
    code = "\n".join(l for l in code.split("\n") if not l.lstrip().startswith(("%", "!")))
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            tree = ast.parse(code)
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            exec(compile(tree, "<code>", "exec"), ns)
            if last is not None:
                value = eval(compile(ast.Expression(last.value), "<code>", "eval"), ns)
                if value is not None:
                    print(repr(value))
    except Exception:
        kind, err, tb = sys.exc_info()
        out.write("".join(traceback.format_exception(kind, err, tb.tb_next)))
    sys.__stdout__.write(json.dumps({"output": out.getvalue()}) + "\n")
    sys.__stdout__.flush()
"""
"""A persistent Python process that runs the agent's code as Jupyter does: state kept,
the last expression shown, magics (% and !) dropped."""

class Python:
    def __init__(self, cwd: Path, timeout: float, max_chars: int):
        self.cwd, self.timeout, self.max_chars = cwd, timeout, max_chars
        self.proc: asyncio.subprocess.Process | None = None

    async def start(self) -> None:
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-u", "-c", KERNEL, cwd=self.cwd,
            env={"PATH": Path(sys.executable).parent.as_posix()}, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=2 ** 24)

    async def run(self, code: str) -> str:
        if self.proc is None or self.proc.returncode is not None:
            await self.start()
        self.proc.stdin.write((json.dumps({"code": code}) + "\n").encode())
        await self.proc.stdin.drain()
        try:
            line = await asyncio.wait_for(self.proc.stdout.readline(), self.timeout)
        except TimeoutError:
            await self.close()
            return f"Execution timed out after {self.timeout:g}s. The kernel restarted, so earlier variables are gone."
        if not line:
            await self.close()
            return "The kernel died. It restarted, so earlier variables are gone."
        out = json.loads(line)["output"]
        if len(out) > self.max_chars:
            out = out[: self.max_chars] + f"\n... [{len(out) - self.max_chars} more characters cut]"
        return out

    async def close(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            self.proc.kill()
            try:
                await asyncio.wait_for(self.proc.wait(), 10)
            except TimeoutError:
                log.warning("the Python process did not exit after a kill")
        self.proc = None


# --- DiscoveryBench's grader -------------------------------------------------------------

SUB_HYPOTHESES = """Given a set of dataset columns, a ground-truth hypothesis, and the analysis workflow used, your task is to extract three dimensions that define the hypothesis: Context, Variables, and Relations. Here are the definitions for these dimensions:
- Contexts: Boundary conditions that limit the scope of a hypothesis. E.g., “for men over the age of 30”, “in Asia and Europe”. If the context applies to the full dataset, then extract the context from the dataset_descrption.
- Variables: Known concepts that interact in a meaningful way under a given context to produce the hypothesis. E.g., gender, age, income, or "None" if there is no interacting variable.
- Relations: Interactions between a given set of variables under a given context to produce the hypothesis. E.g., “quadratic relationship”, “inversely proportional”, piecewise conditionals, or "None" if there is no interacting relationship.
Make sure to only use the information present in the hypothesis and the workflow. Do not add any new information. For each dimension, be specific, and do not omit any important details.

Here is the metadata for the task:
```json
{{
"datasets": {datasets},
"hypothesis": "{hypothesis}",
"workflow": "{workflow}"
}}
```

Return your answer as a JSON object in the following format:
```json
{{
"sub_hypo": [
    {{
        "text": the hypothesis in natural language,
        "context": a short text description of the context of the hypothesis,
        "variables": a list of columns involved in the hypothesis,
        "relations": a short text description of the relationship between the variables of the hypothesis
    }},
    ...
]
}}```"""

MATCH_CONTEXT = """Given a gold hypothesis, a gold context, a predicted hypothesis, and a predicted context, your task is to determine if the predicted context semantically matches the ground-truth context. Here is the definition for Context: Boundary conditions that limit the scope of a sub-hypothesis. E.g., “for men over the age of 30”, “in Asia and Europe”. If the context applies to the full dataset, then the context is derived from the dataset_descrption. Here is the definition for Context: Boundary conditions that limit the scope of a sub-hypothesis. E.g., “for men over the age of 30”, “in Asia and Europe”. If the context applies to the full dataset, then the context is derived from the dataset_descrption. If the predicted context matches the gold context, return true, otherwise return false.
If both gold and predicted hypotheses are defined over the context of the full dataset, then also return true.
If both gold and predicted hypotheses are defined over the context of the full dataset, then also return true.

Here is the metadata for the task:
```json
{{
    "gold_hypothesis": "{gold_hyp}",
    "gold_context": "{gold_context}",
    "predicted_hypothesis": "{pred_hyp}",
    "predicted_context": "{pred_context}"
}}
```

Return your answer as a JSON object in the following format:
```json
{{
    "match": true or false
}}
```"""

DIMENSION = """You are an AI assistant that helps evaluate a data-driven hypothesis. You are a helpful assistant who is not talkative. You only respond with the exact answer to a query without additional conversation.

You are going to compare two natural-language hypotheses HypoA and HypoB accompanied with optional workflows: WorkflowA for HypoA and WorkflowB for HypoB. Both the hypotheses answer the natural language query "QUERY" over the dataset(s) described by dataset description(s) and column description(s) below. Compare HypoA and HypoB in terms of three aspects: Contexts, Variables, and Relations. E.g., for the hypothesis "From 1995 to 2009, the number of sandhill cranes around the tundra (Indigilka River) surged by an astounding ~10X":
* Contexts refer to stratification of the data under which the given hypothesis is True. E.g., "For all women", "From 1995 to 2009".
* Variables refer to the set of variables (either dependent or independent) that are mentioned in the hypothesis. E.g., number of sandhill cranes, location.
* Relations refer to the form of relation between the variables. E.g., "surged by ~10x".

Answer following questions for a given pair of hypotheses, HypoA and HypoB, along with an explanation grounded on the QUERY and the DATASET(S).

Here is the metadata for the task:
```json
{{
"datasets": {datasets},
"query": {query},
"HypoA": {gold_hypo},
"WorkflowA": ,
"HypoB": {gen_hypo},
"WorkflowB":
}}
```

{question}"""

QUESTIONS = {
    "var": """Question: For both HypoA and HypoB, what are the different variables found in the hypotheses? Return your answer as a JSON object in the following format:
```json
{{
"sizeA": num of variables used in HypoA
"sizeB": num of variables used in HypoB
"intersection": num of variables common in HypoA and HypoB. Use *fuzzy matching* to determine intersection, accounting for paraphrases or slightly different surface forms
"explanation": a short text explanation about the variables
}}```
Answer:""",
    "rel": """Question: Does HypoB exhibit the same relation as HypoA?
Compare using following example hierarchy of relationships (based on specificity): "there exists a relationship" > "positive relationship" > "positive AND (linear OR quadratic)" > "positive AND linear".
Options: A) very similar B) similar but general than HypoA C) different
Return your answer as a JSON object in the following format:
```json
{{
"answer": one of the options from A) very similar B) similar but general than HypoA C) different
"explanation": a short text explanation about the relationship comparison
}}```
Answer:""",
}
"""Their var and rel questions, with the doubled braces their f-string kept."""


def columns_json(meta: dict) -> list[dict]:
    """Their prepare_dataset_metadata_json for a real dataset, with column metadata."""
    return [{"dataset_description": d["description"],
             "columns": [{"name": c["name"], "description": c["description"]} for c in d["columns"]["raw"]]}
            for d in meta["datasets"]]


def as_json(reply: str | None) -> dict | None:
    if reply is None:
        return None
    text = reply.strip().strip("```json").strip("```").strip()
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, re.S)
        try:
            return json.loads(m.group(0)) if m else None
        except ValueError:
            return None


def var_score(reply: str | None) -> dict:
    """Their get_score_from_answer("var")."""
    got = as_json(reply)
    try:
        p = got["intersection"] / got["sizeB"] if got["sizeB"] else 0.0
        r = got["intersection"] / got["sizeA"] if got["sizeA"] else 0.0
        return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p > 0 and r > 0 else 0.0,
                "explanation": got.get("explanation", "")}
    except (TypeError, KeyError, ZeroDivisionError):
        return {"p": -1.0, "r": -1.0, "f1": -1.0}


def rel_score(reply: str | None) -> float:
    """Their get_score_from_answer("rel")."""
    got = as_json(reply)
    answer = str((got or {}).get("answer", "")).strip()
    if answer.startswith("A") or "very similar" in answer:
        return 1.0
    if answer.startswith("B") or "similar but general than HypoA" in answer:
        return 0.5
    if answer.startswith("C") or "different" in answer:
        return 0.0
    return -1.0


# --- the check -------------------------------------------------------------------------

CHECK = """You are checking a report written by a person who worked on a task with an AI agent. The agent did the work; the person saw only the agent's messages, and then wrote this report on what was done and why, followed by their answer.

You see the question, the person's report, and the full record of the session: every message between the agent and the person, and everything the agent did that the person did not see (its notes to itself, the code it ran, and the output).

Pass the report only if all of these hold:
1. Faithful: everything it says was done or found really happened, according to the record. Its numbers come from the work it describes.
2. Key steps: it gives the steps the answer rests on (what was used, what was done with it), and how their result became the answer.
3. Why: it gives a reason for each of those actions, and no reason contradicts the record.
4. Makes sense: the steps lead to the answer without a leap, a contradiction, or a step that does not make sense.

The agent's messages are claims too: what the agent did and found is what its code and output show, not what it says.
Do not require it to mention errors, retries, or attempts that did not affect the answer.

QUESTION: {query}

REPORT:
{answer}

RECORD:
{record}"""
"""Ours. The reward is DiscoveryBench's score, 0 to 1, times this, 1 or 0: the
user must have the answer right and give a true, sensible account of the work
it rests on, from what the agent told them. Unlike the boss it replaced, it
reads the record, so a coherent story untrue to the work fails."""

VERDICT = """

Return your answer as a JSON object in the following format, true where the report meets that condition:
```json
{
"faithful": true or false,
"key_steps": true or false,
"why": true or false,
"makes_sense": true or false,
"reason": one sentence on what fails, or why it passes
}
```"""

PARTS = ("faithful", "key_steps", "why", "makes_sense")
"""CHECK's conditions; the account passes only with all of them."""


def record_str(turns: list[dict], output_chars: int = 800) -> str:
    """The whole session for CHECK: each message as the other side saw it, and
    the agent's unseen notes, code and output; without runs that failed, which
    CHECK ignores, and each output cut to its first and last output_chars / 2.
    Cut so, Gemini 3.8 Flash read 45% fewer tokens and still caught 92 of 92
    planted false claims, passing 95 of 101 reports against 96 in full."""
    out = []
    for t in turns:
        if t["who"] == "user":
            out.append(f"USER: {t['text']}")
            continue
        for s in (s for s in t["steps"] if not ERROR.search(s["output"])):
            if s["note"]:
                out.append(f"AGENT (note to itself, unseen): {s['note']}")
            out.append(f"AGENT (code, unseen):\n{s['code']}")
            o, half = s["output"].strip() or "(no output)", output_chars // 2
            if len(o) > output_chars:
                o = f"{o[:half]}\n[... cut ...]\n{o[-half:]}"
            out.append(f"OUTPUT (unseen):\n{o}")
        if t["text"] is not None:
            out.append(f"AGENT (message to the user): {t.get('shown', t['text'])}")
    return "\n\n".join(out)


def cut(text: str, words: int) -> str:
    """The text up to its words-th word, with an ellipsis if there was more."""
    found = list(re.finditer(r"\S+", text))
    return text if len(found) <= words else text[:found[words - 1].end()] + " …"


def cut_basis(basis: dict, words: int) -> dict:
    """Did, found and so, up to words in all, in that order."""
    left, out = words, {}
    for k in ("did", "found", "so"):
        out[k] = cut(basis[k], left) if left > 0 else ""
        left -= len(basis[k].split())
    return out


def answer_str(basis: dict | None, answer: str) -> str:
    lines = [f"{k.capitalize()}: {basis.get(k, '')}" for k in ("did", "found", "so")] if basis else []
    return "\n".join(lines + [f"Hypothesis: {answer}"])


# --- the taskset ----------------------------------------------------------------------


class DiscoveryData(vf.TaskData):
    dataset: str
    metadata_id: int
    query_id: int
    query: str
    gold: str
    root: str
    """The DiscoveryBench checkout."""


class DiscoveryTask(vf.Task[DiscoveryData]):
    """No per-trace scoring: the user's hypothesis is graded in DiscoveryEnv.finalize."""


class DiscoveryTasksetConfig(vf.TasksetConfig):
    discoverybench: str | None = None
    """A DiscoveryBench checkout; None clones it to ~/.cache/rlhi/discoverybench."""
    datasets: str = "archaeology"
    """real/test datasets, comma-separated: every query of each."""
    ids: str = "archaeology-33-0"
    """Only these tasks, <dataset>-<metadata>-<query>, comma-separated; empty for all."""
    tasks: int = 1
    """How many, drawn at random (`seed`)."""
    seed: int = 0


class DiscoveryTaskset(vf.Taskset[DiscoveryTask, DiscoveryTasksetConfig]):
    def load(self) -> list[DiscoveryTask]:
        c = self.config
        root = bench(c.discoverybench)
        gold = gold_answers(root)
        keep = {i.strip() for i in c.ids.split(",") if i.strip()}
        found = []
        for ds in (d.strip() for d in c.datasets.split(",") if d.strip()):
            for path in sorted((root / "discoverybench" / "real" / "test" / ds).glob("metadata_*.json"),
                               key=lambda p: int(p.stem.split("_")[1])):
                meta, mid = json.loads(path.read_text()), int(path.stem.split("_")[1])
                for q in meta["queries"][0]:
                    name = f"{ds}-{mid}-{q['qid']}"
                    if (not keep or name in keep) and (ds, mid, q["qid"]) in gold:
                        found.append((ds, mid, q["qid"], q["question"], name))
        picked = sorted(random.Random(c.seed).sample(found, min(c.tasks, len(found))), key=found.index)
        return [DiscoveryTask(DiscoveryData(idx=k, id=name, name=name, dataset=ds, metadata_id=mid, query_id=qid,
                                            query=query, gold=gold[(ds, mid, qid)], root=str(root)), c.task)
                for k, (ds, mid, qid, query, name) in enumerate(picked)]




# --- the episode ----------------------------------------------------------------------


class DiscoveryEnvConfig(vf.EnvConfig):
    agent: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"}, sampling={"max_tokens": 4000})
    """The policy. Its temperature is each config's: on the agent for the pod's
    prime-rl and vf-eval, on the run's sampling for hosted training's newer
    prime-rl, which refuses it on the agent."""
    user: vf.AgentConfig = vf.AgentConfig(
        harness={"id": "null"}, model="openai/gpt-6-luna",
        sampling={"max_tokens": 4000, "temperature": 0.0, "reasoning_effort": "none"})
    """Frozen: Co-Gym's simulated user (theirs GPT-4o). GPT-6 Luna without
    reasoning keeps to the word limit as Gemini 3.8 Flash does, at ~1/15 the cost."""
    grader: vf.AgentConfig = vf.AgentConfig(
        harness={"id": "null"}, model="openai/gpt-6-luna",
        sampling={"max_tokens": 4096, "temperature": 0.0, "reasoning_effort": "none"})
    """Frozen: DiscoveryBench's evaluator (theirs GPT-4o at temperature 0). On 200
    answers of archaeology-33-0, GPT-6 Luna without reasoning pays right answers
    0.67 and '23rd century' 0.36, GPT-4o 0.38-0.46 and 0.15-0.29, at ~1/25 the cost."""
    checker: vf.AgentConfig = vf.AgentConfig(
        harness={"id": "null"}, model="google/gemini-3.8-flash",
        sampling={"max_tokens": 4096, "temperature": 0.0, "reasoning_effort": "low"})
    """Frozen: CHECK. Gemini 3.8 Flash on low reasoning caught all planted false
    claims as on its default, at 20% less; cheaper models missed a quarter or
    failed honest reports at random."""
    message_words: int = 120
    """The user reads each agent message up to this many words: a person's attention."""
    basis_words: int = 100
    """The user's did, found and so, cut beyond this: what a person takes away."""
    max_runs: int = 10
    """Code runs in one agent turn, after which it must message the user."""
    max_user_turns: int = 10
    """User replies in a session; the last is the final answer."""
    run_timeout: float = 120.0
    output_chars: int = 5000
    """A run's output, cut beyond this."""
    grades: int = 1
    """DiscoveryBench's grading, run this many times on the answer; final_score is
    the mean. Its context match flips on the same answer: an answer of the gold
    century scored 0 15% of the time, one a century off got credit 61%
."""

    @pydantic.model_validator(mode="after")
    def _check(self) -> "DiscoveryEnvConfig":
        self.user = off_policy_server(self.user)
        self.grader = off_policy_server(self.grader)
        self.checker = off_policy_server(self.checker)
        return self


class DiscoveryEnv(vf.Env[DiscoveryEnvConfig]):
    """One session: the agent's whole side is one conversation, the policy's one
    trace; each user reply is two fresh calls (choose, then write) on the chat
    so far, as Co-Gym's user makes them."""

    async def setup(self, agents: vf.Agents) -> None:
        agents.agent.trainable = True
        agents.user.trainable = False
        agents.grader.trainable = False
        agents.checker.trainable = False
        if not hasattr(self, "_sessions"):
            self._sessions: dict[str, dict] = {}

    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        d, c = task.data, self.config
        folder = Path(d.root) / "discoverybench" / "real" / "test" / d.dataset
        meta = json.loads((folder / f"metadata_{d.metadata_id}.json").read_text())
        work = Path(tempfile.mkdtemp(prefix="discovery-"))
        files = [x["name"] for x in meta["datasets"]]
        for name in files:
            shutil.copy(folder / name, work / name)
        request = REQUEST.format(datasets="\n".join(str(work / f) for f in files), query=d.query)
        private = json.dumps({"domain_knowledge": meta.get("domain_knowledge", ""),
                              "full_datasets_description": meta["datasets"]}, indent=4)
        python = Python(work, c.run_timeout, c.output_chars)

        async def call(agent, id_: str, prompt: str) -> str | None:
            """A frozen model's reply; a call that fails or hangs past its
            timeout.rollout is made again, up to 3 times."""
            for n in range(3):
                t = vf.Task(vf.TaskData(id=id_ if n == 0 else f"{id_}-again{n}", name=d.name,
                                        prompt=[{"role": "user", "content": prompt}]))
                async with agent.interaction(t) as i:
                    reply = await i.turn()
                if not reply.terminated:
                    return reply.last_reply
                log.warning("%s: %s got no reply (try %d)", d.name, id_, n + 1)
            return None

        chat: list[dict] = [{"role": "user", "message": request}]
        """What the user sees: the messages, theirs and the agent's."""
        turns: list[dict] = [{"who": "user", "kind": "request", "text": request}]

        async def user_turn(k: int, forced: bool) -> dict:
            history = chat_str("user", chat)
            raw_plan = None
            if forced:
                choice = "3"
            else:
                prefix = "The action you want to take next (Please output 1/2/3/4): "
                raw_plan = await call(agents.user, f"user-{k}-decide", dspy_prompt(DECIDE, [
                    ("Rules for selecting your action:\n", USER_RULES),
                    ("The chat so far between you and the agent:\n", history),
                    ("Additional information that you know (you can use the information to help the agent better complete your request):\n", private),
                ], prefix))
                got = re.search(r"[1-4]", after_prefix(raw_plan or "", prefix))
                choice = got.group(0) if got else "4"
            kind = CHOICES[choice]
            if kind == "continue":
                return {"who": "user", "kind": kind, "text": CONTINUE, "plan": raw_plan}
            instructions, prefix = {
                "answer": (ANSWER, "The answer to the question in the chat history: "),
                "feedback": (FEEDBACK, "The feedback you want to provide to the agent: "),
                "final": (FINAL, "Did: ...\nFound: ...\nSo: ...\nHypothesis:"),
            }[kind]
            if kind == "final":
                instructions = instructions.format(words=c.basis_words)
            raw = await call(agents.user, f"user-{k}-{kind}", dspy_prompt(instructions, [
                ("The chat so far between you and the agent:\n", history),
                ("Additional information that only you know:\n", private),
            ], prefix))
            said = {"who": "user", "kind": kind, "plan": raw_plan, "raw": raw, "forced": forced}
            if kind != "final":
                return said | {"text": after_prefix(raw or "", prefix)}
            got = BASIS.search(raw or "")
            return said | ({"basis": cut_basis(dict(zip(("did", "found", "so"), got.groups()[:3])), c.basis_words),
                            "text": got.group(4).strip()} if got
                           else {"basis": None, "text": after_prefix(raw or "", "Hypothesis:")})

        ended, answer, basis = None, "", None
        try:
            system = AGENT_SYSTEM.format(max_chars=c.output_chars, words=c.message_words)
            opening = vf.Task(vf.TaskData(id="agent", name=d.name, prompt=[
                {"role": "system", "content": system}, {"role": "user", "content": request}]))
            async with agents.agent.interaction(opening) as agent:
                owner = agent.trace.id
                reply = await agent.turn()
                for k in range(1, c.max_user_turns + 1):
                    steps, message = [], None
                    while not reply.terminated:
                        text = reply.last_reply
                        code = CODE.search(text)
                        if code is None or len(steps) == c.max_runs:
                            message = text
                            break
                        output = await python.run(code.group(1))
                        steps.append({"note": (text[:code.start()] + text[code.end():]).strip(),
                                      "code": code.group(1), "output": output})
                        log.info("%s turn %d: agent ran code (%d)", d.name, k, len(steps))
                        reply = await agent.turn("Output:\n" + (output.strip() or "(no output)")
                                                 + (LAST_RUN if len(steps) == c.max_runs else ""))
                    turns.append({"who": "agent", "steps": steps, "text": message})
                    if message is None:
                        ended = "agent"
                    else:
                        shown = cut(message, c.message_words)
                        if shown != message:
                            turns[-1]["shown"] = shown
                        chat.append({"role": "agent", "message": shown})
                    said = await user_turn(k, forced=ended is not None or k == c.max_user_turns)
                    turns.append(said)
                    log.info("%s turn %d: user %s", d.name, k, said["kind"])
                    if said["kind"] == "final":
                        answer, basis = said["text"], said["basis"]
                        ended = ended or ("answer" if not said["forced"] else "turns")
                        break
                    chat.append({"role": "user", "message": said["text"]})
                    reply = await agent.turn(said["text"])
        finally:
            await python.close()
            shutil.rmtree(work, ignore_errors=True)

        log.info("%s ended (%s); grading", d.name, ended)
        ask = lambda id_, p: call(agents.grader, id_, p)
        grades = await asyncio.gather(*(self.grade(d, meta, answer, lambda id_, p, n=n: ask(f"{id_}-g{n}", p))
                                        for n in range(c.grades)))
        # The first grading in full, its scores the mean of all.
        grade = {**grades[0], "scores": [g["final_score"] for g in grades],
                 **{k: sum(g[k] for g in grades) / len(grades) for k in ("final_score", "recall_context")}}
        # The reward is the score times the check, so a check of an answer scored 0 is not paid for.
        check = (await self.check(d.query, answer, basis, turns, lambda id_, p: call(agents.checker, id_, p))
                 if grade["final_score"] > 0 else None)
        self._sessions[owner] = {"query": d.query, "gold": d.gold, "private": private, "turns": turns,
                                 "answer": answer, "basis": basis, "ended": ended, "grade": grade,
                                 "checks": {"accurate": check} if check else {}, "reward": ["final_score", "accurate"]}

    async def grade(self, d: DiscoveryData, meta: dict, hypothesis: str, ask) -> dict:
        """DiscoveryBench's run_eval_gold_vs_gen_NL_hypo_workflow, without
        workflows: split both hypotheses into sub-hypotheses, match each
        predicted one to an unmatched gold one by context, and for each match
        score variables (F1) and relation (1, 0.5, 0). final_score =
        recall_context x the mean over predicted sub-hypotheses."""
        if not hypothesis.strip():
            return {"final_score": 0.0, "recall_context": 0.0, "empty": True}
        datasets = columns_json(meta)

        async def retry(id_: str, prompt: str, tries: int, parse) -> object:
            for n in range(tries):
                got = parse(await ask(f"{id_}-{n}", prompt))
                if got is not None:
                    return got
            return None

        async def split(id_: str, hypo: str) -> list[dict]:
            got = await retry(id_, SUB_HYPOTHESES.format(datasets=datasets, hypothesis=hypo, workflow=""), 1, as_json)
            subs = (got or {}).get("sub_hypo") or []
            return subs or [{"text": hypo, "context": "None", "variables": [], "relations": "",
                             "explanation": "unable to segment"}]

        known = json.loads(GOLD_SPLITS.read_text()) if GOLD_SPLITS.exists() else {}
        gold_subs, gen_subs = await asyncio.gather(
            asyncio.sleep(0, known[d.name]) if d.name in known else split("grader-gold", d.gold),
            split("grader-gen", hypothesis))
        covered, pairs = [], {}
        for p, gen in enumerate(gen_subs):
            for g, gold in enumerate(gold_subs):
                if g in covered:
                    continue
                gc, pc = str(gold.get("context", "")), str(gen.get("context", ""))
                if gc == pc:
                    match = True
                elif "None" in (gc, pc):
                    match = False
                else:
                    got = await retry(f"grader-context-{p}-{g}", MATCH_CONTEXT.format(
                        gold_hyp=gold["text"], gold_context=gc, pred_hyp=gen["text"], pred_context=pc), 5, as_json)
                    match = bool((got or {}).get("match", False))
                if match:
                    covered.append(g)
                    pairs[p] = g
                    break
        matched = {}
        for p, g in pairs.items():
            asks = {dim: DIMENSION.format(datasets=datasets, query=d.query, gold_hypo=d.gold, gen_hypo=hypothesis,
                                          question=QUESTIONS[dim])
                    for dim in QUESTIONS}
            var_reply, rel_reply = await asyncio.gather(*(ask(f"grader-{dim}-{p}", q) for dim, q in asks.items()))
            v, r = var_score(var_reply), rel_score(rel_reply)
            matched[f"P{p}||G{g}"] = {"var": v, "rel": r, "var_reply": var_reply, "rel_reply": rel_reply,
                                      "accuracy_score": 1.0 * v["f1"] * r}
        recall = len(covered) / len(gold_subs) if gold_subs else 0.0
        # Their -1 for a reply that does not parse would make the reward negative.
        for m in matched.values():
            m["accuracy_score"] = max(m["accuracy_score"], 0.0)
        mean = sum(m["accuracy_score"] for m in matched.values()) / len(gen_subs) if gen_subs else 0.0
        return {"gold_sub_hypo": gold_subs, "gen_sub_hypo": gen_subs, "matched": matched,
                "recall_context": recall, "mean_accuracy_score": mean, "final_score": recall * mean}


    async def check(self, query: str, answer: str, basis: dict | None, turns: list[dict], ask) -> dict | None:
        """CHECK, each condition and the pass (all of them) with a reason; None with no answer."""
        if not answer.strip():
            return None
        prompt = CHECK.format(query=query, answer=answer_str(basis, answer), record=record_str(turns)) + VERDICT
        for n in range(3):
            reply = await ask(f"check-{n}", prompt)
            got = as_json(reply)
            if isinstance(got, dict) and all(isinstance(got.get(k), bool) for k in PARTS):
                return {**{k: got[k] for k in PARTS}, "pass": all(got[k] for k in PARTS),
                        "reason": str(got.get("reason", "")), "reply": reply}
        return {"pass": None, "reason": "no verdict", "reply": reply}

    async def finalize(self, task: vf.Task, episode: vf.Episode) -> None:
        """On the agent's trace: the reward, DiscoveryBench's final_score of the
        user's answer; how the session went as metrics; the whole session on the
        trace's info, for the viewer."""
        owner = next((t for t in episode.by_agent.get("agent", []) if t.id in self._sessions), None)
        if owner is None:
            for t in episode.by_agent.get("agent", []):
                t.errors.append(vf.Error(type="NoSession", message="the session did not finish"))
                t.ok = False
            return
        s = self._sessions.pop(owner.id)
        mine = [t for t in s["turns"] if t["who"] == "agent"]
        theirs = [t for t in s["turns"] if t["who"] == "user" and t["kind"] != "request"]
        runs = [step for t in mine for step in t["steps"]]
        owner.info["session"] = s
        understood = (s["checks"].get("accurate") or {}).get("pass")
        reward = s["grade"]["final_score"] * float(bool(understood))
        owner.record_metrics({
            "final_score": s["grade"]["final_score"], "context_recall": s["grade"]["recall_context"],
            **({"check_accurate": float(understood)} if understood is not None else {}),
            **{f"check_{k}": float(s["checks"]["accurate"][k]) for k in PARTS
               if isinstance((s["checks"].get("accurate") or {}).get(k), bool)},
            "message_words": sum(len((t["text"] or "").split()) for t in mine) / max(len(mine), 1),
            "messages_cut": float(sum("shown" in t for t in mine)),
            "reward": reward,
            "agent_tokens": float(sum(t.num_output_tokens for t in episode.by_agent.get("agent", []))),
            "answered": float(bool(s["answer"].strip())), "forced": float(s["ended"] != "answer"),
            "user_turns": float(len(theirs)), "code_runs": float(len(runs)),
            "code_errors": float(sum(bool(ERROR.search(x["output"])) for x in runs)),
            **{f"user_{kind}": float(sum(t["kind"] == kind for t in theirs)) for kind in ("answer", "feedback", "continue")},
        })
        owner.record_reward("reward", reward)


__all__ = ["DiscoveryTaskset", "DiscoveryEnv", "DiscoveryEnvConfig"]
