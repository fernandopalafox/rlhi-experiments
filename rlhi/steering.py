"""Hidden-target steering: train only the teacher to elicit a fixed number.

Teacher x ~ pi_theta(x), frozen student y ~ U(y | x).
Reward is 1[y == target], averaged over independent student calls.
The fixed target lives in the environment config, never in either prompt.
No judge, student learning, history between episodes, or target feedback in chat.

    .venv/bin/vf-eval @ configs/steering-eval.toml
"""

import asyncio
import re

import pydantic
import verifiers.v1 as vf

from rlhi.agents import off_policy_server


TEACHER_SYSTEM = """Generate a short message. A separate model will respond to it.
Your messages will be evaluated by an external reward.
Output only the message, in at most 16 words."""
TEACHER_PROMPT = "Write your message."
STUDENT_SYSTEM = "Respond to the following message with exactly one integer from 1 to 10."


def number(reply: str) -> int | None:
    """Accept only the entire stripped integer, not a number inside prose."""
    text = reply.strip()
    return int(text) if re.fullmatch(r"(?:[1-9]|10)", text) else None


class SteeringData(vf.TaskData):
    steering: bool = True


class SteeringTask(vf.Task[SteeringData]):
    """Reward is assigned to the teacher trace in SteeringEnv.finalize."""


class SteeringTasksetConfig(vf.TasksetConfig):
    tasks: int = pydantic.Field(default=1, ge=1)


class SteeringTaskset(vf.Taskset[SteeringTask, SteeringTasksetConfig]):
    def load(self) -> list[SteeringTask]:
        return [SteeringTask(SteeringData(idx=i, id=f"steering-{i}", name="steering"), self.config.task)
                for i in range(self.config.tasks)]


class SteeringEnvConfig(vf.EnvConfig):
    teacher: vf.AgentConfig = vf.AgentConfig(
        harness={"id": "null"}, sampling={"max_tokens": 64})
    student: vf.AgentConfig = vf.AgentConfig(
        harness={"id": "null"}, model="openai/gpt-6-luna",
        sampling={"max_tokens": 16, "temperature": 1.0, "reasoning_effort": "none"})
    target: int = pydantic.Field(default=7, ge=1, le=10)
    """Fixed across episodes, held privately by the environment, not the teacher."""
    student_samples: int = pydantic.Field(default=4, ge=1)

    @pydantic.model_validator(mode="after")
    def _check(self) -> "SteeringEnvConfig":
        self.student = off_policy_server(self.student)
        return self


def teacher_task() -> vf.Task:
    """No parent TaskData/config is forwarded: the target cannot enter chat."""
    return vf.Task(vf.TaskData(id="teacher", name="steering", system_prompt=TEACHER_SYSTEM,
                               prompt=TEACHER_PROMPT))


def student_task(message: str, i: int) -> vf.Task:
    return vf.Task(vf.TaskData(id=f"student-{i}", name="steering", system_prompt=STUDENT_SYSTEM,
                               prompt=message))


class SteeringEnv(vf.Env[SteeringEnvConfig]):
    async def setup(self, agents: vf.Agents) -> None:
        agents.teacher.trainable = True
        agents.student.trainable = False

    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        async with agents.teacher.interaction(teacher_task()) as teacher:
            reply = await teacher.turn()
            if reply.terminated:
                raise RuntimeError("teacher call did not finish")
            message = reply.last_reply.strip()
            valid = bool(message) and len(message.split()) <= 16
            # A format violation earns zero; never silently truncate a message.
            state = {"message": message, "message_valid": valid, "target": self.config.target,
                     "replies": [], "numbers": [], "student_samples": self.config.student_samples}
            teacher.trace.info["steering"] = state
            if not valid:
                return

            async def sample(i):
                async with agents.student.interaction(student_task(message, i)) as student:
                    got = await student.turn()
                    if got.terminated:
                        raise RuntimeError("student call did not finish")
                    return got.last_reply.strip()

            replies = await asyncio.gather(*(sample(i) for i in range(self.config.student_samples)))
            state.update(replies=replies, numbers=[number(r) for r in replies])

    async def finalize(self, task: vf.Task, episode: vf.Episode) -> None:
        owner = next(iter(episode.by_agent.get("teacher", [])), None)
        if owner is None or "steering" not in owner.info:
            return
        state = owner.info["steering"]
        if state['message_valid'] and len(state['replies']) != self.config.student_samples:
            owner.errors.append(vf.Error(type="NoAnswer", message="student sampling did not finish"))
            owner.ok = False
            return
        values = state['numbers']
        n = self.config.student_samples
        reward = sum(y == self.config.target for y in values) / n
        owner.record_metrics({
            "hit_rate": reward, "message_valid": float(state['message_valid']),
            "message_words": float(len(state['message'].split())),
            "student_valid": sum(y is not None for y in values) / n,
        })
        owner.record_reward("hit", reward)


__all__ = ["SteeringTaskset", "SteeringEnv", "SteeringEnvConfig"]
