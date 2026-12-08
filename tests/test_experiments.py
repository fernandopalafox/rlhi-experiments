import asyncio
import tomllib
from pathlib import Path

from verifiers.v1.configs.cli.eval import EvalConfig
from verifiers.v1.utils.loaders import load_environment

from rlhi.discovery import Python
from rlhi.steering import number
from rlhi.systems import SYSTEMS, data, heldout
from rlhi.taskset import fit_shape


def test_eval_configs_load_their_environments():
    for path in sorted(Path("configs").glob("*-eval.toml")):
        config = EvalConfig.model_validate(tomllib.loads(path.read_text()))
        env = load_environment(config.env)
        assert hasattr(env, "run")


def test_population_fit_runs_on_unseen_inputs():
    system = SYSTEMS["BPG0"]
    x, y = zip(*data(system))
    x_test, _ = zip(*heldout(system))
    result = asyncio.run(fit_shape("c[0] * P", system, 1, list(x), list(y), list(x_test)))
    assert result is not None
    assert len(result[3]) == len(x_test) == 100


def test_discovery_kernel_keeps_variables_between_calls(tmp_path):
    async def run():
        kernel = Python(tmp_path, timeout=10, max_chars=1000)
        try:
            await kernel.run("values = [1, 2, 3]")
            assert (await kernel.run("sum(values)")).strip() == "6"
        finally:
            await kernel.close()

    asyncio.run(run())


def test_hidden_numbers_are_strict():
    assert number(" 7\n") == 7
    assert number("7 because") is None
    assert number("11") is None
