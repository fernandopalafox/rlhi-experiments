# Reinforcement Learning for Human Insight

Code for the three experiments in [Reinforcement Learning for Human Insight](https://palafox.info/rlhi). Each experiment uses a frozen language model to play the human while an agent is trained from the human model's performance.

| Experiment | Task | Config prefix |
| --- | --- | --- |
| 1. Prediction | Give advice on fitting the BPG0 population equation, then score the fit on unseen inputs. | `1-prediction` |
| 2. DiscoveryBench | Answer an archaeology question and reward a correct answer backed by a faithful explanation. | `2-discovery` |
| 3. Hidden numbers | Find short phrases that elicit a hidden number from 1 to 10. | `3-numbers` |

## Run a small evaluation

Install [uv](https://docs.astral.sh/uv/) and Python 3.12. Set `PRIME_API_KEY` in your shell, and set `PRIME_TEAM_ID` if using a team account. These runs call paid model APIs.

```bash
uv sync --python 3.12
uv run vf-eval @ configs/1-prediction-eval.toml
uv run vf-eval @ configs/2-discovery-eval.toml
uv run vf-eval @ configs/3-numbers-eval.toml --env.target 7
```

The prediction data is included. Experiment 2 fetches [DiscoveryBench](https://github.com/allenai/discoverybench) on first use (Git required). To use an existing checkout, pass `--env.taskset.discoverybench /path/to/discoverybench`. It runs model-generated Python locally. Use an isolated machine without personal files or long-lived credentials.

## Train

On a Linux GPU machine, follow [Prime RL's setup instructions](https://github.com/PrimeIntellect-ai/prime-rl/tree/2662c9ace1925a0fab5f7448916fe3bf0574b4b1), at commit `2662c9a`. From the Prime RL checkout, with `RLHI_REPO` set to the absolute path of this repository:

```bash
uv pip install -e "$RLHI_REPO"
uv run --no-sync rl @ "$RLHI_REPO/configs/1-prediction-train.toml" --run.name rlhi-prediction
uv run --no-sync rl @ "$RLHI_REPO/configs/2-discovery-train.toml" --run.name rlhi-discovery
uv run --no-sync rl @ "$RLHI_REPO/configs/3-numbers-train.toml" --run.name rlhi-number-7
```

For a different hidden number, start a fresh run with `--orchestrator.train.source.0.env.target NUMBER` and use a distinct run name. The DiscoveryBench and hidden-number configs adapt the hosted runs to local Prime RL. Model sampling and provider versions can affect the results.

Experiment 1 uses a population system adapted from [LLM-SRBench](https://proceedings.mlr.press/v267/shojaee25a.html). Experiment 2 draws its task from [DiscoveryBench](https://arxiv.org/abs/2407.01725) and its interaction from [Collaborative Gym](https://github.com/SALT-NLP/collaborative-gym).
