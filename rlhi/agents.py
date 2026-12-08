"""Client settings shared by environments with frozen external agents."""

import verifiers.v1 as vf

POLICY_SERVER_ONLY = ("return_token_ids", "top_k", "min_p")


def off_policy_server(agent: vf.AgentConfig) -> vf.AgentConfig:
    """Keep training-only sampling extras off a frozen agent's external API."""
    sampling = agent.sampling or vf.Sampling()
    extra = {key: None for key in POLICY_SERVER_ONLY} | dict(getattr(sampling, "extra_body", None) or {})
    return agent.model_copy(update={"sampling": sampling.model_copy(update={"extra_body": extra})})
