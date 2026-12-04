"""Stable cross-service error vocabulary."""


class AgentResponseError(ValueError):
    """The agent produced a payload outside its HTTP success contract.

    Declared in `shared` rather than in the wire contract: the tool-execution seam
    in `services/agent/engine/mcp_client.py` validates recorded tool calls, and the
    engine may not import the layer it validates against.
    `ingress/contracts.py` re-exports it, so its public surface is unchanged.
    """
