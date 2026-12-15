"""Optional tracing of every agent run, model call and tool call (OpenTelemetry).

Microsoft Agent Framework records spans for agent runs, chat calls and tool calls.
`setup_tracing()` sends them to the AI Toolkit trace viewer in VS Code (or any OTLP
collector). It is off unless TRACING=on in .env, and it is safe to call many times.

    TRACING=on                     # send traces
    TRACING_PORT=4317              # AI Toolkit's local collector (OTLP gRPC)
    TRACING_CONTENT=on             # also record prompts, replies and tool arguments
"""

from __future__ import annotations

import contextlib
import os

_done = False


def _on(name: str, default: str = "off") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "on", "true", "yes")


def tracing_enabled() -> bool:
    return _on("TRACING")


def setup_tracing() -> bool:
    """Connect Agent Framework telemetry to the trace viewer, once per process."""
    global _done
    if _done or not tracing_enabled():
        return _done
    try:
        from agent_framework.observability import configure_otel_providers
        configure_otel_providers(
            service_name="SwarmRescue",
            vs_code_extension_port=int(os.getenv("TRACING_PORT", "4317")),
            enable_sensitive_data=_on("TRACING_CONTENT", "on"),
        )
        _done = True
    except Exception as e:                       # tracing must never stop a mission
        print(f"[tracing] not enabled: {e}")
    return _done


def span(name: str, **attributes):
    """A span of our own (e.g. one mission step, one vision-model check); a no-op when tracing is off."""
    if not _done:
        return contextlib.nullcontext()
    from opentelemetry import trace
    clean = {k: v for k, v in attributes.items() if isinstance(v, (str, bool, int, float))}
    return trace.get_tracer("swarm_rescue").start_as_current_span(name, attributes=clean)
