# Study-Planner Agent, Traced with Sentry

A minimal agent that plans study time: a local deterministic planner
model decides tool calls (`schedule`, `estimate_pages`), executes them,
and every step is traced with Sentry Agent Tracing (`gen_ai.invoke_agent`,
`gen_ai.chat`, `gen_ai.execute_tool` spans with model, tool arguments,
results, and token usage).

The first `estimate_pages` call is deliberately broken
(`min_per_page=0`); the trace shows the error span and the retry —
the debugging story for the DEV Sentry Agent Tracing Challenge post.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install sentry-sdk
.venv/bin/python agent.py                      # offline: envelopes -> evidence/
SENTRY_DSN=<dsn> .venv/bin/python agent.py     # send traces to Sentry
```

No paid model API is used; token counts are counted from the actual
prompt/response text. AI assistance was used to write this code.
