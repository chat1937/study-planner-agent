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

## Correction & real-model version (2026-12-14)

The original `agent.py` planner is deterministic rules, not a model; its
"token" counts are whitespace word counts, and the broken first
`estimate_pages` call (`min_per_page=0`) is a deliberate caller-side fault
injection, not a model error. It is kept as a labeled simulated baseline.

`agent_real.py` runs a real small open-weight model fully offline:
SmolLM2-135M-Instruct (HuggingFaceTB, Apache-2.0), quantized ONNX from
onnx-community/SmolLM2-135M-Instruct-ONNX, via ONNX Runtime. Input/output
token usage is measured with the model's own `tokenizer.json`
(measured run: 43 input / 64 output tokens, see `evidence/metrics-real.json`).

```bash
pip install sentry-sdk onnxruntime tokenizers numpy
# download model_quantized.onnx + tokenizer.json into ./model/ from
# https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX
python agent_real.py                    # offline: envelopes -> evidence/
SENTRY_DSN=<dsn> python agent_real.py   # send traces to Sentry
```

Demo (no login): https://chat1937.github.io/study-planner-agent/
