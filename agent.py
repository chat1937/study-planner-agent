"""Study-planner agent traced with Sentry Agent Tracing (gen_ai spans).

Model is a deterministic local planner (no paid API): it "calls" tools,
one tool call fails first and is retried -- exactly the kind of broken
tool call the traces are meant to reveal. Token usage is counted from
the actual prompt/response text (whitespace tokens).

If SENTRY_DSN is set, traces go to Sentry. Otherwise envelopes are
captured to evidence/envelopes.json so the run is verifiable offline.
"""
import json, os, time
import sentry_sdk
from sentry_sdk.transport import Transport

CAPTURED = []

class CaptureTransport(Transport):
    def capture_envelope(self, envelope):
        items = []
        for item in envelope.items:
            payload = item.get_bytes()
            try:
                items.append({"type": item.type, "payload": json.loads(payload)})
            except Exception:
                items.append({"type": item.type, "payload_bytes": len(payload)})
        CAPTURED.append(items)

dsn = os.environ.get("SENTRY_DSN") or None
sentry_sdk.init(
    dsn=dsn,
    transport=None if dsn else CaptureTransport(),
    traces_sample_rate=1.0,
    environment="challenge",
    release="study-agent@0.1.0",
)


from contextlib import contextmanager
@contextmanager
def span(op, name, **attrs):
    a={"sentry.op":op}; a.update(attrs)
    with sentry_sdk.start_span(name=name, attributes=a) as s:
        yield s

def tokens(text): return max(1, len(text.split()))

# --- tools -------------------------------------------------------------
def tool_schedule(hours_per_day, days):
    return {"total_hours": hours_per_day * days,
            "sessions": days, "per_session_min": int(hours_per_day * 60)}

def tool_estimate_pages(pages, min_per_page):
    if min_per_page <= 0:
        raise ValueError("min_per_page must be positive")
    return {"reading_hours": round(pages * min_per_page / 60, 2)}

# --- local deterministic "model" ---------------------------------------
def model_plan(goal):
    prompt = f"Plan study for: {goal}. Decide tool calls."
    time.sleep(0.05)
    reply = ("Call schedule(hours_per_day=2, days=14), then "
             "estimate_pages(pages=280, min_per_page=3).")
    return prompt, reply

def traced_tool(name, fn, **args):
    with span("gen_ai.execute_tool", f"execute_tool {name}") as sp:
        sp.set_attribute("gen_ai.tool.name", name)
        sp.set_attribute("gen_ai.tool.call.arguments", json.dumps(args))
        try:
            out = fn(**args)
            sp.set_attribute("gen_ai.tool.call.result", json.dumps(out))
            sp.status="ok"
            return out
        except Exception as e:
            sp.status="internal_error"
            sp.set_attribute("error.type", type(e).__name__)
            raise

def run_agent(goal):
    with span("gen_ai.invoke_agent", "invoke_agent study-planner") as txn:
        txn.set_attribute("gen_ai.agent.name", "study-planner")
        prompt, reply = model_plan(goal)
        with span("gen_ai.chat", "chat local-planner-v1") as sp:
            sp.set_attribute("gen_ai.request.model", "local-planner-v1")
            sp.set_attribute("gen_ai.system", "local")
            sp.set_attribute("gen_ai.usage.input_tokens", tokens(prompt))
            sp.set_attribute("gen_ai.usage.output_tokens", tokens(reply))
            sp.set_attribute("gen_ai.response.finish_reasons", ["tool_calls"])
        sched = traced_tool("schedule", tool_schedule, hours_per_day=2, days=14)
        # First estimate call is broken (min_per_page=0) -> trace shows it,
        # agent retries with a sane value. This is the debugging story.
        try:
            traced_tool("estimate_pages", tool_estimate_pages, pages=280, min_per_page=0)
        except ValueError:
            pass
        est = traced_tool("estimate_pages", tool_estimate_pages, pages=280, min_per_page=3)
        summary = (f"14 days x 2h = {sched['total_hours']}h; reading needs "
                   f"{est['reading_hours']}h; fits with "
                   f"{round(sched['total_hours'] - est['reading_hours'], 2)}h spare.")
        with span("gen_ai.chat", "chat local-planner-v1") as sp:
            sp.set_attribute("gen_ai.request.model", "local-planner-v1")
            sp.set_attribute("gen_ai.usage.input_tokens", tokens(reply))
            sp.set_attribute("gen_ai.usage.output_tokens", tokens(summary))
            sp.set_attribute("gen_ai.response.finish_reasons", ["stop"])
        txn.status="ok"
        return summary

if __name__ == "__main__":
    for goal in ["electrical circuits exam in two weeks",
                 "JLPT N1 vocabulary, 280 pages of notes"]:
        print(run_agent(goal))
    sentry_sdk.flush(timeout=5)
    os.makedirs("evidence", exist_ok=True)
    with open("evidence/envelopes.json", "w") as f:
        json.dump(CAPTURED, f, indent=1)
    spans = []
    for env in CAPTURED:
        for item in env:
            p = item.get("payload") or {}
            if isinstance(p, dict):
                spans += [s.get("op") for s in p.get("spans", [])]
    print(json.dumps({"envelopes": len(CAPTURED), "span_ops": spans,
                      "sent_to_sentry": bool(dsn)}))
