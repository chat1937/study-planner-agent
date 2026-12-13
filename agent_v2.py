"""Study-planner agent v2: real LLM (gpt-6.3-astra, reasoning max) + tools,
traced with Sentry gen_ai spans.

Failure mode under test: context bloat. The lookup_topic tool returns a
long textbook excerpt (~2.5k tokens). The naive agent appends the full
raw tool output to its history and resends everything on every model
call. The fixed agent compresses tool results to the key facts before
appending, and validates tool arguments.

Usage:
  python agent_v2.py --mode naive|fixed --runs 10
If SENTRY_DSN is set, traces go to Sentry; otherwise envelopes are
captured to evidence/envelopes-<mode>.json. Per-run metrics (real API
usage) are written to evidence/metrics-<mode>.json.
No credentials are read or stored here: API access goes through the
custom.openai connector's credential surrogate.
"""
import argparse, json, os, sys, time, urllib.request, urllib.error
from contextlib import contextmanager

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response

import sentry_sdk
from sentry_sdk.transport import Transport

MODEL = "gpt-6.3-astra"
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
sentry_sdk.init(dsn=dsn, transport=None if dsn else CaptureTransport(),
                traces_sample_rate=1.0, environment="challenge",
                release="study-agent@0.2.0")

@contextmanager
def span(op, name, **attrs):
    a = {"sentry.op": op}; a.update(attrs)
    with sentry_sdk.start_span(name=name, attributes=a) as s:
        yield s

# --- tools -------------------------------------------------------------
EXCERPT = ("Kirchhoff's current law states that the algebraic sum of currents "
           "entering a node is zero. Kirchhoff's voltage law states that the "
           "algebraic sum of voltages around any closed loop is zero. "
           "Thevenin's theorem replaces a linear network with a voltage "
           "source in series with a resistance. Norton's theorem uses a "
           "current source in parallel. Superposition applies to linear "
           "circuits with multiple independent sources. Maximum power "
           "transfer occurs when load resistance equals Thevenin resistance. "
           "Capacitors block DC in steady state; inductors act as shorts. "
           "The time constant of an RC circuit is R times C. ") * 14

def tool_lookup_topic(topic):
    return {"topic": topic, "pages": 280, "difficulty": "medium",
            "excerpt": EXCERPT}

def tool_schedule(hours_per_day, days):
    if hours_per_day <= 0 or days <= 0:
        raise ValueError("hours_per_day and days must be positive")
    return {"total_hours": hours_per_day * days, "sessions": days}

def tool_estimate_pages(pages, min_per_page):
    if min_per_page <= 0 or min_per_page > 30:
        raise ValueError("min_per_page out of range (0, 30]")
    return {"reading_hours": round(pages * min_per_page / 60, 2)}

TOOLS_IMPL = {"lookup_topic": tool_lookup_topic, "schedule": tool_schedule,
              "estimate_pages": tool_estimate_pages}

TOOLS_SCHEMA = [
    {"type": "function", "name": "lookup_topic",
     "description": "Look up study material for a topic. Returns page count, difficulty and a textbook excerpt.",
     "parameters": {"type": "object", "properties": {
         "topic": {"type": "string"}}, "required": ["topic"],
         "additionalProperties": False}},
    {"type": "function", "name": "schedule",
     "description": "Compute total study hours from hours per day and number of days.",
     "parameters": {"type": "object", "properties": {
         "hours_per_day": {"type": "number"}, "days": {"type": "integer"}},
         "required": ["hours_per_day", "days"], "additionalProperties": False}},
    {"type": "function", "name": "estimate_pages",
     "description": "Estimate reading hours for a page count at a given minutes-per-page rate.",
     "parameters": {"type": "object", "properties": {
         "pages": {"type": "integer"}, "min_per_page": {"type": "number"}},
         "required": ["pages", "min_per_page"], "additionalProperties": False}},
]

def call_model(input_items):
    payload = {"model": MODEL, "input": input_items, "tools": TOOLS_SCHEMA,
               "reasoning": {"effort": "max"}, "max_output_tokens": 800}
    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    add_surrogate_to_request(req, "custom.openai", allowed_hosts=["api.openai.com"])
    opener = urllib.request.build_opener(
        type("NR", (urllib.request.HTTPRedirectHandler,),
             {"redirect_request": lambda s, *a: (_ for _ in ()).throw(RuntimeError("redirect refused"))})())
    try:
        with opener.open(req, timeout=180) as r:
            return r.status, read_json_response(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode(errors="replace"))

def compress(name, out):
    """Fixed mode: keep only the facts the planner needs."""
    if name == "lookup_topic":
        return {"topic": out["topic"], "pages": out["pages"],
                "difficulty": out["difficulty"]}
    return out

SCENARIOS = [
    "electrical circuits exam in 14 days, 2 hours per day",
    "JLPT N1 vocabulary, exam in 30 days, 1.5 hours per day",
    "linear algebra final in 10 days, 3 hours per day",
    "TOEIC test in 21 days, 1 hour per day",
    "thermodynamics midterm in 7 days, 2.5 hours per day",
    "German A2 exam in 28 days, 1 hour per day",
    "signals and systems final in 12 days, 2 hours per day",
    "statistics quiz in 5 days, 2 hours per day",
    "electromagnetics exam in 18 days, 1.5 hours per day",
    "control theory final in 16 days, 2 hours per day",
]

def run_agent(goal, mode):
    m = {"goal": goal, "mode": mode, "model_calls": 0, "input_tokens": 0,
         "output_tokens": 0, "reasoning_tokens": 0, "tool_calls": 0,
         "tool_failures": 0, "duplicate_tool_calls": 0, "success": False}
    seen = set()
    items = [{"role": "system", "content":
              "You are a study-planner agent. Use lookup_topic to get the "
              "material, then schedule and estimate_pages, then give a "
              "one-paragraph plan with the numbers. Be concise."},
             {"role": "user", "content": f"Plan my study: {goal}"}]
    t0 = time.time()
    with span("gen_ai.invoke_agent", "invoke_agent study-planner-v2") as txn:
        txn.set_attribute("gen_ai.agent.name", "study-planner-v2")
        txn.set_attribute("agent.mode", mode)
        for _ in range(6):
            with span("gen_ai.chat", f"chat {MODEL}") as sp:
                status, data = call_model(items)
                sp.set_attribute("gen_ai.request.model", MODEL)
                sp.set_attribute("gen_ai.system", "openai")
                if status != 200:
                    sp.status = "internal_error"
                    m["error"] = str(data)[:300]
                    break
                u = data.get("usage", {})
                m["model_calls"] += 1
                m["input_tokens"] += u.get("input_tokens", 0)
                m["output_tokens"] += u.get("output_tokens", 0)
                m["reasoning_tokens"] += (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
                sp.set_attribute("gen_ai.usage.input_tokens", u.get("input_tokens", 0))
                sp.set_attribute("gen_ai.usage.output_tokens", u.get("output_tokens", 0))
            outputs = data.get("output", [])
            calls = [o for o in outputs if o.get("type") == "function_call"]
            items += outputs
            if not calls:
                m["success"] = True
                m["final"] = data.get("output_text") or "".join(
                    c.get("text", "") for o in outputs
                    for c in o.get("content", []) if c.get("type") == "output_text")
                break
            for c in calls:
                name, args = c["name"], json.loads(c["arguments"])
                key = name + json.dumps(args, sort_keys=True)
                if key in seen:
                    m["duplicate_tool_calls"] += 1
                seen.add(key)
                m["tool_calls"] += 1
                with span("gen_ai.execute_tool", f"execute_tool {name}") as sp:
                    sp.set_attribute("gen_ai.tool.name", name)
                    sp.set_attribute("gen_ai.tool.call.arguments", c["arguments"])
                    try:
                        out = TOOLS_IMPL[name](**args)
                        sp.status = "ok"
                    except Exception as e:
                        m["tool_failures"] += 1
                        sp.status = "internal_error"
                        sp.set_attribute("error.type", type(e).__name__)
                        out = {"error": str(e)}
                shown = compress(name, out) if mode == "fixed" else out
                items.append({"type": "function_call_output",
                              "call_id": c["call_id"],
                              "output": json.dumps(shown)})
        txn.status = "ok" if m["success"] else "internal_error"
    m["latency_s"] = round(time.time() - t0, 2)
    return m

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["naive", "fixed"], required=True)
    ap.add_argument("--runs", type=int, default=10)
    a = ap.parse_args()
    results = []
    for goal in SCENARIOS[:a.runs]:
        r = run_agent(goal, a.mode)
        results.append(r)
        print(json.dumps({k: r[k] for k in
              ("mode", "model_calls", "input_tokens", "output_tokens",
               "tool_calls", "tool_failures", "duplicate_tool_calls",
               "success", "latency_s")}))
    sentry_sdk.flush(timeout=5)
    os.makedirs("evidence", exist_ok=True)
    with open(f"evidence/metrics-{a.mode}.json", "w") as f:
        json.dump(results, f, indent=1)
    if not dsn:
        with open(f"evidence/envelopes-{a.mode}.json", "w") as f:
            json.dump(CAPTURED, f)
    tot = {k: sum(r[k] for r in results) for k in
           ("model_calls", "input_tokens", "output_tokens", "tool_calls",
            "tool_failures", "duplicate_tool_calls")}
    tot["successes"] = sum(r["success"] for r in results)
    tot["avg_latency_s"] = round(sum(r["latency_s"] for r in results) / len(results), 2)
    print("TOTAL", a.mode, json.dumps(tot))
