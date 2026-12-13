"""Study-planner agent with a REAL small open-weight model, traced with Sentry.

Model: HuggingFaceTB/SmolLM2-135M-Instruct (Apache-2.0), quantized ONNX,
run fully offline via ONNX Runtime. Token usage is measured with the
model's own tokenizer.json on the exact prompt/completion ids.

Honesty notes (correction of the original baseline in ../agent.py):
- The original agent.py planner is deterministic rules, NOT a model; its
  "tokens" were whitespace word counts. It is kept only as a labeled
  simulated baseline.
- The broken first estimate_pages call (min_per_page=0) is a deliberate
  caller-side fault injection in BOTH versions, not a model error.

If SENTRY_DSN is set, traces go to Sentry; otherwise envelopes are
captured to evidence/envelopes-real.json for offline verification.
"""
import json, os, time
from contextlib import contextmanager

import sentry_sdk
from sentry_sdk.transport import Transport
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_NAME = "SmolLM2-135M-Instruct"
MODEL_REPO = "onnx-community/SmolLM2-135M-Instruct-ONNX (base: HuggingFaceTB/SmolLM2-135M-Instruct)"
MODEL_FILE = "onnx/model_quantized.onnx"
MODEL_LICENSE = "Apache-2.0"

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
                release="study-agent@0.3.0-real")

@contextmanager
def span(op, name, **attrs):
    a = {"sentry.op": op}; a.update(attrs)
    with sentry_sdk.start_span(name=name, attributes=a) as s:
        yield s

def tool_schedule(hours_per_day, days):
    return {"total_hours": hours_per_day * days, "sessions": days,
            "per_session_min": int(hours_per_day * 60)}

def tool_estimate_pages(pages, min_per_page):
    if min_per_page <= 0:
        raise ValueError("min_per_page must be positive")
    return {"reading_hours": round(pages * min_per_page / 60, 2)}

def traced_tool(name, fn, **args):
    with span("gen_ai.execute_tool", f"execute_tool {name}") as sp:
        sp.set_attribute("gen_ai.tool.name", name)
        sp.set_attribute("gen_ai.tool.call.arguments", json.dumps(args))
        try:
            out = fn(**args)
            sp.set_attribute("gen_ai.tool.call.result", json.dumps(out))
            sp.status = "ok"
            return out
        except Exception as e:
            sp.set_attribute("error.type", type(e).__name__)
            sp.status = "internal_error"
            raise

def generate(sess, tok, prompt, max_new=64):
    ids = tok.encode(prompt).ids
    in_tok = len(ids)
    past = {f"past_key_values.{i}.{kv}": np.zeros((1, 3, 0, 64), np.float32)
            for i in range(30) for kv in ("key", "value")}
    cur, generated = ids, []
    for step in range(max_new):
        feeds = {"input_ids": np.array([cur], np.int64),
                 "attention_mask": np.ones((1, in_tok + len(generated)), np.int64),
                 "position_ids": np.array(
                     [list(range(in_tok - len(cur) + len(generated),
                                 in_tok + len(generated)))], np.int64),
                 **past}
        outs = sess.run(None, feeds)
        nxt = int(np.argmax(outs[0][0, -1]))
        past = {f"past_key_values.{i}.{kv}": outs[1 + 2 * i + (kv == "value")]
                for i in range(30) for kv in ("key", "value")}
        if nxt == 2:  # eos
            break
        generated.append(nxt)
        cur = [nxt]
    return in_tok, generated

def main():
    model_dir = os.environ.get("MODEL_DIR", "model")
    sess = ort.InferenceSession(os.path.join(model_dir, "model_quantized.onnx"),
                                providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    goal = "electrical circuits exam in two weeks, 280 pages of notes"
    prompt = ("<|im_start|>user\nI have an electrical circuits exam in two "
              "weeks and 280 pages of notes. I can study 2 hours a day. "
              "What should my study plan cover?<|im_end|>\n"
              "<|im_start|>assistant\n")
    metrics = {"model": MODEL_NAME, "model_repo": MODEL_REPO,
               "model_file": MODEL_FILE, "license": MODEL_LICENSE,
               "fault_injection": "caller-side min_per_page=0 first attempt "
                                  "(deliberate, not a model error)"}
    with span("gen_ai.invoke_agent", "invoke_agent study-planner-real") as txn:
        txn.set_attribute("gen_ai.agent.name", "study-planner-real")
        t0 = time.time()
        with span("gen_ai.chat", f"chat {MODEL_NAME}") as sp:
            in_tok, gen_ids = generate(sess, tok, prompt)
            reply = tok.decode(gen_ids).strip()
            out_tok = len(gen_ids)
            sp.set_attribute("gen_ai.request.model", MODEL_NAME)
            sp.set_attribute("gen_ai.system", "onnxruntime-local")
            sp.set_attribute("gen_ai.usage.input_tokens", in_tok)
            sp.set_attribute("gen_ai.usage.output_tokens", out_tok)
            sp.set_attribute("gen_ai.response.finish_reasons",
                             ["length" if out_tok >= 64 else "stop"])
        metrics.update({"input_tokens": in_tok, "output_tokens": out_tok,
                        "model_reply": reply,
                        "model_latency_s": round(time.time() - t0, 2)})
        sched = traced_tool("schedule", tool_schedule,
                            hours_per_day=2, days=14)
        try:  # deliberate caller-side fault injection, labeled as such
            traced_tool("estimate_pages", tool_estimate_pages,
                        pages=280, min_per_page=0)
        except ValueError:
            pass
        est = traced_tool("estimate_pages", tool_estimate_pages,
                          pages=280, min_per_page=3)
        summary = (f"14 days x 2h = {sched['total_hours']}h; reading needs "
                   f"{est['reading_hours']}h; fits with "
                   f"{round(sched['total_hours'] - est['reading_hours'], 2)}h spare.")
        metrics["summary"] = summary
        txn.status = "ok"
    print(json.dumps(metrics, indent=1))
    sentry_sdk.flush(timeout=5)
    os.makedirs("evidence", exist_ok=True)
    with open("evidence/envelopes-real.json", "w") as f:
        json.dump(CAPTURED, f, indent=1)
    with open("evidence/metrics-real.json", "w") as f:
        json.dump(metrics, f, indent=1)
    print("envelopes captured:", len(CAPTURED),
          "| sent to Sentry:", bool(dsn))

if __name__ == "__main__":
    main()
