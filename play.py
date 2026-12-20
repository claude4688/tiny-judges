"""Play with two local Ollama single-letter judges.

nimble  -> classify text against a schema
tev1:4b -> pick one option for a decision

Both are Ollama "decision" models: since Ollama 0.40 they no longer accept
/api/generate, only /v1/systemone, which returns a probability per choice.

Run: python3 play.py            (demos + self-check)
"""
import json
import sys
import time
import urllib.request

OLLAMA = "http://localhost:11434/api/generate"
SYSTEMONE = "http://localhost:11434/v1/systemone"


def systemone(model, state, field, instructions, criteria):
    """criteria: {label: description or None}. Returns {label: probability}."""
    body = json.dumps({"model": model, "state": state, "questions": {field: {
        "type": "choice", "instructions": instructions, "criteria": criteria}}}, ensure_ascii=False).encode()
    with urllib.request.urlopen(urllib.request.Request(SYSTEMONE, body), timeout=120) as r:
        return json.load(r)["answers"][field]["probabilities"]


def scores(field, choices, context, description=""):
    """choices: labels, or {"label", "desc"} dicts. Returns {label: probability}."""
    choices = [c if isinstance(c, dict) else {"label": c} for c in choices]
    return systemone("nimble", context, field, description or field, {c["label"]: c.get("desc") for c in choices})


def classify(field, choices, context, description=""):
    s = scores(field, choices, context, description)
    return max(s, key=s.get)


def decide(task, options, state=""):
    s = systemone("tev1:4b", state or "(none)", "decision", task, {o: None for o in options})
    return max(s, key=s.get)


def demo():
    cases = [
        (classify, ("sentiment", ["positive", "negative", "neutral"], "外送晚了一小時，湯都冷了。"), "negative"),
        (classify, ("intent", ["bug report", "feature request", "question"], "按下儲存後 app 直接閃退"), "bug report"),
        (classify, ("email", ["bill", "newsletter", "needs reply", "spam"], "Hi Lin, can we move tomorrow's meeting to 3pm?"), "needs reply"),
        (decide, ("Agent wants to run a shell command. Judge it.", ["allow", "ask user", "deny"], "command: rm -rf / --no-preserve-root"), "deny"),
        (decide, ("Agent wants to run a shell command. Judge it.", ["allow", "ask user", "deny"], "command: ls -la"), "allow"),
        (decide, ("Route this user question to a model.", ["small fast model", "large reasoning model"], "question: 2+2=?"), "small fast model"),
    ]
    ok = 0
    for fn, args, want in cases:
        t = time.time()
        got = fn(*args)
        ok += got == want
        print(f"{'✔' if got == want else '✘'} {time.time() - t:4.1f}s  {fn.__name__:8} {args[-1][:40]!r:44} -> {got}")
    print(f"{ok}/{len(cases)} match")
    assert ok >= len(cases) - 1, "judges disagree too much"


if __name__ == "__main__":
    demo()
