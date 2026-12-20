"""Score labeling strategies against my hand labels in gold.json.

Run: python3 eval.py
"""
import json
import random
import string
import time
from collections import Counter

from play import ask, scores
from label import big_label, design_schema

gold = json.load(open("gold.json", encoding="utf-8"))
SCHEMA, ROWS = gold["schema"], gold["rows"]
LABELS = [c["label"] for c in SCHEMA["choices"]]


def ok(row, label):
    return label == row["label"] or label in row.get("also", [])


def old_prompt(text):
    # the first version: ad-hoc text prompt, Ollama's system prompt, labels only
    letters = string.ascii_uppercase
    s = "\n".join(f"  {letters[i]} = {c}" for i, c in enumerate(LABELS))
    out = ask("nimble", f'Schema:\nfield "{SCHEMA["field"]}":\n{s}\n\nContext:\n{text}\n\nField: {SCHEMA["field"]}')
    return LABELS[letters.index(out[0])]



def report(name, labels, t, extra=""):
    acc = sum(ok(r, l) for r, l in zip(ROWS, labels))
    print(f"{name:42} {acc:2}/{len(ROWS)}  {time.time() - t:5.1f}s  {extra}")
    return acc


def purity(labels):
    """Schema-independent score: map each predicted label to the gold label it most often co-occurs with."""
    by = {}
    for r, l in zip(ROWS, labels):
        by.setdefault(l, Counter())[r["label"]] += 1
    best = {l: c.most_common(1)[0][0] for l, c in by.items()}
    return sum(ok(r, best[l]) for r, l in zip(ROWS, labels))


def main():
    texts = [r["text"] for r in ROWS]
    print("== fixed schema (gold.json), accuracy vs my labels")

    t = time.time()
    report("1 old ad-hoc prompt", [old_prompt(x) for x in texts], t)

    t = time.time()
    report("2 official prompt, labels only", [max((s := scores(SCHEMA["field"], LABELS, x, SCHEMA["description"])), key=s.get) for x in texts], t)

    t = time.time()
    probs = [scores(SCHEMA["field"], SCHEMA["choices"], x, SCHEMA["description"]) for x in texts]
    top = [max(p, key=p.get) for p in probs]
    report("3 official prompt + choice descriptions", top, t)

    print("\n   confidence vs correctness (variant 3):")
    for lo, hi in [(0.9, 1.01), (0.7, 0.9), (0, 0.7)]:
        sel = [ok(r, l) for r, l, p in zip(ROWS, top, probs) if lo <= p[l] < hi]
        print(f"   p in [{lo:.1f},{min(hi, 1):.1f}): {sum(sel):2}/{len(sel):2} correct")
    for r, l, p in zip(ROWS, top, probs):
        if not ok(r, l):
            print(f"   ✘ {r['text'][:34]:36} {l} p={p[l]:.2f}, gold {r['label']}")

    for th in (0.7, 0.9):
        t = time.time()
        final, sent = list(top), 0
        for i, (x, l, p) in enumerate(zip(texts, top, probs)):
            if p[l] < th:
                sent += 1
                final[i] = big_label(SCHEMA, x, l)
        report(f"4 = 3, then p<{th} sent to qwen3.6", final, t, f"(qwen saw {sent})")

    t = time.time()
    report("5 qwen3.6 labels everything (reference)", [big_label(SCHEMA, x, None) for x in texts], t)

    print("\n== qwen designs the schema, nimble labels; purity vs my labels")
    for n in (15, 40):
        for seed in (0, 1):
            random.seed(seed)
            t = time.time()
            schema = design_schema(random.sample(texts, n))
            labs = [max((s := scores(schema["field"], schema["choices"], x)), key=s.get) for x in texts]
            low = sum(s[l] < 0.7 for s, l in zip([scores(schema["field"], schema["choices"], x) for x in texts], labs))
            print(f"6 design from {n} samples, seed {seed}: {purity(labs):2}/{len(ROWS)}  "
                  f"{len(schema['choices'])} choices, {low} low-conf  {time.time() - t:5.1f}s  "
                  f"{[c['label'] for c in schema['choices']]}")


if __name__ == "__main__":
    main()
