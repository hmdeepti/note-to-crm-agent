"""Compare models on the sample notes.

    python eval/run_eval.py --model google_genai:gemini-2.5-flash --model ollama:llama3.1

Per model it reports:
  field accuracy  share of fields that match the expected answer (empty must stay empty)
  invented        fields filled although the note does not say them (should be 0)
  dropped by guard  values the evidence check removed before they reached the CRM
  avg seconds     time per note
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from note_agent import get_model, process  # noqa: E402
from note_agent.schema import FIELDS  # noqa: E402

TODAY = "2026-12-17"


def same(got, want) -> bool:
    if want is None:
        return got is None
    if got is None:
        return False
    if isinstance(want, (int, float)):
        return abs(float(got) - want) < 0.01
    g, w = str(got).lower(), str(want).lower()
    return w in g or g in w


def score(model_spec: str, notes: list[dict]) -> dict:
    model = get_model(model_spec)
    right = total = invented = dropped = 0
    secs = []
    rows = []
    for item in notes:
        t = time.perf_counter()
        out = process(item["note"], model, today=TODAY)
        secs.append(time.perf_counter() - t)
        rec = out["record"].model_dump()
        dropped += sum("evidence not found" in f for f in out["flags"])
        for f in FIELDS:
            want, got = item["expected"].get(f), rec.get(f)
            total += 1
            ok = same(got, want)
            right += ok
            if want is None and got is not None:
                invented += 1
            if not ok:
                rows.append(f"  note {item['id']} {f}: expected {want!r}, got {got!r}")
    return {"model": model_spec, "accuracy": right / total, "invented": invented, "dropped": dropped,
            "avg_s": sum(secs) / len(secs), "misses": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    args = ap.parse_args()
    notes = [json.loads(l) for l in (ROOT / "data" / "notes.jsonl").read_text(encoding="utf-8").splitlines() if l]
    results = [score(m, notes) for m in args.model]
    print("| Model | Field accuracy | Invented | Dropped by guard | Avg s/note |")
    print("|---|---|---|---|---|")
    for r in results:
        print(f"| {r['model']} | {r['accuracy']:.0%} | {r['invented']} | {r['dropped']} | {r['avg_s']:.1f} |")
    for r in results:
        if r["misses"]:
            print(f"\nMisses for {r['model']}:")
            print("\n".join(r["misses"]))


if __name__ == "__main__":
    main()
