"""Run on one note:  python -m note_agent "quick call w/ Anna from Kessler GmbH, wants offer for 8k"."""
import json
import sys
from datetime import date

from . import get_model, process

note = " ".join(sys.argv[1:]) or sys.stdin.read()
out = process(note, get_model(), today=date.today().isoformat())
print(json.dumps({"record": out["record"].model_dump(exclude_none=True), "missing": out["missing"],
                  "flags": out["flags"], "needs_review": out["needs_review"], "tries": out["tries"]}, indent=2))
