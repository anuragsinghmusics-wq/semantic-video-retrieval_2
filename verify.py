"""Validate stored results against an independent search. Run after evaluate.py."""
import json
import sys
from pathlib import Path
import numpy as np
from main import Search, prompt

folder, queries = map(Path, sys.argv[1:])
items = json.loads(queries.read_text(encoding="utf-8-sig"))
answers = json.loads(Path("answers.json").read_text())
assert answers == json.loads(Path("outputs/answers.json").read_text())
diag = json.loads(Path("outputs/diagnostics.json").read_text())
db = Search(folder)
assert len(items) == len(answers) == len(diag)
assert np.allclose(np.linalg.norm(db.x, axis=1), 1)
for clip in np.unique(db.ids):
    times = db.times[db.ids == clip]
    assert times[0] == 0 and (np.diff(times)>0).all()
batch = db.scores([q["text"] for q in items])
for q, answer, row, scores in zip(items, answers, diag, batch):
    assert q["id"] == answer["id"] == row["id"]
    assert q["text"].strip() in prompt(q["text"])
    single = db.scores([q["text"]])[0]
    i = single.argmax()
    hit = db.hit(single,i)
    assert hit == row["deployed"]["top5"][0]
    assert answer["status"] == "FOUND"
    assert all(hit[k] == answer[k] for k in ("video_id","time_s","score"))
    assert (folder/f"{i}.jpg").exists()
    if scores.argmax() != i:
        print("Batch disagreement", q["id"], db.hit(scores,scores.argmax()))
print("Verified", len(items), "answers")
