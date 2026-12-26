"""Offline experiment on the supplied examples. Never imported by retrieval."""
import argparse
import json
from pathlib import Path

import numpy as np

from main import CLOCK, Search, prompt, save, target_only


def measure(fn, count):
    values = []
    for _ in range(count):
        t = CLOCK()
        fn()
        values.append((CLOCK()-t)*1000)
    return dict(n=count, median_ms=float(np.median(values)), mean_ms=float(np.mean(values)),
                p95_ms=float(np.percentile(values, 95)))


def describe(db, scores):
    order = np.argsort(-scores, kind="stable")
    clips = {}
    for i in order:
        clips.setdefault(str(db.ids[i]), db.hit(scores, i))
    return dict(top5=[db.hit(scores, i) for i in order[:5]], clip_best=clips,
                margin=float(scores[order[0]]-scores[order[1]]) if len(order)>1 else None,
                distribution={key: float(getattr(scores, key)()) for key in ("min","max","mean","std")})


def ablation(db, original, clip):
    prompts = dict(orig_q05=original, no_neg_clause=original.split(" after ")[0].rstrip(".")+".",
                   ped_simple="A person walking in a parking lot.",
                   bus_only="A large white bus in a parking lot.",
                   bike_only="Someone riding a bicycle in a parking lot.",
                   deployed=prompt(original))
    windows = dict(quiet=[0,12], bus=[14,22], bike=[29,37], ped=[48,58])
    idx = np.flatnonzero(db.ids == clip)
    times = db.times[idx]
    traces = {k: db.x[idx] @ db.embed([v])[0] for k,v in prompts.items()}
    report = {}
    for key, scores in traces.items():
        best = np.argmax(scores)
        report[key] = dict(time_s=float(times[best]), score=float(scores[best]),
            correlation={k: float(np.corrcoef(scores,traces[k])[0,1])
                         for k in ("bus_only","no_neg_clause")},
            means={k: float(scores[(times>=a)&(times<=b)].mean()) for k,(a,b) in windows.items()})
    return dict(clip=clip, windows_inclusive=windows, results=report)


def evaluate(folder, queries, out):
    out.mkdir(exist_ok=True, parents=True)
    items = json.loads(queries.read_text(encoding="utf-8-sig"))
    texts = [q["text"] for q in items]
    t = CLOCK()
    db = Search(folder)
    start = CLOCK()
    batch = db.scores(texts)
    batch_top = batch.argmax(axis=1)
    end = CLOCK()
    metrics = dict(index=json.loads((folder/"index_metrics.json").read_text()),
                   **db.timing, first_batch_ms=(end-start)*1000, cold_total_s=end-t)
    vectors = db.embed(list(map(prompt,texts)))
    single = lambda s: db.scores([s])[0]
    singles = np.stack([single(s) for s in texts])
    sequence = iter(texts*10)
    metrics.update(single=measure(lambda: single(next(sequence)).argmax(), len(texts)*10),
                   batch=measure(lambda: db.scores(texts).argmax(axis=1), 30),
                   matmul=measure(lambda: vectors @ db.x.T, 100),
                   batch_agreement=int((batch_top==singles.argmax(axis=1)).sum()))
    save(out/"metrics.json", metrics)
    diagnostics = []
    answers = []
    for q, scores in zip(items, singles):
        raw = db.x @ db.embed([q["text"]])[0]
        row = describe(db, scores)
        diagnostics.append(dict(id=q["id"], deployed=row, raw=describe(db,raw),
                                target_only=describe(db,db.x @ db.embed([target_only(q["text"])])[0])))
        hit = row["top5"][0].copy()
        del hit["frame"]
        answers.append(dict(id=q["id"], status="FOUND", **hit))
    save(out/"diagnostics.json", diagnostics)
    save(out/"answers.json", answers)
    for q in items:
        if q["id"] == "Q05" and "V2" in db.ids and max(db.times[db.ids=="V2"]) >= 58:
            save(out/"q05_ablation.json", ablation(db,q["text"],"V2"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs"))
    a = p.parse_args()
    evaluate(a.index, a.queries, a.out)
