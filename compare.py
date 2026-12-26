"""Render both methods on the same index rows and retain both ranks per frame."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from main import Search, prompt, save


def compare(folder, queries):
    db = Search(folder)
    items = json.loads(queries.read_text(encoding="utf-8-sig"))
    before = json.loads(Path("stage2/before/answers.json").read_text())
    after = json.loads(Path("answers.json").read_text())
    assert len(items) == len(before) == len(after)
    sheet = Image.new("RGB", (800, 254*len(items)), "#172335")
    pen = ImageDraw.Draw(sheet)
    rows = []
    for row, (q, old, new) in enumerate(zip(items, before, after)):
        assert old["id"] == new["id"] == q["id"]
        v = db.embed([prompt(q["text"])])[0]
        global_scores = db.x @ v
        fused = db.scores([q["text"]])[0]
        local = np.full_like(global_scores, -np.inf)
        np.maximum.at(local, db.owners, db.local @ v)
        direct = global_scores + .6 * np.maximum(local - global_scores, 0)
        methods = {"before": global_scores, "ungated": direct, "after": fused}
        ranks = {k: np.argsort(np.argsort(-s, kind="stable"))+1 for k,s in methods.items()}
        selected = sorted(set(int(i) for s in methods.values() for i in np.argsort(-s, kind="stable")[:3]))
        rows.append(dict(id=q["id"], evidence=[
            dict(video_id=str(db.ids[i]), time_s=float(db.times[i]),
                 **{k:dict(rank=int(ranks[k][i]), score=float(s[i])) for k,s in methods.items()})
            for i in selected]))
        for col, (label, result) in enumerate([("before",old),("after",new)]):
            scores = methods[label]
            i = scores.argmax()
            assert db.ids[i] == result["video_id"] and db.times[i] == result["time_s"]
            assert abs(scores[i]-result["score"]) < 1e-5
            x, y = 400*col, 254*row
            text = f"{q['id']}   {label.upper()}   {db.ids[i]}   {db.times[i]:.1f}s   {scores[i]:.4f}"
            pen.text((x+8,y+4), text, font_size=16)
            with Image.open(folder/f"{i}.jpg") as image:
                sheet.paste(image.resize((400,225)),(x,y+29))
    sheet.save("stage2/comparison.jpg", quality=80)
    save(Path("stage2/ranks.json"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    args = p.parse_args()
    compare(args.index, args.queries)
