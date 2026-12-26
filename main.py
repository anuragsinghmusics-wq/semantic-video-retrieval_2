"""Frame retrieval with a reusable CLIP index."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import re
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

import regions
import av
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
from tokenizers import Tokenizer

REV = "6b7c523703ae26e39be4b03774966f8571c7f523"
ROOT = Path(os.getenv("CLIP_CACHE", Path.home() / ".cache" / "frame-search" / REV))
CLOCK = time.perf_counter


def asset(name):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / name
    checks = dict(line.split()[::-1] for line in Path("weights.sha256").read_text().splitlines())
    if not path.exists():
        remote = ("onnx/" if name.endswith(".onnx") else "") + name
        url = f"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{REV}/{remote}"
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != checks[name]:
            raise ValueError(f"Unexpected download for {name}")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checks[name]:
        raise ValueError(f"Remove corrupted file {path}")
    return str(path)


def encoder(kind):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(asset(kind + "_model_quantized.onnx"), opts,
                                providers=["CPUExecutionProvider"])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def samples(path, stats):
    with av.open(str(path)) as video:
        video.streams.video[0].cctx.thread_type = "AUTO"
        start = None
        target = 0
        for frame in video.decode(video=0):
            stats["decoded"] += 1
            if start is None:
                start = frame.time
            seconds = frame.time - start
            if seconds + 1e-7 >= target:
                stats["max_grid_error_s"] = max(stats["max_grid_error_s"], abs(seconds-target))
                yield seconds, stats["decoded"]-1, frame.to_image()
                target = (int((seconds + 1e-7) * 2) + 1) / 2


def pixels(image):
    # Preserve objects near the edges of widescreen footage.
    x = np.asarray(image.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32)
    x = (x / 255 - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
    return x.transpose(2, 0, 1).astype(np.float32)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf8")


def index(videos, out):
    begin = CLOCK()
    model = encoder("vision")
    start = CLOCK()
    out.mkdir(parents=True, exist_ok=True)
    rows, vectors, batch = [], [], []
    stats = dict(load_s=start-begin, decode_rgb_s=0., encode_s=0., clips={})

    def flush():
        tick = CLOCK()
        vectors.append(model.run(["image_embeds"], {"pixel_values": np.stack(batch)})[0])
        stats["encode_s"] += CLOCK()-tick
        batch.clear()

    def preview(image, number):
        image.thumbnail((640, 360))
        image.save(out / f"{number}.jpg", quality=90)

    pending = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for path in sorted(videos.iterdir()):
            if path.suffix.lower() != ".mp4":
                continue
            clip = dict(decoded=0, sampled=0, max_grid_error_s=0.)
            stats["clips"][path.stem] = clip
            tick = CLOCK()
            for seconds, number, image in samples(path, clip):
                stats["decode_rgb_s"] += CLOCK()-tick
                clip["sampled"] += 1
                rows.append((path.stem, seconds, number))
                batch.append(pixels(image))
                pending.append(pool.submit(preview, image, len(rows)-1))
                if len(pending) >= 6:
                    pending.pop(0).result()
                if len(batch) == 8:
                    flush()
                tick = CLOCK()
            stats["decode_rgb_s"] += CLOCK()-tick
    for job in pending:
        job.result()
    if not rows:
        raise ValueError("No MP4 frames decoded")
    if batch:
        flush()
    ids, times, numbers = zip(*rows)
    features = unit(np.vstack(vectors))
    np.savez(out / "frames.npz", ids=ids, times=times, numbers=numbers,
             features=features.astype(np.float16))
    stats.update(total_s=CLOCK()-begin, frames=len(rows), index_bytes=(out/"frames.npz").stat().st_size,
                 preview_bytes=sum((out/f"{i}.jpg").stat().st_size for i in range(len(rows))),
                 max_storage_error=float(abs(features-features.astype(np.float16)).max()))
    tick = CLOCK()
    regions.build(out, ids, model, pixels, unit)
    stats.update(global_s=stats["total_s"], regions_s=CLOCK()-tick,
                 total_s=CLOCK()-begin, region_bytes=(out/"regions.npz").stat().st_size)
    save(out/"index_metrics.json", stats)
    print(stats)


def target_only(text):
    target = re.sub(r"^(find|show)\s+", "", text.strip(), flags=re.I)
    target = re.split(r"\s+(?:after|before)\s+", target, maxsplit=1, flags=re.I)[0]
    return "a surveillance image of " + target


def prompt(text):
    return "a surveillance image of " + text.strip()


class Search:
    def __init__(self, folder):
        start = CLOCK()
        with np.load(folder / "frames.npz") as db:
            self.x = unit(db["features"].astype(np.float32))
            self.ids, self.times, self.numbers = db["ids"], db["times"], db["numbers"]
        with np.load(folder / "regions.npz") as db:
            self.local = unit(db["features"].astype(np.float32))
            self.owners = db["owners"]
        loaded = CLOCK()
        self.model = encoder("text")
        self.tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=77)
        self.timing = dict(index_load_s=loaded-start, model_load_s=CLOCK()-loaded)

    def embed(self, texts):
        ids = [self.tokenizer.encode(t).ids for t in texts]
        width = max(map(len, ids))
        # Right padding follows EOS, so causal attention cannot see it at EOS.
        tokens = np.array([row+[0]*(width-len(row)) for row in ids], dtype=np.int64)
        return unit(self.model.run(["text_embeds"], {"input_ids": tokens})[0])

    def scores(self, texts):
        vectors = self.embed([prompt(t) for t in texts])
        temporal = [bool(re.search(r"\b(before|after)\b", t, re.I)) for t in texts]
        return regions.fuse(vectors @ self.x.T, vectors @ self.local.T,
                            self.owners, temporal)

    def hit(self, scores, i):
        return dict(video_id=str(self.ids[i]), time_s=float(self.times[i]),
                    score=float(scores[i]), frame=int(self.numbers[i]))


def search(index, queries, out):
    engine = Search(index)
    items = json.loads(queries.read_text(encoding="utf-8-sig"))
    answers = []
    sheet = Image.new("RGB", (640, 392 * max(1, len(items))), "#152135")
    draw = ImageDraw.Draw(sheet)
    for n, item in enumerate(items):
        scores = engine.scores([item["text"]])[0]
        i = int(np.argmax(scores))
        hit = engine.hit(scores, i)
        del hit["frame"]
        answers.append(dict(id=item["id"], status="FOUND", **hit))
        y = n * 392
        draw.text((10, y+4), f"{item['id']}    {hit['video_id']}    {hit['time_s']:.3f} s", font_size=19)
        with Image.open(index / f"{i}.jpg") as preview:
            sheet.paste(preview, (0, y+32))
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, answers)
    sheet.save(out.with_name("contact.jpg"), quality=92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name, flags in [("index", ["videos", "out"]), ("search", ["index", "queries", "out"])]:
        sub = commands.add_parser(name)
        for flag in flags:
            sub.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "index":
        index(args.videos, args.out)
    else:
        search(args.index, args.queries, args.out)
