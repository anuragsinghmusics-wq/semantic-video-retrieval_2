"""Frame retrieval with a reusable CLIP index."""
import argparse
import re
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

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


def samples(path):
    with av.open(str(path)) as video:
        video.streams.video[0].cctx.thread_type = "AUTO"
        start = None
        target = 0
        for frame in video.decode(video=0):
            if start is None:
                start = frame.time
            seconds = frame.time - start
            if seconds + 1e-7 >= target:
                yield seconds, frame.to_image()
                target = (int((seconds + 1e-7) * 2) + 1) / 2


def pixels(image):
    # Preserve objects near the edges of widescreen footage.
    x = np.asarray(image.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32)
    x = (x / 255 - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
    return x.transpose(2, 0, 1).astype(np.float32)


def index(videos, out):
    model = encoder("vision")
    start = CLOCK()
    out.mkdir(parents=True, exist_ok=True)
    rows, vectors, batch = [], [], []

    def flush():
        data = np.stack(batch)
        vectors.append(model.run(["image_embeds"], {"pixel_values": data})[0])
        batch.clear()

    for path in sorted(videos.iterdir()):
        if path.suffix.lower() != ".mp4":
            continue
        for seconds, image in samples(path):
            rows.append((path.stem, seconds))
            batch.append(pixels(image))
            image.thumbnail((640, 360))
            image.save(out / f"{len(rows)-1}.jpg", quality=90)
            if len(batch) == 8:
                flush()
    if not rows:
        raise ValueError("No MP4 frames decoded")
    if batch:
        flush()
    ids, times = zip(*rows)
    np.savez(out / "frames.npz", ids=ids, times=times, features=unit(np.vstack(vectors)))
    print("frames", len(rows), "index_seconds", CLOCK()-start,
          "bytes_including_previews", sum(p.stat().st_size for p in out.iterdir()))


def search(index, queries, out):
    model = encoder("text")
    tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
    tokenizer.enable_truncation(max_length=77)
    with np.load(index / "frames.npz") as db:
        features, ids, times = db["features"], db["ids"], db["times"]

    def rank(text):
        text = re.sub(r"^(find|show)\s+", "", text.strip(), flags=re.I)
        text = re.split(r"\s+(?:after|before)\s+", text, maxsplit=1, flags=re.I)[0]
        text = "a surveillance image of " + text
        tokens = np.array([tokenizer.encode(text).ids], dtype=np.int64)
        vec = model.run(["text_embeds"], {"input_ids": tokens})[0]
        return features @ unit(vec)[0]

    rank("warmup")
    items = json.loads(queries.read_text(encoding="utf-8-sig"))
    answers, latency = [], []
    sheet = Image.new("RGB", (640, 392 * max(1, len(items))), "#152135")
    draw = ImageDraw.Draw(sheet)
    for n, item in enumerate(items):
        start = CLOCK()
        scores = rank(item["text"])
        i = int(np.argmax(scores))
        latency.append(1000 * (CLOCK() - start))
        answers.append(dict(id=item["id"], status="FOUND", video_id=str(ids[i]),
                            time_s=float(times[i]), score=float(scores[i])))
        y = n * 392
        draw.text((10, y+4), f"{item['id']}    {ids[i]}    {times[i]:.3f} s", font_size=19)
        with Image.open(index / f"{i}.jpg") as preview:
            sheet.paste(preview, (0, y+32))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    sheet.save(out.with_name("contact.jpg"), quality=92)
    if latency:
        print("warm_ms", latency, "median", np.median(latency))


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
