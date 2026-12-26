"""Sample local views on saved previews without decoding the MP4s again."""
import numpy as np
from PIL import Image


def square(image, cx, cy, fraction):
    w, h = image.size
    size = max(1, round(min(w, h)*fraction))
    x = max(0, min(w-size, round(cx*w-size/2)))
    y = max(0, min(h-size, round(cy*h-size/2)))
    return image.crop((x, y, x+size, y+size))


def regions(folder, ids):
    previous = None
    for i, clip in enumerate(ids):
        if i == 0 or ids[i-1] != clip:
            start = i
            previous = None
        with Image.open(folder/f"{i}.jpg") as im:
            grey = np.asarray(im.convert("L").resize((80, 45)), dtype=float)
            if (i-start) % 10 == 0:
                for x in (.15, .38, .62, .85):
                    yield i, "grid", square(im, x, .48, .54)
            if previous is not None:
                delta = np.abs(grey-previous)
                heat = delta.reshape(9,5,16,5).mean(axis=(1,3))
                y, x = np.unravel_index(heat.argmax(), heat.shape)
                yield i, "change", square(im, (x+.5)/16, (y+.5)/9, .52)
            previous = grey


def build(folder, ids, model, pixels, unit):
    batch, owners, kinds, vectors = [], [], [], []

    def flush():
        vectors.append(model.run(["image_embeds"], {"pixel_values": np.stack(batch)})[0])
        batch.clear()

    for i, kind, crop in regions(folder, ids):
        owners.append(i)
        kinds.append(kind)
        batch.append(pixels(crop))
        if len(batch) == 8:
            flush()
    if batch:
        flush()
    np.savez(folder/"regions.npz", owners=owners, kinds=kinds,
             features=unit(np.vstack(vectors)).astype(np.float16))


def fuse(global_scores, local_scores, owners, temporal):
    """Aggregate crops only into their exact source frames."""
    best = np.full_like(global_scores, -np.inf)
    np.maximum.at(best.T, owners, local_scores.T)
    local = np.where(np.isfinite(best), best, global_scores)
    return np.where(np.asarray(temporal)[:, None], global_scores,
                    global_scores + 0.6 * np.maximum(local - global_scores, 0))
