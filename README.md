# Search a video archive with CLIP

Run from the repository root with Python 3.12 in a virtual environment. Place the supplied MP4s in videos/ and the packet's queries.json at the root. Keep both local.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

The first use downloads checksummed weights from [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523). Set CLIP_CACHE to a directory containing tokenizer.json, vision_model_quantized.onnx and text_model_quantized.onnx for offline use. Use a fresh index directory for each collection. Search reads only the saved index and text model. It writes contact.jpg beside the answer JSON.

## Baseline

PyAV decodes in presentation order. Sample the first frame at or beyond each half-second boundary relative to the first displayed frame. This gives several chances to catch a crossing while embedding only one in fifteen frames at 30 fps. Shorter actions can be missed. Resize the whole frame to 224 square to retain edges at the cost of aspect distortion. Store unit CLIP vectors, filename stems and actual seconds in frames.npz plus local JPEG previews.

For each query remove an initial Find or Show and use the clause preceding before/after in a surveillance image prompt. Return the global maximum cosine similarity (unit vector dot product, not a probability). Every query gets one FOUND answer. Temporal clauses, negation and absent objects need separate handling. In particular, a leading temporal clause can break this heuristic.

## Run on the supplied clips

CPU, ONNX Runtime with four intra-op threads, batch size 8. Two 60 s clips yielded 240 indexed samples. Indexing took 29.05 s including preview writes, excluding model initialization. Features and metadata took 496,110 bytes, or 18,021,893 bytes including previews. Median warm latency across five queries was 8.41 ms after one warmup, including tokenization, inference and ranking, excluding model load and output rendering. The sample is too small for throughput claims.

## Agent log and error analysis

Instruction to Codex: build a reusable frame index and check the retrieved moments visually. Raw text returned a cyclist for Q04 and the bus at 18.5 s for Q05. The bus and bicycle words may dominate even when the query says they are gone. I changed the prompt for all queries and kept the visual target clause. Q04 moved to the indoor scene at 32.5 s and Q05 to a pedestrian at 50.5 s. This was tuned on the five examples. To isolate the cause, hold the prefix fixed and compare rankings with and without the temporal clause on new clips. Check reversed event order separately. The current score cannot establish chronology.

Verification: a fresh CLI index and independent search reproduced identical answers. Checked 240 normalized 512-dimensional vectors, half-second timestamps and input/output ID order.

[CLIP paper](https://proceedings.mlr.press/v139/radford21a.html). MEVA footage by Kitware and IARPA, CC BY 4.0. See CREDIT.txt for original links and excerpt attribution. Result frames are resized and labeled.
