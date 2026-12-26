# Search a video archive with CLIP

Run from the repository root with Python 3.12 in a virtual environment. Place the supplied MP4s in videos/ and the packet's queries.json at the root. Keep both local.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

The first use downloads checksummed weights from [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523). Set CLIP_CACHE to a directory containing tokenizer.json, vision_model_quantized.onnx and text_model_quantized.onnx for offline use. Use a fresh index directory for each collection. Search reads only the saved index and text model. It writes contact.jpg beside the answer JSON.

## Reproduce the diagnostics

Run these after the two commands above using the Stage 1 packet. Use the pinned environment for exact numerical checks.

```sh
python evaluate.py --index index --queries queries.json
python verify.py index queries.json
```

Evaluation is offline. It writes a separate answer copy, top five hits, best hit per clip, margins, score statistics, profiling and a six-prompt Q05 study in outputs/. Only the study uses the example ID and manually reviewed V2 intervals. Neither the labels nor intervals enter search. Frame numbers are zero-based decoded positions. The search CLI works with arbitrary MP4 stems and query IDs.

## Method

Sample the first displayed frame at or after each half-second grid point using presentation timestamps relative to the first displayed frame. Two samples per second balance coverage against compute but can miss brief events. Resize the entire frame to 224 square to retain edge details at the expense of distortion. Use CLIP ViT-B/32 quantized ONNX image and text weights, CPUExecutionProvider, four intra-op threads and image batches of eight. Two background workers write bounded preview jobs. Store normalized 512-dimensional vectors as float16 and renormalize in float32 on load. Keep the full query with a fixed surveillance-image prefix. Return the maximum cosine similarity over all frames. Scores are not calibrated probabilities. Stage 1 always returns FOUND.

## Results and agent log

I asked Codex to reproduce the failure analysis and reduce storage and latency. I checked the output against raw prompts and the earlier target-only approach using the same index.

| Query | Raw | Full query with prefix | Visual check |
|---|---|---|---|
| Q01 | V1 22 | V1 30.5 | Rows of indoor seats |
| Q02 | V2 19.5 | V2 18.5 | White bus passing |
| Q03 | V2 35.5 | V2 35 | Cyclist between parked cars |
| Q04 | V2 34 | V1 32.5 | Full-resolution crop confirms person seated on pink bench by windows |
| Q05 | V2 18.5 | V2 50.5 | Adjacent frames confirm leftward motion after bus and bicycle |

All five prefixed selections looked relevant on this development set. The previous heuristic selected identical timestamps but discarded temporal clauses. Keeping the full wording avoids that information loss. Frame scoring still cannot establish chronology. Test with reversed event order and repeated crossings on new clips before claiming temporal competence.

In V2 the raw Q05 scores correlate with the bus-only scores (Pearson +0.538). Removing the trailing clause shifts the winner to 50.5 s and correlation to -0.468. Adding only the prefix to the original gives the same pedestrian and correlation +0.291. This supports sensitivity to wording. The effect may differ on unseen footage.

The experimental padded batch changed Q04 to V2 50.5 s. Padding and dynamic quantization are possible explanations. Compare padded singletons and full-precision inference to isolate them. Production search encodes each query separately so unrelated queries cannot affect the answer.

## Performance

Python 3.12, CPU, cached weights. Both 60 s clips decoded 1,800 frames each with 120 samples each and zero measured grid error. Indexing took 21.96 s including 1.05 s initialization, 8.98 s decoding/RGB conversion and 7.37 s vision inference including stacking. Preview work overlaps. The prior synchronous float16 trial took 30.11 s, a single-run comparison subject to CPU load. The vector index shrank from 496,110 to 252,516 bytes with frame numbers added. Preview JPEGs take 17,525,783 additional bytes. The contact sheet matched the previous JPEG byte for byte.

Cold retrieval in a new process took 0.758 s from index initialization through the first experimental batch, excluding Python imports and file rendering. Warm single median 5.38 ms, p95 7.87 ms over 50 calls. Experimental batch of five median 20.13 ms over 30 calls. Matrix product only median 0.0109 ms over 100 calls. See outputs/metrics.json for means and component timings. Warm measurements include tokenization and argmax except for the matrix-only test.

[CLIP paper](https://proceedings.mlr.press/v139/radford21a.html). MEVA footage by Kitware and IARPA, CC BY 4.0. See CREDIT.txt for original links and excerpt attribution. Result frames are resized and labeled.
