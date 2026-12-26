# Search a video archive with CLIP

Run from the repository root with Python 3.12 in a virtual environment. Place the supplied MP4s in videos/ and the packet's queries.json at the root. Keep both local.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

The first use downloads checksummed weights from [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523). Set CLIP_CACHE to a directory containing tokenizer.json, vision_model_quantized.onnx and text_model_quantized.onnx for offline use. Use a fresh index directory for each collection. Search reads only the saved index and text model. It writes contact.jpg beside the answer JSON.

## Stage 2 | Search for details

Place all four MP4s in videos/ and combine both local query arrays **before** running the commands above. The helper writes queries.json. Use separate input paths.

```sh
python merge_queries.py stage1/queries.json stage2_packet/queries.json
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python evaluate.py --index index --queries queries.json
python verify.py index queries.json
python -m unittest -v
python compare.py --index index --queries queries.json
```

The last command is a reproduction check for the supplied four clips and 13 queries. It compares the new global scores with the frozen answers before generating [paired evidence](stage2/comparison.jpg) and [cross-ranks](stage2/ranks.json). Each side shows the highest-ranked frame. The JSON tracks the union of the top three frames from all three methods, with a score and rank under each. The right column is the new contact sheet. Search also generates a standalone contact.jpg locally.

### Experiment and agent log

Instruction to Codex: run [the frozen checkpoint](https://github.com/anuragsinghmusics-wq/semantic-video-retrieval_2/tree/43765b049e5379d6e865ad805d7a698a93ae51ef) before editing, inspect a miss, and test local evidence. The unchanged CLI searched all four clips before code changes. [Baseline answers](stage2/before/answers.json) and [new answers](answers.json) use the same 480 timestamps. Use the old commit's index and search commands on the same inputs to reproduce the baseline.

Q06 returned a pedestrian in V2. At original resolution in V1 a patterned backpack sits on the right black bench. At full-frame 224 square resolution the pattern spans few pixels. I predicted a tighter view would promote a visible backpack over the parking lot. The V1 frame at 28 s moved from rank 78 to 1, confirmed against the source. This does not establish that the pattern alone caused the improvement.

### Method

PyAV uses presentation times from the first displayed frame, taking the first frame at or after each half-second boundary. Two samples per second limit cost but can miss brief actions. The frozen full-frame encoder resizes to 224 square, which preserves edges but distorts aspect ratio. Model: quantized Xenova CLIP ViT-B/32 ONNX, CPU, four intra-op threads, eight images per batch. Float16 storage, float32 unit normalization for search. Keep the full query with a surveillance-image prefix.

From local previews, index four overlapping central-band squares every ten samples and one square around the strongest grayscale change since the previous sample within each clip. These 668 extra crops share the text and vision encoders with the baseline. A change can also be a shadow or camera motion. Sparse sampling leaves static blind spots.

Let G be global cosine similarity and L the maximum crop similarity for the same frame. Score = G + 0.6 max(0, L − G). Missing crops leave G unchanged. The score is a ranking signal, not a probability. We tried multiple weights on these examples and retained 0.6 for clearer cyclist placement. Unrestricted fusion put a cyclist at 31 s first for Q05 and demoted the pedestrian to rank 5. Queries containing before or after therefore retain G for scene context. This guard does not verify event order. The automated test checks crop ownership, a distractor, multiple crops, a missing crop and this fallback.

### Visual review of top hits (seconds)

| ID | Frozen | Revised | Observation |
|---|---|---|---|
| Q01 | V3 55 | V1 28 | Waiting area recovered from gym distractor |
| Q02 | V2 18.5 | V2 18.5 | Bus retained |
| Q03 | V2 35 | V2 34 | Cyclist visible between cars |
| Q04 | V1 32.5 | V1 50 | Person seated on pink bench |
| Q05 | V2 50.5 | V2 50.5 | Earlier pedestrian preserved |
| Q06 | V2 50.5 | V1 28 | Backpack recovered |
| Q07 | V2 12 | V2 12 | Hydrant visible above car, base partly hidden |
| Q08 | V3 55 | V3 50 | Silver dispensers visible |
| Q09 | V4 5 | V4 1 | Orange packets visible |
| Q10 | V3 55 | V3 12 | Red top left of chairs, possibly mid-stride. Uncertain |
| Q11 | V1 32.5 | V1 11.5 | Missed bend over bag in hallway |
| Q12 | V3 55 | V3 55 | Near drinks, no clear reach |
| Q13 | V4 0 | V4 7 | Still seated, rise occurs later |

Conservative review counts 7 to 9 clear matches out of 13, excluding Q10. Q01 regressed when adding distractors and recovered with crops. No clear earlier wins lost. These are development judgments. A future test should compare successive poses around candidates for actions.

### Cost and verification

[Before](stage2/before/metrics.json) and [after](outputs/metrics.json). Both decoded 7,200 frames with zero observed grid error. The vector files grew from 504,036 to 1,210,200 bytes, plus 32,665,285 bytes of local previews in either case. The revised run spent 49.65 s on global indexing and 23.50 s on regions. The standalone baseline took 85.57 s under different load. Do not infer a speedup from these runs. Warm median single-query latency was 13.72 vs 11.09 ms across 130 calls in each run. Extra crop work is real even when machine load masks it. The experimental padded batch changed Q08, so final search uses one text at a time.

The verification script checks output consistency, not semantic correctness. In outputs/diagnostics.json deployed includes fusion. Raw and target-only are global prompt controls. The legacy Q05 study uses global scores only. No evaluation intervals or answers enter retrieval.

[CLIP paper](https://proceedings.mlr.press/v139/radford21a.html). MEVA by Kitware and IARPA, CC BY 4.0. See CREDIT.txt for source attribution. Evidence frames resized, paired and labeled.
