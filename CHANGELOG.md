# Changelog

## Stage 1
Added timestamped frame indexing, independent text search and a contact sheet. Replaced raw query prompts after visual inspection.

## Stage 1 revision
Preserve query wording, overlap preview writes, store half-precision vectors, add independent checks, prompt comparisons and profiling. Rebuild the index to include frame numbers. Original checkpoint f119970272b1db695edac609d3e06affe8bdfb31 remains reproducible.

## Stage 2
Archived frozen four-video results before editing. Added sparse grid and change crops, guarded score fusion, visual comparisons and a regression test. Rebuild the index to generate regions.npz. See README for failures and costs.
