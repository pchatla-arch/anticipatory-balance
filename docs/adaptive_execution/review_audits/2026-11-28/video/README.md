# Actual G3 simulation comparison

`g3_development_comparison.mp4` places the original correction-off and frozen-heuristic G3 simulator recordings side by side. This is **one development seed, two arms**, from the same archived source revision. It is not new simulation or evidence of general reliability.

- Source revision: `7ea45d1522e3d70ee950b98eb4aee1fe35013fd5`.
- [Original result revision and files](https://github.com/pchatla-arch/anticipatory-balance/tree/55dfa2d2a15790f1caa13b9460faf268081225ab/results/g3_paired_fault_20261127_seed1_7ea45d1).
- Source clips: 320 × 240 pixels, 10 frames/s; correction off has 232 frames and heuristic has 223.
- Composite: 1280 × 720 pixels, 10 frames/s, 232 frames, 23.2 seconds, silent H.264 MP4.
- Original frames remain in order at their recorded cadence. Video panels are scaled for legibility. No temporal interpolation or generated robot/scene frames are used.
- The heuristic's final original frame is sampled at control tick 1110 / 22.2 seconds. Its last frame is explicitly held for nine additional presentation frames, indices 223–231, covering 22.3–23.2 seconds. The yellow label **“Goal reached; final frame held”** is visible throughout that interval.
- The fault window labels, gain 0.70 from 4 to 18 seconds, come from evaluator metadata. They do not claim that the practical controller observed the true gain.
- Both runs reached the goal according to their saved status. The correction-off video ends at sampled tick 1155, preceding its final logged tick 1158. The montage does not fabricate the missing terminal sample.
- Same seed is approximate pairing. Pre-fault trajectory drift and the one-pair sample limit conclusions; these videos do not establish comparative reliability or full-body collision safety.

## Reproduce and audit

With Python, FFmpeg, FFprobe, and DejaVu Sans installed:

```bash
python make_g3_comparison.py \
  --results-root /path/to/results/g3_paired_fault_20261127_seed1_7ea45d1 \
  --out /path/to/comparison-output
```

The script pins both original media Git blobs, verifies 10 Hz frame cadence against `frames.jsonl`, checks statuses/source revision, decodes all source/output video, and verifies the decoded source frame sequences remain identical before scaling/encoding. Only the final heuristic frame is repeated. The generated JSON records source/output hashes, FFprobe metadata, frame-sequence checks, commands, and preview hashes.

Preview images at frames 0, 100, 180, 222, 223, and 231 cover initial operation, the hidden-gain interval, restoration, the last original heuristic frame, and the explicitly labelled held interval. No source MP4 is modified.
