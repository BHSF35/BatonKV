# Changelog

## 0.2.0rc3

- Added new image turns in `TransformersSession.ask` and `generate`,
  including after a paged prefix handoff. Only new pixels are encoded.
- Preserve earlier KV, account for pending generated tokens and carry
  multimodal positions across image and text turns.
- Added `--next-image` to the chat example and a three-image, five-turn
  checkpoint check against a fresh dense replay.

## 0.2.0rc2

- Adopted the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) for this
  release, using `LicenseRef-MITNC-1.0` in Python package metadata.
- SDK code and frozen head masks are unchanged from 0.2.0rc1.

## 0.2.0rc1

First standalone inference SDK candidate. The earlier research package used
the same Python package name. Install this distribution in a fresh environment
to avoid importing the research scripts.

- Added 13 frozen Qwen3-VL-Instruct masks with validated shapes and fingerprints.
- Added head-grouped PyTorch prefill, chunked visual ingestion, causal text
  updates and physical INT8 storage with FP16 scales.
- Integrated Qwen3-VL generation with temporary text-attention dispatch and
  per-session logical position tracking.
- Added paged prefix import and Qwen3-VL continuation, a numerical check,
  offline calibration helpers and checkpoint validation.

Applications using the research API can replace `engine.start` and
`engine.answer` with `TransformersSession.ask` for the first and later turns.
Benchmark runners, raw research data and private training infrastructure are
outside the scope of this SDK.
