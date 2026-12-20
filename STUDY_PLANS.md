# Study Plans

**Daily habits for every track:**
- **Start (30 min):** rewrite yesterday's core function from a blank cell, with a timer and no notes.
- **End (20 min):** explain one problem out loud (shapes → plan → code → tests), using the 🗣️ blocks.

A chapter counts as done when you can write its core exercises from scratch and test them within the time limit, not when you've read it.

## 3-day crunch (core only)

| Day | Chapters | Be able to do from a blank cell |
|---|---|---|
| 1 | 07 (all, especially the forward + backward-by-hand section) → 03 (stable softmax, logsumexp, variance) | BatchNorm forward + backward + your own finite-difference check in 35 min |
| 2 | 08 (LayerNorm/GroupNorm/RMSNorm + LayerNorm backward) → 10 (masks, multi-head attention, KV cache) → 29 Mocks 1–2 | BatchNorm module with running stats in 25 min; causal multi-head attention with a KV cache |
| 3 | 17 stages 1–3 → 19 levels 0–3 → 28 drills 1–7 → redo 07 from a blank cell → CHEATSHEET | everything above, out loud |

## 1 week (≈6–8 h/day)

| Day | Chapters | Timed check |
|---|---|---|
| 1 | 01 → 02 → 03 | stable softmax + cross-entropy with gradient, 15 min |
| 2 | 07 → 08 | BatchNorm forward + backward from blank, 35 min |
| 3 | 04 → 17 → 19 | rotation (nearest → bilinear → expanded canvas), 30 min |
| 4 | 10 → 13 | Mocks 2 and 6 (Chapter 29), 50 min each |
| 5 | 09 → 16 → 11 (DiT, space-time attention) | Mocks 3 and 7 |
| 6 | 20 → 22 (Parts 2–3) → 28 | Mock 4 |
| 7 | 25 (Levels 1–3) → 29 Mocks 1 and 5 → redo your weakest chapter | rubric score ≥ 22/28 |

## 3 weeks (complete)

| Week | Chapters |
|---|---|
| 1 | 00–09 (foundations, learning machinery, core layers) |
| 2 | 10–19 (attention, language models, serving, vision, geometry, distribution losses) |
| 3 | 20–29 (generative models, training at scale, evaluation, practical engineering, debugging, mocks) |

**If you fall behind, cut in this order:** 18 → 21 → 12 → 15 → 05 → 06. Keep 03, 07, 08, 10, 13 and the mocks.
