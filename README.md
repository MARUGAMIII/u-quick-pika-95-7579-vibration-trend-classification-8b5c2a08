# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/MARUGAMIII/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/MARUGAMIII/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Deterministic classifier for the [Vibration Trend Classification and Onset
Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
bounty on make.fun. Given a vibration-amplitude series (timestamps in elapsed
days, positive values), it labels the trend — `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change`, or `insufficient_data` — and
estimates the onset time of the change.

## How it works

All analysis is in log10 space, where level changes are multiplicative.
Pure Python 3.13 standard library, deterministic: no randomness, no clock,
no network.

1. **Floor split.** Low readings logged while the machine is inactive are
   separated from active readings. Candidate splits are the large
   multiplicative gaps in the sorted values, tried largest first; a split
   is accepted as floor only when the upper level is far above the lower
   one, or the lower readings are interleaved in time with the upper ones
   (measured in the middle of the lower group's time range), or the lower
   readings come later (a downward move is never one of the brief's upward
   changes) — and only when the lower group is a single cluster. A big
   upward step is therefore never mistaken for floor.
2. **Rules A/B.** Fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`.
3. **Glitch removal.** Isolated readings far from both agreeing neighbours
   are dropped for the analysis (kept for the rule A/B counts).
4. **Departure scan.** The first sustained departure from two trailing
   baselines (a 12-reading median and a 21-day median, so daily/weekly
   cycles and recurring operating levels do not look like a change), with
   persistence over the next readings. Small bumps that return to baseline
   and restart transients that decay back are rejected.
5. **Confirmation / rule C.** A departure needs at least 7 readings
   at/after onset spanning at least 14 days; a 2–5 reading elevated tail
   inside 7 days is rule C (`insufficient_data`); the ambiguous zone
   between them is also `insufficient_data`. A later abrupt second jump
   (or a jump across a gap) after a flat stretch redates the departure:
   an early cycle peak is not the change.
6. **Shape.** From the post-onset quartiles: recovery toward baseline is
   `spike_recovery`, a late level clearly above the mid level is
   `sustained_rise`, otherwise `step_stable`. Rise onsets are refined by
   walking back from the strong climb to the plateau level (when the
   departure is a marginal cycle peak) or to the first sustained crossing
   of the baseline level.
7. **Slow-rise backstop.** If no departure is found, a global quartile
   check catches a slow monotone rise the local scan missed.
8. **Onset.** The midpoint between the first elevated reading and the last
   input reading before it, counting floor readings too.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads every `.in` file (one JSON line `{"timestamps": [...], "values":
[...]}`) from the input directory and writes the matching `.out` file (one
JSON line `{"label": ..., "onset_time": ...}`) to the output directory.

## Results

Practice score on the kit's 8 public dev examples: **8/8** (dev-1
`sustained_rise` 41.2722 vs true 42.0869; dev-4 `step_stable` 73.9627 vs
74.088; dev-6 `step_stable` 51.1025 vs 50.9925; dev-7 `spike_recovery`
38.7081 vs 38.9931; dev-2/5/8 `no_change`; dev-3 `insufficient_data`).
Runtime ~45–65 ms per case. On a 28-case synthetic stress suite built to
mimic the brief's generator (rises, steps, spikes, no-change, insufficient):
19/28, with the remaining misses on genuinely ambiguous draws (1.25× steps
under a max-amplitude cycle, cycle peaks merging with a rise's start, a
50%-floor step whose floor level scales with the step).

Revision (29 Nov): fixed quadratic-time hot spots that timed out the 1.2 s
cap on long series — the Otsu fallback in the floor split, the
second-jump redate scan, and the candidate-split medians are now linear
via prefix sums / index lookups on the sorted values (the between-level
check in the redate uses a prefix-sum mean on the already-smoothed
series). Dev score unchanged at 8/8 with byte-identical outputs, and a
30,000-reading series now runs in ~0.2–0.3 s per case, inside the cap.

## License

MIT — see [LICENSE](LICENSE).
