# u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/yugot-coder/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/yugot-coder/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A vibration-trend classifier that labels a machine's amplitude series as a sustained rise, a step to a stable plateau, a spike with recovery, no change, or insufficient data, and estimates the onset of the change. Written in Python 3.13 standard library only.

## Approach

All statistics run in log10 amplitude. Inactive floor readings are separated from active ones by deterministic 2-means clustering plus co-occurrence, sandwich, and sub-population tests; isolated sensor glitches are removed for analysis only (they still count toward the confirmation rules). The active series is binned and fitted with flat, step, two-line ramp, three-segment ramp, and spike models by least squares; the best shape wins under noise-scaled thresholds, with guards against returns to an earlier level and against a ramp that only fits drift. The onset is refined on the raw readings (flat+line split for ramps, bracketing midpoint for spikes). Finally the confirmation rules are applied: enough active readings spanning enough days before and after the onset, a post-onset core that actually sits above the pre level, and the rule C tail check for a departure only at the very end.

## Run it

```sh
python3 main.py
```

It reads one JSON line per `.in` file from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line per `.out` file to `MAKEFUN_OUTPUT_DIR` (default `/output`).

Entered on [make.fun](https://make.fun/?ref=za0zfbxx&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
