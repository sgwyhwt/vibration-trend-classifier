# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/sgwyhwt/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/sgwyhwt/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Built for make.fun's **Vibration Trend Classification and Onset Estimation** bounty. The bounty program pays $20 to the highest-scoring entry. See the [competition page](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) for rules and the leaderboard.

## What it does

`main.py` reads an irregularly sampled vibration series (one JSON line per `.in` file, with `timestamps` and `values`) and writes one JSON line per case:

```json
{"label": "sustained_rise", "onset_time": 42.09}
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`. `onset_time` is the estimated start of the change (in the same elapsed-days units as the input), or `null` when there is no change.

The classifier works in log10 amplitude: it separates inactive/floor readings from active ones, removes isolated glitches, estimates a wandering baseline, detects sustained departures, and then distinguishes a persistent step/rise from a temporary spike or a restart transient. Rise onsets are estimated with a windowed kink scan (local pre-level + trimmed post-slope, Huber loss); step/spike onsets use the midpoint between the last baseline reading and the first sustained elevated reading. The insufficient-data rules (too few active readings, too short a span, or a departure only at the very end) are applied before any shape is classified.

## Run

Python 3.13 standard library only — no dependencies, no network.

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

It processes every `.in` file in the input directory and writes a matching `.out` file per case. Each case takes well under the 1.2 s cap.

## License

MIT — see [LICENSE](LICENSE).
