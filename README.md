# Vibration Trend Classification and Onset Estimation

`main.py` (Python 3.13, standard library only) reads a vibration series
(`timestamps`, `values`) from `MAKEFUN_INPUT_DIR` and writes `label` and
`onset_time` to `MAKEFUN_OUTPUT_DIR`.

It works in log10 space, splits off low inactive-floor readings, applies
the insufficient-data rules A/B/C, removes isolated glitches, takes
median values in time bins, and finds the strongest sustained departure
from the early baseline to locate the onset. The post-onset shape decides
the label: recovered → `spike_recovery`, still rising → `sustained_rise`,
plateau → `step_stable`, no departure → `no_change`.
