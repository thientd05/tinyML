# tinyML: ECG anomaly detection on an ESP32

Which model should run on a microcontroller? Six model families for heartbeat anomaly detection, compared under one
protocol, converted to plain C and measured on real hardware (ESP32-WROOM-32).

**Result:** a linear SVM on 21 hand-crafted features wins the deployment trade-off. It has the best precision at the
target recall and the best ROC-AUC on unseen patients (0.91), uses 0.2 KB of flash and takes ~1 ms per beat on the
ESP32, 14–21× faster than the best LSTM and CNN. All 36 models run on the board with bit-exact parity to Python; the
5 that miss the device limits all fail on latency, never on memory.

![Precision vs on-device latency](results/cross_family_pareto.png)

## Task

- **Data:** MIT-BIH Arrhythmia Database (PhysioNet, 360 Hz, lead MLII). One sample = one beat, a 200-sample window
  around the R peak.
- **Labels:** binary AAMI grouping: N, L, R, e, j → normal; every other beat → abnormal (~11 % of beats). Paced records
  102, 104, 107 and 217 are excluded.
- **Split:** patient-wise (de Chazal DS1 train / DS2 test), so no patient appears in both sets. The decision threshold
  is tuned on held-out DS1 patients (records 207, 209, 215).
- **Operating point:** recall ≥ 0.95 on abnormal beats (missing an abnormal beat is the costly error); among models
  that reach it, higher precision means fewer false alarms.
- **Device limits:** latency ≤ 100 ms per beat end to end, flash ≤ 2 MB, RAM ≤ 64 KB.

## Method

1. **Label-free cleaning**, applied identically to train and test: lead selection by name (record 114 stores V5 in
   channel 0), RR intervals computed between real beats only, R-peak realignment, and removal of physically invalid
   beats (flat line, clipping). 6 beats are removed in total, all normal; none from the test set.
2. **Capacity sweep:** 6 sizes per family on a monotone cost knob (tree nodes, support vectors, MACs), 36
   configurations in all, so each family gives a quality-vs-cost curve rather than one point.
3. **Five seeds per configuration;** winners are chosen on the mean, because precision at recall 0.95 of the neural
   models moves by about ±0.05 between seeds.
4. **On-device validation:** every model is exported to plain C (`tools/export_esp32.py`) and run on the ESP32. The
   on-device label matches the Python label on every embedded beat for all 36 models (parity 1.0000). Quality is
   measured on the full DS2 set on the PC; the board gives per-beat latency and heap.

## Results

Best variant of each family among the 31 configurations that meet all device limits (`results/summary.csv`,
`results/winners.json`):

| Family | Best variant | Precision @ recall 0.95 (mean ± std, 5 seeds) | ROC-AUC | Recall on test patients | Flash | Latency on ESP32 |
|---|---|---|---|---|---|---|
| SVM | `linear` | 0.193 ± 0.000 | 0.907 | 0.918 | 0.2 KB | 1.0 ms |
| 1D CNN | `c8-16` | 0.172 ± 0.051 | 0.848 | 0.965 | 52.9 KB | 21.1 ms |
| LSTM | `h8` | 0.152 ± 0.007 | 0.832 | 0.987 | 1.4 KB | 14.2 ms |
| CNN-LSTM (CRNN) | `c16-32_h16` | 0.136 ± 0.012 | 0.822 | 0.945 | 23.1 KB | 54.8 ms |
| XGBoost | `x50_d2` | 0.130 ± 0.000 | 0.843 | 0.740 | 6.8 KB | 1.0 ms |
| Random Forest | `n10_d5` | 0.127 ± 0.012 | 0.849 | 0.782 | 12.0 KB | 1.0 ms |

- *Precision @ recall 0.95*: on the test patients, at the threshold that gives recall 0.95 there. A classifier that
  guesses at the base rate scores ~0.11.
- *Recall on test patients*: with the threshold tuned on the held-out DS1 patients, i.e. how well the operating point
  transfers to new patients.
- *Latency*: end to end on the ESP32; the feature-based models (RF, XGBoost, SVM) include ~0.93 ms of feature
  extraction (wavelet + FFT).

**Observations**

- Bigger is not better: the smallest model of the SVM family wins, and RF precision stays at 0.11–0.13 across a 32×
  range of model size. Boosting does not beat bagging, and the CNN-LSTM hybrid does not beat the plain CNN.
- Measuring on the device changes the answer: the CRNN with the highest precision (`c16-32-32_h32`, 0.154) takes
  140.8 ms per beat, so the feasible CRNN winner is a smaller one.
- Thresholds transfer unevenly to new patients: the CNN and LSTM keep recall at 0.97–0.99, the CRNN 0.95, the SVM
  0.92, RF and XGBoost 0.74–0.78. If recall 0.95 on new patients is a hard requirement, the 1D CNN (`c8-16`) is the
  alternative.
- Precision at recall 0.95 stays within 0.13–0.19 for all six families. The limit comes from the AAMI labels
  (supraventricular beats look normal; bundle-branch-block beats look abnormal but are labeled normal), not from the
  choice of model.

## Setup

Python 3.10+, PlatformIO CLI, and optionally an NVIDIA GPU for the CNN, LSTM and CRNN.

```bash
git clone https://github.com/thientd05/tinyML.git && cd tinyML
python3.10 -m venv env && source env/bin/activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

MIT-BIH (~70 MB) is downloaded through `wfdb` on first use and cached in `dataset/cache/`.

Versions that produced the results: Python 3.10.19, PyTorch 2.11.0+cu126, scikit-learn 1.7.2, XGBoost 3.2.0,
NumPy 2.1.3, SciPy 1.15.3, PyWavelets 1.8.0, wfdb 4.3.1, PlatformIO Core 6.1.19 with `espressif32` 7.0.1. Hardware:
GTX 1650 (training), ESP32-WROOM-32 (ESP32-D0WD-V3, 240 MHz, 320 KB RAM, 4 MB flash, no PSRAM).

## Running

All commands run from the repository root.

```bash
# train one family (skips sweep points already trained; --retrain forces a rerun)
python -m src.models.svm            # also: rf, xgb, cnn, lstm, crnn

# reported path: every sweep point on 5 seeds, seed-median checkpoint kept, mean/std recorded
PYTHONPATH=. python tools/multiseed.py --seeds 5

# aggregate -> results/summary.csv, winners.json, figures (with the on-device latencies)
python -m src.analysis.analyze --latency esp32/benchmark_sweep.txt --feature-us 925.5 --pr-curves
```

**On the ESP32.** The weights of all 36 models (~4.2 MB) exceed the 3 MB app partition, so the firmware is built in
two groups: `group_a` = RF + SVM + LSTM, `group_b` = XGBoost + CNN + CRNN. Each model keeps its global index, so the
parity check stays valid per group.

```bash
PYTHONPATH=. python tools/export_esp32.py                 # weights + 20 embedded test beats -> esp32/include/*.h
pio run -d esp32 -e group_a -t upload                     # hold BOOT if esptool waits on "Connecting..."
PYTHONPATH=. python tools/read_serial.py /dev/ttyUSB0 90 "loop idle"
pio run -d esp32 -e group_b -t upload
PYTHONPATH=. python tools/read_serial.py /dev/ttyUSB0 90 "loop idle"
# append both tables to esp32/benchmark_sweep.txt, then rerun analyze --latency
```

## Repository layout

```
src/                 library code (imported, never imports tools/)
  config.py          paths, beat geometry, cleaning parameters, device budgets, DS1/DS2 split, AAMI symbols
  data/              download, cleaning, segmentation, hand-crafted features, dataset assembly
  models/            one package per family (rf, xgb, svm, cnn, lstm, crnn); cost.py = MACs and flash
  training/          multiseed.py: the 5-seed path used for every reported number
  evaluation/        metrics and operating-point selection
  analysis/          aggregation, feasibility gate, winner selection, plots
tools/               command-line entry points: multi-seed runner, export to C, serial reader, figures
esp32/               PlatformIO firmware (src/main.cpp, kernels, generated model headers) and benchmark logs
results/             generated: summary.csv (all 36 configurations), winners.json, figures; archive/ = raw logs
docs/img/            photos of the serial output from the board
```

Lint: `ruff check .` (configured in `pyproject.toml`).

## Limitations and next steps

- Binary labels only; a 5-class AAMI evaluation (N / SVEB / VEB / F / Q) would show which classes limit precision.
- The SVM's threshold loses recall on new patients (0.918); per-device recalibration or alarm debouncing over several
  beats are the cheapest fixes.
- No quantization yet; int8 kernels for the CNN and LSTM are the obvious next step for latency.
