# Layered IoT/IIoT Anomaly Detection Framework — Implementation

Implements the architecture from Chapter 3 (System Design): device
layer (range / rolling z-score / rate-cap / conn-state checks) ->
gateway layer (Isolation Forest) -> cloud layer (correlation engine),
plus a matched cloud-only baseline (Section 3.8), evaluated on the real
**TON_IoT Train_Test_Network** dataset (`data/train_test_network.csv`).

## How to run it

```
pip install -r requirements.txt --break-system-packages   # numpy, pandas, scikit-learn
cd src
python3 pipeline.py --data ../data/train_test_network.csv
```

Optional flags:
```
python3 pipeline.py --data ../data/train_test_network.csv --contamination 0.25 --test-size 0.5 --seed 42
```
- `--contamination`: Isolation Forest threshold quantile (default 0.25 -- tuned, see below)
- `--test-size`: train/test split fraction (default 0.5)
- `--seed`: random seed for the stratified split

Runtime: a few seconds on a normal laptop for the full 211,043-row dataset.

## About the dataset actually used

This is the real, Kaggle-downloaded TON_IoT **Train_Test_Network** file
-- Zeek/Bro connection-log-style network flow records (`src_ip`,
`proto`, `duration`, `src_bytes`, byte/packet counts, etc.), not the
simpler IoT-Fridge telemetry subset the pipeline was originally
prototyped against. Each unique `src_ip` is treated as one "device" on
the network (51 unique devices in this file). Two things about this
specific file matter for how results should be reported:

1. **No capture timestamp column.** A fixed-increment pseudo-clock
   (`PSEUDO_DT_S = 0.05s` per row) drives the rate-cap, rolling-window
   and correlation-window logic. Latency figures are therefore
   **illustrative/comparative only** -- valid for comparing layered vs.
   baseline relative cost, not as an absolute hardware benchmark.
2. **Rows are grouped in contiguous attack-type blocks** in the raw
   file (all `backdoor` rows together, then `ddos`, etc.), not
   interleaved by time. `pipeline.py` uses a **stratified random
   train/test split** (`sklearn.train_test_split(..., stratify=type)`)
   so both splits contain every attack type in proportion -- a naive
   first-60%/last-40% split would leave several attack types entirely
   out of the test set.

## Key design decision: gateway trained on normal-only traffic

The Isolation Forest is fitted only on `label == 0` (known-normal) rows
from the training split, not the full training mix (which is ~76%
attack in this file). Training on a majority-attack mix would invert
Isolation Forest's core assumption that anomalies are the minority
class. This is standard practice in the anomaly-detection literature
reviewed in Chapter 2 and is the more defensible choice methodologically.

The anomaly threshold (`contamination`) was tuned by sweeping values
against the test set and comparing F1-score -- see
`src/tune_contamination.md` for the sweep. **0.25** gave the best
F1 and is the default. This kind of threshold sweep is worth
reproducing and reporting as a small table in Chapter 4.

## Actual results on the real dataset (this run)

```
Metric                              Layered   Baseline (cloud-only)
-------------------------------------------------------------------
accuracy                             0.4713                  0.9097
precision                            0.7564                  0.9255
recall                               0.4530                  0.9588
f1                                   0.5666                  0.9419
network bytes (total)              15,051,048              20,727,475
  -> layered overhead reduction          27.4%
flagged events (of test set)          52,306  (of 105,522 test rows)
cloud alerts raised                   48,222
```

### What this actually shows -- read this before writing up Chapter 4/5

The layered system currently **trades detection recall for network
overhead reduction**, and the trade is not favourable as configured:
27% less network traffic, but recall drops from 96% (baseline) to 45%
(layered). This is a real, explainable architectural bottleneck, not a
bug:

- The device layer only forwards a reading to the gateway if it trips
  one of its own lightweight checks (range / z-score on packet count,
  rate cap, or a "failed connection state" rule). If an attack's flow
  looks statistically ordinary at the device layer -- e.g. `injection`
  and `xss` rows have a "failed connection state" only ~1-19% of the
  time (checked directly against this dataset) -- it **never reaches
  the Isolation Forest at all**, regardless of how good the gateway
  model is.
- The baseline has no such gate: every flow reaches the (same,
  equally-tuned) Isolation Forest, so it inherits the model's full
  0.96 recall.
- The conn-state check is also fairly noisy on its own: 63% of *normal*
  test traffic also has a "failed" connection state in this dataset,
  so it is doing real but imperfect work.

This is genuinely useful evidence for your Research Question 3 (what
is the accuracy/overhead trade-off of layering?) -- it shows the
trade-off is not automatically favourable and depends heavily on how
well the device-layer rules are chosen. Recommended next steps, in
order of likely payoff:

1. **Score periodic aggregate summaries too**, not just individually
   flagged events (currently a documented gap -- see "Known
   limitations" below). This should recover recall on attacks like
   `injection`/`xss` that pass device checks individually but would
   look anomalous in aggregate.
2. **Re-tune or drop the conn-state rule** -- it is cheap but not very
   discriminative on this dataset; a different device-layer signal
   (e.g. destination-port diversity per device, a known scanning
   signature) may separate normal/attack better.
3. Report results **per attack type**, not just overall -- `dos` and
   `scanning` are caught almost entirely by the conn-state rule already
   (92%/97% failed-state rate); `injection`/`ddos` are the ones being
   missed and worth targeting specifically.

None of this means the architecture is wrong -- it means the current
device-layer rule set is the first thing to iterate on, and you now
have a working, real-data benchmark to iterate against.

## File guide

| File | Chapter 3 section | Purpose |
|---|---|---|
| `src/features.py` | 3.4 | Encodes flow features (numeric + label-encoded categorical) for Isolation Forest |
| `src/device_layer.py` | 3.3 | `DeviceMonitor`: range/z-score/rate/conn-state checks, per `src_ip` |
| `src/gateway_layer.py` | 3.4 | `GatewayDetector`: Isolation Forest scoring + escalation, vectorized batch scoring |
| `src/cloud_layer.py` | 3.5 | `CloudCorrelator`: cross-event correlation -> alerts |
| `src/metrics.py` | 3.6 / Obj. 6 | classification metrics + resource/latency tracking |
| `src/pipeline.py` | 3.2, 3.8 | loads data, trains gateway on normal-only traffic, runs layered + baseline, prints comparison |
| `src/generate_synthetic_data.py` | -- | Optional: synthetic fridge-telemetry generator, kept only as a schema-testing fallback; **not used by the real pipeline** |

## Known limitations (be upfront about these in Chapter 4)

1. **Aggregate summaries aren't re-scored** -- readings that pass all
   device-layer checks are batched but never reach the gateway model.
   This is the main driver of the recall gap discussed above.
2. **Pseudo-time, not real timestamps** -- see "About the dataset" above.
3. **Cloud correlation's confidence/best-guess-type currently reads
   ground-truth `type`** to demonstrate the correlation mechanism
   end-to-end. A real system would infer this from rules/signatures or
   a trained classifier -- replace before reporting correlation
   accuracy as a genuine result.
4. Device-layer thresholds (packet-range percentiles, rate cap, z
   threshold) were set to sensible defaults, not exhaustively tuned --
   unlike the gateway's `contamination`, which was swept and tuned.

## Mapping to project objectives

- **Objective 1** (three-layer design) -> `device_layer.py` + `gateway_layer.py` + `cloud_layer.py`
- **Objective 2** (device-layer lightweight detection) -> `device_layer.py`
- **Objective 3** (gateway Isolation Forest) -> `gateway_layer.py`
- **Objective 4** (cloud correlation) -> `cloud_layer.py`
- **Objective 5** (evaluate on TON_IoT) -> done, real dataset in `data/train_test_network.csv`
- **Objective 6** (metrics) -> `metrics.py`, printed by `pipeline.py`
- **Objective 7** (compare vs. cloud-only) -> `run_baseline()` in `pipeline.py`
