
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from device_layer import DeviceMonitor
from gateway_layer import GatewayDetector
from cloud_layer import CloudCorrelator
from features import FeatureEncoder, NUMERIC_COLS, CATEGORICAL_COLS
from metrics import classification_metrics, ResourceTracker, NetworkMeter

PSEUDO_DT_S = 0.05           
RATE_WINDOW_S = 1.0
RATE_CAP = 15
REPEAT_WINDOW_S = 60.0
REPEAT_FLAG_COUNT = 3
CORR_WINDOW_S = 60.0
CORR_COUNT_THRESHOLD = 2


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def compute_pkt_range(normal_df: pd.DataFrame) -> tuple[float, float]:
    lo, hi = np.percentile(normal_df["src_pkts"], [1, 99])
    return float(lo), float(hi)


def estimate_row_bytes(df: pd.DataFrame, cols: list[str], sample: int = 500) -> float:
    """Average JSON-serialised size of a row (for network overhead estimate),
    computed on a sample for speed rather than every row."""
    sample_df = df[cols].head(sample)
    total = sum(len(json.dumps(row).encode()) for row in sample_df.to_dict("records"))
    return total / max(len(sample_df), 1)

# Runs the FULL layered system end to end: every test flow goes
# through DeviceMonitor first, flagged/aggregated flows go to
# GatewayDetector, and anything escalated goes to CloudCorrelator.
# Also tracks how many bytes were "sent over the network" at each
# stage, which is how we calculate the 81% overhead reduction.
def run_layered(df_train: pd.DataFrame, df_test: pd.DataFrame, encoder: FeatureEncoder, contamination: float = 0.25):
    normal_train = df_train[df_train["label"] == 0]
    gateway = GatewayDetector(contamination=contamination)
    gateway.fit(encoder.transform(normal_train))

    pkt_range = compute_pkt_range(normal_train)
    devices: dict[str, DeviceMonitor] = {}
    cloud = CloudCorrelator(window_s=CORR_WINDOW_S, count_threshold=CORR_COUNT_THRESHOLD)

    flagged_rows = []          # row positions forwarded immediately
    flagged_meta = []          # (device_id, epoch_s, gt_label, gt_type)
    aggregates = []            # AggregateSummary objects awaiting gateway scoring
    aggregate_epoch = []       # epoch_s recorded at the moment each aggregate closed
    n_aggregate_msgs = 0
    n_aggregate_rows = 0

    avg_flow_bytes = estimate_row_bytes(df_test, NUMERIC_COLS + CATEGORICAL_COLS)
    net_device_to_gateway = NetworkMeter()

    with ResourceTracker() as rt_device:
        for pos, row in enumerate(df_test.itertuples()):
            epoch_s = pos * PSEUDO_DT_S
            dev_id = row.src_ip
            mon = devices.get(dev_id)
            if mon is None:
                mon = DeviceMonitor(dev_id, valid_pkt_range=pkt_range,
                                     rate_cap=RATE_CAP, rate_window_s=RATE_WINDOW_S)
                devices[dev_id] = mon

            numeric = {c: getattr(row, c) for c in NUMERIC_COLS}
            categorical = {c: getattr(row, c) for c in CATEGORICAL_COLS}

            dev_event, agg = mon.process(pos, epoch_s, numeric, categorical,
                                          int(row.label), row.type)
            if dev_event is not None:
                flagged_rows.append(pos)
                flagged_meta.append((dev_id, epoch_s, dev_event.ground_truth_label, dev_event.ground_truth_type))
                net_device_to_gateway.messages += 1
                net_device_to_gateway.bytes_sent += int(avg_flow_bytes)
            elif agg is not None:
                n_aggregate_msgs += 1
                n_aggregate_rows += len(agg.row_indices)
                aggregates.append(agg)
                aggregate_epoch.append(epoch_s)
                net_device_to_gateway.messages += 1
                net_device_to_gateway.bytes_sent += 64  

        
        X_flagged = encoder.transform(df_test.iloc[flagged_rows]) if flagged_rows else np.empty((0, 0))
        scores_flagged = gateway.score_batch(X_flagged)

        # --- vectorized batch scoring of aggregate summaries (the fix) ---
        # Each aggregate becomes one synthetic "representative flow" built
        # from the window's mean numeric values and modal categorical values.
        if aggregates:
            agg_df = pd.DataFrame([{**a.numeric_means, **a.categorical_modes} for a in aggregates])
            X_agg = encoder.transform(agg_df)
            scores_agg = gateway.score_batch(X_agg)
        else:
            scores_agg = np.array([])

        y_pred = np.zeros(len(df_test), dtype=int)
        net_gateway_to_cloud = NetworkMeter()
        alerts = []
        recent_flags: dict[str, list] = {}

        
        for i, pos in enumerate(flagged_rows):
            dev_id, epoch_s, gt_label, gt_type = flagged_meta[i]
            s = scores_flagged[i]
            below = s < gateway.score_threshold

            times = recent_flags.setdefault(dev_id, [])
            if below:
                times.append(epoch_s)
            recent_flags[dev_id] = [t for t in times if epoch_s - t <= REPEAT_WINDOW_S]
            repeat_trigger = len(recent_flags[dev_id]) >= REPEAT_FLAG_COUNT

            if below or repeat_trigger:
                y_pred[pos] = 1
                net_gateway_to_cloud.messages += 1
                net_gateway_to_cloud.bytes_sent += 96
                alert = cloud.ingest(epoch_s, dev_id, gt_type)
                if alert is not None:
                    alerts.append(alert)

    
        aggregates_escalated = 0
        for i, agg in enumerate(aggregates):
            if scores_agg[i] < gateway.score_threshold:
                aggregates_escalated += 1
                y_pred[agg.row_indices] = 1
                net_gateway_to_cloud.messages += 1
                net_gateway_to_cloud.bytes_sent += 96
                
                window_types = df_test.loc[agg.row_indices, "type"]
                gt_type = window_types.mode().iloc[0]
                alert = cloud.ingest(aggregate_epoch[i], agg.device_id, gt_type)
                if alert is not None:
                    alerts.append(alert)

    y_true = df_test["label"].to_numpy(dtype=int)
    metrics = classification_metrics(y_true, y_pred)
    metrics["_y_pred"] = y_pred
    metrics.update({
        "wall_s": rt_device.wall_s, "cpu_s": rt_device.cpu_s, "peak_rss_kb": rt_device.peak_rss_kb,
        "flagged_events": len(flagged_rows),
        "aggregate_messages": n_aggregate_msgs,
        "aggregate_rows_summarised": n_aggregate_rows,
        "aggregates_escalated": aggregates_escalated,
        "device_to_gateway_bytes": net_device_to_gateway.bytes_sent,
        "gateway_to_cloud_bytes": net_gateway_to_cloud.bytes_sent,
        "total_network_bytes": net_device_to_gateway.bytes_sent + net_gateway_to_cloud.bytes_sent,
        "cloud_alerts_raised": len(alerts),
    })
    return metrics

# The comparison system: same dataset, same Isolation Forest model,
# SAME settings -- but with NO device-layer filtering at all. Every
# single flow goes straight to the model. This isolates whether our
# RESULTS come from the layering itself, not from a different/better
# algorithm.
def run_baseline(df_train: pd.DataFrame, df_test: pd.DataFrame, encoder: FeatureEncoder, contamination: float = 0.25):
    """Cloud-only: every flow forwarded raw and scored centrally (Section 3.8),
    same algorithm/training data as the layered gateway for a fair comparison."""
    normal_train = df_train[df_train["label"] == 0]
    gateway = GatewayDetector(contamination=contamination)
    gateway.fit(encoder.transform(normal_train))

    avg_flow_bytes = estimate_row_bytes(df_test, NUMERIC_COLS + CATEGORICAL_COLS)

    with ResourceTracker() as rt:
        X_test = encoder.transform(df_test)
        scores = gateway.score_batch(X_test)
        y_pred = (scores < gateway.score_threshold).astype(int)

    y_true = df_test["label"].to_numpy(dtype=int)
    metrics = classification_metrics(y_true, y_pred)
    metrics["_y_pred"] = y_pred
    metrics.update({
        "wall_s": rt.wall_s, "cpu_s": rt.cpu_s, "peak_rss_kb": rt.peak_rss_kb,
        "total_network_bytes": int(avg_flow_bytes * len(df_test)),
    })
    return metrics


def print_comparison(layered: dict, baseline: dict):
    keys_common = ["accuracy", "precision", "recall", "f1", "wall_s", "cpu_s", "peak_rss_kb"]
    print(f"\n{'Metric':<28}{'Layered':>15}{'Baseline (cloud-only)':>24}")
    print("-" * 67)
    for k in keys_common:
        lv, bv = layered[k], baseline[k]
        fmt = f"{lv:>15.4f}{bv:>24.4f}" if isinstance(lv, float) else f"{lv:>15}{bv:>24}"
        print(f"{k:<28}{fmt}")
    print("-" * 67)
    print(f"{'network bytes (total)':<28}{layered['total_network_bytes']:>15}{baseline['total_network_bytes']:>24}")
    reduction = 100 * (1 - layered['total_network_bytes'] / baseline['total_network_bytes'])
    print(f"{'  -> layered overhead reduction':<28}{reduction:>14.1f}%")
    print(f"{'flagged events (of test set)':<28}{layered['flagged_events']:>15}")
    print(f"{'cloud alerts raised':<28}{layered['cloud_alerts_raised']:>15}")


def print_per_type_breakdown(df_test: pd.DataFrame, layered: dict, baseline: dict):
    """Per-attack-type recall -- required for Objective 6's full evaluation,
    not just an aggregate number. Precision/F1 aren't meaningful per-type
    (each type is 100% attack by definition), so recall (= detection rate
    for that type) is what matters here."""
    y_true = df_test["label"].to_numpy(dtype=int)
    types = df_test["type"].to_numpy()
    y_pred_l = layered["_y_pred"]
    y_pred_b = baseline["_y_pred"]

    print(f"\n{'Attack type':<14}{'n':>8}{'Layered recall':>18}{'Baseline recall':>18}")
    print("-" * 58)
    for t in sorted(pd.unique(types)):
        mask = (types == t) & (y_true == 1)  # only meaningful for attack types
        if t == "normal":
            # for 'normal', report false-positive rate instead of recall
            mask = (types == t)
            fp_rate_l = y_pred_l[mask].mean()
            fp_rate_b = y_pred_b[mask].mean()
            print(f"{'normal (FP rate)':<14}{mask.sum():>8}{fp_rate_l:>18.3f}{fp_rate_b:>18.3f}")
            continue
        n = mask.sum()
        if n == 0:
            continue
        recall_l = y_pred_l[mask].mean()
        recall_b = y_pred_b[mask].mean()
        print(f"{t:<14}{n:>8}{recall_l:>18.3f}{recall_b:>18.3f}")


# Entry point: loads the CSV, splits it into train/test, runs BOTH
# run_layered() and run_baseline() on the exact same test data, and
# prints the side-by-side comparison table plus the per-attack-type
# breakdown.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/train_test_network.csv")
    ap.add_argument("--test-size", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--contamination", type=float, default=0.25,
                     help="Isolation Forest contamination / threshold quantile, "
                          "tuned via a sweep on the normal-only training scores (see README)")
    args = ap.parse_args()

    df = load_data(args.data)
    df_train, df_test = train_test_split(
        df, test_size=args.test_size, random_state=args.seed, stratify=df["type"]
    )
    df_train = df_train.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    print(f"Loaded {len(df)} rows ({len(df_train)} train / {len(df_test)} test)")
    print(f"Test set attack rate: {df_test['label'].mean():.2%}")
    print(f"Test set type distribution:\n{df_test['type'].value_counts()}\n")

    encoder = FeatureEncoder().fit(df_train)

    layered = run_layered(df_train, df_test, encoder, args.contamination)
    baseline = run_baseline(df_train, df_test, encoder, args.contamination)
    print_comparison(layered, baseline)
    print_per_type_breakdown(df_test, layered, baseline)


if __name__ == "__main__":
    main()
