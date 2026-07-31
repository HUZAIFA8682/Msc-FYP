"""
Generates a synthetic dataset that mirrors the schema of the real TON_IoT
IoT Fridge telemetry dataset (Alsaedi et al., 2020):

    date, time, fridge_temperature, temp_condition, label, type

label: 0 = normal, 1 = attack
type:  normal, ddos, backdoor, injection, password, ransomware,
       scanning, xss, mitm, dos

WHY SYNTHETIC DATA:
This sandbox has no network access to UNSW/Kaggle/IEEE Dataport, so the
real TON_IoT CSV cannot be downloaded here. This generator produces
data with the same columns and comparable attack signatures, so the
whole pipeline (device -> gateway -> cloud) can be built and tested now.

TO SWITCH TO THE REAL DATASET:
1. Download the IoT Fridge CSV from the TON_IoT release
   (https://research.unsw.edu.au/projects/toniot-datasets).
2. Place it at data/ton_iot_fridge.csv
3. Run pipeline.py with --data data/ton_iot_fridge.csv
   (it expects the same 6 columns listed above; see data/README.md)
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RNG = np.random.default_rng(42)

ATTACK_TYPES = ["ddos", "backdoor", "injection", "password", "ransomware", "scanning", "xss", "mitm", "dos"]


def generate(n_rows: int = 20000, attack_fraction: float = 0.012, start=None) -> pd.DataFrame:
    if start is None:
        start = datetime(2024, 1, 1, 0, 0, 0)

    rows = []
    t = start
    i = 0
    while i < n_rows:
        is_attack_block = RNG.random() < attack_fraction and i < n_rows - 50
        if is_attack_block:
            attack_type = RNG.choice(ATTACK_TYPES)
            block_len = RNG.integers(15, 60)
            for _ in range(block_len):
                if i >= n_rows:
                    break
                temp, cond, dt = _attack_reading(attack_type, t)
                rows.append((t.strftime("%d-%b-%y"), t.strftime("%H:%M:%S"), temp, cond, 1, attack_type))
                t += timedelta(seconds=dt)
                i += 1
        else:
            temp, cond, dt = _normal_reading()
            rows.append((t.strftime("%d-%b-%y"), t.strftime("%H:%M:%S"), temp, cond, 0, "normal"))
            t += timedelta(seconds=dt)
            i += 1

    return pd.DataFrame(rows, columns=["date", "time", "fridge_temperature", "temp_condition", "label", "type"])


def _normal_reading():
    # Real fridges oscillate gently around a set point, one reading every ~2-4s
    temp = float(np.clip(RNG.normal(4.0, 0.6), -1.0, 9.0))
    cond = "low" if temp < 4.5 else "high"
    dt = RNG.uniform(2.0, 4.0)
    return round(temp, 2), cond, dt


def _attack_reading(attack_type: str, t: datetime):
    """Rough, illustrative signatures per attack type -- NOT a claim of real
    TON_IoT ground truth, just enough structure for the pipeline to have
    something non-trivial to detect while real data is unavailable."""
    if attack_type in ("ddos", "dos", "scanning"):
        # flooding: many readings per second, temperature usually still plausible
        temp = float(np.clip(RNG.normal(4.0, 0.6), -1.0, 9.0))
        dt = RNG.uniform(0.02, 0.15)
    elif attack_type == "backdoor":
        # device behaving oddly: temperature pinned at an implausible extreme
        temp = float(RNG.choice([-15.0, 25.0])) + RNG.normal(0, 1.0)
        dt = RNG.uniform(2.0, 4.0)
    elif attack_type in ("injection", "xss"):
        # corrupted/spoofed payload: wild single-point spikes
        temp = float(RNG.uniform(-40, 60))
        dt = RNG.uniform(1.0, 3.0)
    elif attack_type == "password":
        # repeated access attempts -> bursts of duplicate-looking readings
        temp = float(np.clip(RNG.normal(4.0, 0.3), -1, 9))
        dt = RNG.uniform(0.3, 0.8)
    elif attack_type == "ransomware":
        # device stops reporting real changes -- flatlined/stuck reading
        temp = 4.0
        dt = RNG.uniform(2.0, 4.0)
    else:  # mitm and fallback
        temp = float(np.clip(RNG.normal(4.0, 3.0), -10, 20))
        dt = RNG.uniform(1.0, 5.0)

    cond = "low" if temp < 4.5 else "high"
    return round(temp, 2), cond, dt


if __name__ == "__main__":
    import os
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "ton_iot_fridge_synthetic.csv")
    df = generate()
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
    print(df['type'].value_counts())
