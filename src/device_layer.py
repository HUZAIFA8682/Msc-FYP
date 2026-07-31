"""
Device Layer (Chapter 3, Section 3.3) -- v3.

v2 fixed the recall gap by scoring aggregate summaries (see
tune_contamination.md / README). That fix pushed the normal-traffic
false-positive rate to 74%, traced to the conn-state check: it flagged
ANY single failed/rejected/reset connection, and 63% of normal traffic
in this dataset has at least one such flow. v3 changes the conn-state
check from "any failed state" to "repeated failed states from the same
device within the rate window" (a much more standard scanning/DoS
signature -- a handful of rejected connections is normal background
noise; a burst of them from one device is not).
"""
from collections import deque, Counter
from dataclasses import dataclass, field
from typing import Optional

FAILED_STATES = {"REJ", "RSTR", "RSTO", "RSTOS0", "RSTRH", "S0"}

NUMERIC_AGG_COLS = ["duration", "src_bytes", "dst_bytes", "missed_bytes",
                     "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes"]
CATEGORICAL_AGG_COLS = ["proto", "service", "conn_state"]


@dataclass
class DeviceEvent:
    device_id: str
    row_index: int
    reason: str
    ground_truth_label: int = 0
    ground_truth_type: str = "normal"


@dataclass
class AggregateSummary:
    device_id: str
    row_indices: list           
    numeric_means: dict         
    categorical_modes: dict     


class DeviceMonitor: # One of these is created per device (per src_ip). 
#It watches that device's traffic and decides, flow by flow, whether something needs
# to be sent up to the Gateway immediately, or whether it can be
# safely bundled into a cheap summary instead.
    """One instance per src_ip (Section 3.3)."""

    def __init__(
        self,
        device_id: str,
        valid_pkt_range: tuple[float, float],
        z_thresh: float = 3.0,
        rolling_window: int = 20,
        rate_cap: int = 15,
        rate_window_s: float = 1.0,
        aggregate_every: int = 20,
        failed_state_cap: int = 5,
        failed_state_window_s: float = 1.0,
    ):
        self.device_id = device_id
        self.valid_pkt_range = valid_pkt_range
        self.z_thresh = z_thresh
        self.rate_cap = rate_cap
        self.rate_window_s = rate_window_s
        self.aggregate_every = aggregate_every
        self.failed_state_cap = failed_state_cap
        self.failed_state_window_s = failed_state_window_s

        self._pkt_buffer: deque = deque(maxlen=rolling_window)
        self._recent_times: deque = deque()
        self._recent_failed_times: deque = deque()

        self._agg_row_indices: list = []
        self._agg_numeric = {c: [] for c in NUMERIC_AGG_COLS}
        self._agg_categorical = {c: Counter() for c in CATEGORICAL_AGG_COLS}
        # Runs one incoming flow through all 4 checks in order (see comments
        # on the four _check_* methods below). If ANY check fails, the flow is
        # flagged and sent to the Gateway immediately. If it passes all 4, it's
        # added to a rolling "summary" instead — every 20 clean flows get
        # averaged into one lightweight record before being sent on, which is
        # how we avoid flooding the network with data that's probably fine.
    def process(self, row_index: int, epoch_s: float, numeric: dict, categorical: dict,
                gt_label: int = 0, gt_type: str = "normal"):
        src_pkts = numeric["src_pkts"]
        conn_state = categorical["conn_state"]

        
        if conn_state in FAILED_STATES:
            self._recent_failed_times.append(epoch_s)
        while self._recent_failed_times and epoch_s - self._recent_failed_times[0] > self.failed_state_window_s:
            self._recent_failed_times.popleft()

        reason = self._check_conn_state()
        if reason is None:
            reason = self._check_range(src_pkts)
        if reason is None:
            reason = self._check_rate(epoch_s)
        if reason is None:
            reason = self._check_zscore(src_pkts)

        self._pkt_buffer.append(src_pkts)
        self._recent_times.append(epoch_s)
        while self._recent_times and epoch_s - self._recent_times[0] > self.rate_window_s:
            self._recent_times.popleft()

        if reason is not None:
            return DeviceEvent(self.device_id, row_index, reason, gt_label, gt_type), None

        self._agg_row_indices.append(row_index)
        for c in NUMERIC_AGG_COLS:
            self._agg_numeric[c].append(numeric[c])
        for c in CATEGORICAL_AGG_COLS:
            self._agg_categorical[c][categorical[c]] += 1

        summary = None
        if len(self._agg_row_indices) >= self.aggregate_every:
            numeric_means = {c: sum(v) / len(v) for c, v in self._agg_numeric.items()}
            categorical_modes = {c: cnt.most_common(1)[0][0] for c, cnt in self._agg_categorical.items()}
            summary = AggregateSummary(self.device_id, list(self._agg_row_indices),
                                        numeric_means, categorical_modes)
            self._agg_row_indices = []
            self._agg_numeric = {c: [] for c in NUMERIC_AGG_COLS}
            self._agg_categorical = {c: Counter() for c in CATEGORICAL_AGG_COLS}

        return None, summary


    # Flags a device only after 5+ failed/rejected connections within 1
    # second. and  this used to flag on just ONE failed connection, but
    # that caused 74% of NORMAL traffic to get flagged too (a lot of
    # ordinary traffic has the occasional rejected connection). Requiring
    # 5 in a row is a much stronger sign of actual scanning/attack behaviour.
    def _check_conn_state(self) -> Optional[str]:
        if len(self._recent_failed_times) >= self.failed_state_cap:
            return f"repeated_failed_conn_state(>={self.failed_state_cap} in {self.failed_state_window_s}s)"
        return None

    # Flags anything with a packet count outside what "normal" looked like
    # during training (bottom 1% / top 1% of normal traffic).

    def _check_range(self, value: float) -> Optional[str]:
        lo, hi = self.valid_pkt_range
        if value < lo or value > hi:
            return f"out_of_range_pkts(value={value}, range={self.valid_pkt_range})"
        return None


    # Flags a device sending more than 15 flows per second — a classic
    # sign of flooding/DoS-style behaviour.
    def _check_rate(self, epoch_s: float) -> Optional[str]:
        if len(self._recent_times) + 1 > self.rate_cap:
            return f"flow_rate_exceeded(>{self.rate_cap} flows/{self.rate_window_s}s)"
        return None

# Compares this flow to the device's OWN recent average
    def _check_zscore(self, value: float) -> Optional[str]:
        if len(self._pkt_buffer) < max(5, self._pkt_buffer.maxlen // 2):
            return None
        mean = sum(self._pkt_buffer) / len(self._pkt_buffer)
        var = sum((x - mean) ** 2 for x in self._pkt_buffer) / len(self._pkt_buffer)
        std = var ** 0.5
        if std < 1e-6:
            return None
        z = abs(value - mean) / std
        if z > self.z_thresh:
            return f"zscore_breach(z={z:.2f} > {self.z_thresh})"
        return None
