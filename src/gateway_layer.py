"""
Gateway Layer (Chapter 3, Section 3.4)

Scores events forwarded by the device layer using Isolation Forest.
Events scoring below the tuned threshold are logged as verified-normal
(feedback record). Events scoring above threshold, OR events from a
device flagged >= repeat_flag_count times within repeat_window_s, are
escalated to the cloud layer (Table 3.1, "Gateway -> Cloud" row).
"""
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Optional
import numpy as np
from sklearn.ensemble import IsolationForest


@dataclass
class GatewayVerdict:
    device_id: str
    timestamp: str
    value: float
    if_score: float          
    escalate: bool
    reason: str
    ground_truth_label: int = 0
    ground_truth_type: str = "normal"

# The "smart" layer. Uses Isolation Forest, trained ONLY on known-normal
# traffic (not attacks) so it learns what "normal" looks like and can
# spot anything that doesn't fit that pattern.
class GatewayDetector:
    def __init__(self, contamination: float = 0.15, score_threshold: Optional[float] = None,
                 repeat_flag_count: int = 3, repeat_window_s: float = 60.0, random_state: int = 42):
        self.model = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=random_state,
        )
        self.score_threshold = score_threshold  
        self._recent_flags: dict[str, deque] = defaultdict(deque)
        self.repeat_flag_count = repeat_flag_count
        self.repeat_window_s = repeat_window_s
    # Trains the model once, offline, before the system goes live.
    # Also calculates the score threshold: anything that scores below this
    # cutoff (i.e., looks unusual) gets treated as suspicious later.
    def fit(self, X_train: np.ndarray):
        """Train offline on the TON_IoT training split (or synthetic equivalent)."""
        self.model.fit(X_train)
        if self.score_threshold is None:
            
            train_scores = self.model.decision_function(X_train)
            self.score_threshold = float(np.quantile(train_scores, self.model.contamination))

    def score(self, x: np.ndarray) -> float:
        return float(self.model.decision_function(x.reshape(1, -1))[0])

    def score_batch(self, X: np.ndarray) -> np.ndarray:
        """Vectorized scoring for many events at once (used for performance --
        mathematically identical to scoring each row individually, since
        Isolation Forest scores each point independently of the others)."""
        if len(X) == 0:
            return np.array([])
        return self.model.decision_function(X)


    def evaluate(self, device_id: str, timestamp: str, epoch_s: float, x: np.ndarray,
                 gt_label: int = 0, gt_type: str = "normal") -> GatewayVerdict:
        s = self.score(x)
        below_threshold = s < self.score_threshold

        # track repeat flags per device within a rolling time window
        dq = self._recent_flags[device_id]
        if below_threshold:
            dq.append(epoch_s)
        while dq and epoch_s - dq[0] > self.repeat_window_s:
            dq.popleft()
        repeat_trigger = len(dq) >= self.repeat_flag_count

        escalate = below_threshold or repeat_trigger
        if escalate:
            reason = "if_score_below_threshold" if below_threshold else "repeat_flags_in_window"
        else:
            reason = "verified_normal"

        return GatewayVerdict(device_id, timestamp, float(x[0]), s, escalate, reason,
                               gt_label, gt_type)
