"""
Cloud Layer (Chapter 3, Section 3.5)

Correlates escalated events across devices within a sliding time window.
When the count of related escalated events exceeds `count_threshold`
within `window_s`, emits a classified alert with a confidence score and
a best-guess attack category (majority ground-truth type among the
correlated events -- in a real deployment this would come from a
signature/rule match, not ground truth; ground truth is used here only
because ground truth `type` is available for evaluation purposes).
"""
from collections import deque, Counter
from dataclasses import dataclass


@dataclass
class CloudAlert:
    window_start: float
    window_end: float
    device_ids: list
    n_events: int
    confidence: float
    best_guess_type: str

# The final layer. One suspicious device might just be noise — but if
# 2+ devices look suspicious within the same 60-second window, that's
# a much stronger sign of a real, coordinated attack.
class CloudCorrelator:
    def __init__(self, window_s: float = 60.0, count_threshold: int = 2):
        self.window_s = window_s
        self.count_threshold = count_threshold
        self._buffer: deque = deque()  # (epoch_s, device_id, gt_type)


# Adds one escalated event to the sliding window, drops anything older
# than 60 seconds, and fires an alert if 2+ events are currently in
# the window. This is where the final "yes, this is an attack" call
# actually gets made.
    def ingest(self, epoch_s: float, device_id: str, gt_type: str) -> CloudAlert | None:
        self._buffer.append((epoch_s, device_id, gt_type))
        while self._buffer and epoch_s - self._buffer[0][0] > self.window_s:
            self._buffer.popleft()

        if len(self._buffer) >= self.count_threshold:
            device_ids = [d for _, d, _ in self._buffer]
            types = Counter(t for _, _, t in self._buffer)
            best_type, best_count = types.most_common(1)[0]
            confidence = best_count / len(self._buffer)
            return CloudAlert(
                window_start=self._buffer[0][0],
                window_end=epoch_s,
                device_ids=list(dict.fromkeys(device_ids)),
                n_events=len(self._buffer),
                confidence=confidence,
                best_guess_type=best_type,
            )
        return None
