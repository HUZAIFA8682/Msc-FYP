"""
Metrics collection for Objective 6: accuracy, precision, recall, F1-score,
latency, CPU usage, memory utilisation, and network overhead.
"""
import time
import json
from dataclasses import dataclass, field
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

try:
    import resource  
    _HAVE_RESOURCE = True
except ImportError:
    _HAVE_RESOURCE = False

try:
    import psutil 
    _HAVE_PSUTIL = True
except ImportError:
    _HAVE_PSUTIL = False

# Standard scoring: accuracy, precision, recall, F1 -- used to compare
# the Layered system against the Baseline on equal footing.
def classification_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

# Measures how much CPU time, wall-clock time, and memory a block of
# code used. Works on both Windows and Linux/Mac (Python's "resource"
# module doesn't exist on Windows, so this falls back to a different
# method there automatically).
class ResourceTracker:
    """Wall-clock time, CPU time, and peak resident memory for a code block.

    Uses stdlib `resource` (ru_maxrss, ru_utime+ru_stime) on Linux/Mac.
    On Windows (no `resource` module), falls back to `psutil` for memory
    if installed, or to `time.process_time()` for CPU with memory
    reported as None. Either way the CPU-time and wall-time comparisons
    between the layered and baseline runs remain valid; only the
    *absolute* memory figure's source differs by platform -- note which
    path was used when you report these numbers (see `mem_source`).
    """

    def __enter__(self):
        self._wall_start = time.perf_counter()
        self.mem_source = "none"

        if _HAVE_RESOURCE:
            r = resource.getrusage(resource.RUSAGE_SELF)
            self._cpu_start = r.ru_utime + r.ru_stime
            self.mem_source = "resource"
        else:
            self._cpu_start = time.process_time()
            if _HAVE_PSUTIL:
                self.mem_source = "psutil"

        return self

    def __exit__(self, *exc):
        self.wall_s = time.perf_counter() - self._wall_start

        if _HAVE_RESOURCE:
            r = resource.getrusage(resource.RUSAGE_SELF)
            self.cpu_s = (r.ru_utime + r.ru_stime) - self._cpu_start
            self.peak_rss_kb = r.ru_maxrss  
        else:
            self.cpu_s = time.process_time() - self._cpu_start
            if _HAVE_PSUTIL:
                self.peak_rss_kb = psutil.Process().memory_info().rss // 1024
            else:
                self.peak_rss_kb = 0  


@dataclass
class NetworkMeter:
    """Counts messages and approximate bytes sent between tiers."""
    messages: int = 0
    bytes_sent: int = 0

    def record(self, payload: dict):
        self.messages += 1
        self.bytes_sent += len(json.dumps(payload).encode("utf-8"))
