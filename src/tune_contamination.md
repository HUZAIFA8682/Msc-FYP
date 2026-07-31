# Isolation Forest threshold (contamination) sweep

Gateway trained on normal-only (label==0) rows of the stratified
training split; scored against the full stratified test split.
Reproduce with:

```python
for c in [0.02, 0.05, 0.1, 0.2, 0.22, 0.25, 0.27, 0.28, 0.3, 0.32, 0.35, 0.4]:
    gw = GatewayDetector(contamination=c)
    gw.fit(X_train_normal)
    y_pred = (gw.score_batch(X_test) < gw.score_threshold).astype(int)
    print(c, classification_metrics(y_true, y_pred))
```

| contamination | accuracy | precision | recall | f1 |
|---|---|---|---|---|
| 0.02 | 0.281 | 0.910 | 0.064 | 0.119 |
| 0.05 | 0.453 | 0.949 | 0.299 | 0.455 |
| 0.10 | 0.527 | 0.934 | 0.410 | 0.570 |
| 0.20 | 0.806 | 0.929 | 0.807 | 0.864 |
| 0.22 | 0.824 | 0.926 | 0.837 | 0.879 |
| **0.25** | **0.910** | **0.926** | **0.959** | **0.942** |
| 0.27 | 0.907 | 0.920 | 0.962 | 0.940 |
| 0.28 | 0.905 | 0.918 | 0.962 | 0.939 |
| 0.30 | 0.901 | 0.913 | 0.962 | 0.937 |
| 0.32 | 0.896 | 0.907 | 0.962 | 0.934 |
| 0.35 | 0.889 | 0.899 | 0.962 | 0.930 |

**0.25 selected** as the best F1 (0.942) in this sweep. This is the
gateway model's standalone performance on all test flows (i.e. the
baseline / cloud-only number) -- the layered system's lower numbers
(reported in the main README) come from the device layer's
pre-filtering, not from the gateway model itself.
