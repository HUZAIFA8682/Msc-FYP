# Data folder

Your `train_test_network.csv` (downloaded from Kaggle) goes here.

This zip does NOT include the CSV itself (it's ~30MB) — copy your
downloaded file into this folder so the path is:

    iot_project/data/train_test_network.csv

Then run (from the `src` folder):

    python3 pipeline.py --data ../data/train_test_network.csv

Expected columns (Zeek/Bro connection-log style):
src_ip, src_port, dst_ip, dst_port, proto, service, duration, src_bytes,
dst_bytes, conn_state, missed_bytes, src_pkts, src_ip_bytes, dst_pkts,
dst_ip_bytes, dns_*, ssl_*, http_*, weird_*, label, type

If your file has different column names/casing, adjust `load_data()` in
`src/pipeline.py` or rename the columns to match.
