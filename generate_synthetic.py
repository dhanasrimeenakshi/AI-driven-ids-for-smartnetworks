# generate_synthetic.py
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

os.makedirs("data", exist_ok=True)
n = 20000  # total rows

def random_ip():
    return ".".join(str(random.randint(1, 254)) for _ in range(4))

protocols = ["TCP", "UDP", "ICMP"]

rows = []
start = datetime.utcnow()
for i in range(n):
    ts = start + timedelta(seconds=i)
    src = random_ip()
    dst = random_ip()
    proto = random.choice(protocols)
    duration = max(0.0, random.expovariate(1/60))  # seconds
    bytes_sent = int(max(1, random.gauss(500, 200)))
    bytes_recv = int(max(0, random.gauss(400, 200)))
    src_port = random.randint(1024, 65535)
    dst_port = random.choice([80, 443, 22, 53, 139, random.randint(1024,65535)])
    # label: 0 normal, 1 attack
    # small fraction are attacks with different patterns
    if random.random() < 0.05:
        label = 1
        # attacks often have high packets, odd ports, or specific protocols
        bytes_sent = int(max(1000, random.gauss(5000, 2000)))
        duration = max(0.0, random.expovariate(1/10))
        dst_port = random.choice([23, 3389, 6667, random.randint(1024, 2000)])
        proto = random.choice(["TCP", "UDP"])
    else:
        label = 0

    rows.append({
        "timestamp": ts.isoformat(),
        "src_ip": src,
        "dst_ip": dst,
        "protocol": proto,
        "duration": duration,
        "bytes_sent": bytes_sent,
        "bytes_recv": bytes_recv,
        "src_port": src_port,
        "dst_port": dst_port,
        "label": label
    })

df = pd.DataFrame(rows)
df.to_csv("data/synthetic_traffic.csv", index=False)
print("Saved data/synthetic_traffic.csv (rows=%d)" % len(df))
