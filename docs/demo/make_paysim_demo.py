"""100 transactions in PaySim's own format for a quick demo replay (seeded, same file every time).

    python docs/demo/make_paysim_demo.py   ->  docs/demo/paysim_demo_100.csv

12 hours of data (steps 1-12). 6 fraud rows, done the way PaySim fraud looks: a TRANSFER that empties the
account, then a CASH_OUT of the same amount from the receiving account (3 such pairs).
"""
from pathlib import Path
import random

import pandas as pd

rnd = random.Random(7)
OUT = Path(__file__).resolve().parent / "paysim_demo_100.csv"
cust = [f"C{rnd.randint(10**8, 2 * 10**9)}" for _ in range(120)]
merch = [f"M{rnd.randint(10**8, 2 * 10**9)}" for _ in range(40)]
rows = []


def add(step, kind, amount, orig, dest, fraud=0, empty=False):
    old_o = round(amount if empty else amount + rnd.uniform(0, 60_000), 2) if kind != "CASH_IN" else round(rnd.uniform(0, 50_000), 2)
    new_o = round(old_o + amount, 2) if kind == "CASH_IN" else round(max(old_o - amount, 0.0), 2)
    old_d = 0.0 if dest.startswith("M") else round(rnd.uniform(0, 200_000), 2)
    new_d = old_d if dest.startswith("M") else round(old_d + (amount if kind in ("TRANSFER", "CASH_OUT") else 0), 2)
    rows.append({"step": step, "type": kind, "amount": round(amount, 2), "nameOrig": orig, "oldbalanceOrg": old_o,
                 "newbalanceOrig": new_o, "nameDest": dest, "oldbalanceDest": old_d, "newbalanceDest": new_d,
                 "isFraud": fraud, "isFlaggedFraud": 0})


frauds = [(3, 181_000.00), (7, 1_250_430.55), (10, 64_950.20)]
for step, amt in frauds:
    victim, mule = f"C{rnd.randint(10**8, 2 * 10**9)}", f"C{rnd.randint(10**8, 2 * 10**9)}"
    add(step, "TRANSFER", amt, victim, mule, fraud=1, empty=True)
    add(step, "CASH_OUT", amt, mule, rnd.choice(cust), fraud=1, empty=True)

while len(rows) < 100:
    step = rnd.randint(1, 12)
    kind = rnd.choices(["PAYMENT", "CASH_OUT", "CASH_IN", "TRANSFER", "DEBIT"], [34, 35, 22, 8, 1])[0]
    if kind == "PAYMENT":
        add(step, kind, rnd.lognormvariate(8.6, 0.9), rnd.choice(cust), rnd.choice(merch))
    elif kind == "TRANSFER":
        add(step, kind, rnd.lognormvariate(12.5, 0.9), rnd.choice(cust), rnd.choice(cust))
    elif kind == "DEBIT":
        add(step, kind, rnd.lognormvariate(8.5, 0.7), rnd.choice(cust), rnd.choice(cust))
    else:
        add(step, kind, rnd.lognormvariate(11.8, 1.0), rnd.choice(cust), rnd.choice(cust))

df = pd.DataFrame(rows).sort_values("step", kind="mergesort").reset_index(drop=True)
df.to_csv(OUT, index=False)
print(f"wrote {OUT}  rows={len(df)}  fraud={int(df.isFraud.sum())}  steps {df.step.min()}..{df.step.max()}")
