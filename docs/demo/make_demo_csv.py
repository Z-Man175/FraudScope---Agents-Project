"""Make a small bank-style transaction CSV for the Upload page demo.

    python docs/demo/make_demo_csv.py           -> docs/demo/fraudscope_demo_transactions.csv

Three days of hourly activity (~4,000 rows) with bank-export column names (transaction_time, from_account,
to_account, transaction_type, amount, is_fraud), so the upload page maps the columns on its own. Mixed in,
at known times, so the demo has something to find:

  fraud   - account takeover: a large TRANSFER that empties an account, then a CASH_OUT of the same money
          - burst: one account sends 7 transfers in 3 hours
          - repeated small transfers: 6 small transfers to the same recipient within a day
          - chain: money hops A -> B -> C -> D, ~95% forwarded at each hop, within a few hours
  legit look-alikes (should be cleared, not alerted):
          - payroll: one employer pays 12 employees in the same hour (a burst that is fine)
          - rent: the same amount to the same landlord at the same time each day

Everything is synthetic and seeded (same file every time).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import random

import pandas as pd

OUT = Path(__file__).resolve().parent / "fraudscope_demo_transactions.csv"
START = datetime(2026, 12, 1, 0, 0)
HOURS = 72
rnd = random.Random(2026)

customers = [f"C{rnd.randint(10**8, 10**9 - 1)}" for _ in range(600)]
merchants = [f"M{rnd.randint(10**8, 10**9 - 1)}" for _ in range(150)]
rows: list[dict] = []


def add(hour: float, frm: str, to: str, kind: str, amount: float, fraud: int = 0, note: str = "") -> None:
    t = START + timedelta(hours=hour, minutes=rnd.randint(0, 59) if hour == int(hour) else 0)
    rows.append({"transaction_time": t.strftime("%Y-%m-%d %H:%M:%S"), "from_account": frm, "to_account": to,
                 "transaction_type": kind, "amount": round(amount, 2), "is_fraud": fraud, "scenario": note})


# ---- ordinary background activity, busier in the day than at night
for h in range(HOURS):
    busy = 70 if 8 <= h % 24 <= 20 else 20
    for _ in range(rnd.randint(busy - 10, busy + 10)):
        kind = rnd.choices(["PAYMENT", "CASH_OUT", "CASH_IN", "TRANSFER", "DEBIT"], [45, 22, 18, 10, 5])[0]
        frm = rnd.choice(customers)
        if kind == "PAYMENT":
            add(h, frm, rnd.choice(merchants), kind, rnd.lognormvariate(4.0, 0.9))
        elif kind == "TRANSFER":
            add(h, frm, rnd.choice(customers), kind, rnd.lognormvariate(8.5, 1.0))
        elif kind == "CASH_IN":
            add(h, frm, rnd.choice(merchants), kind, rnd.lognormvariate(8.0, 1.0))
        else:
            add(h, frm, rnd.choice(merchants), kind, rnd.lognormvariate(7.5, 1.0))

# ---- fraud 1: account takeover (empty the account, then cash out)
victim, mule = "C900000001", "C900000002"
for d in range(2):  # some normal history first
    add(9 + 24 * d, victim, rnd.choice(merchants), "PAYMENT", 120 + rnd.random() * 80, note="victim normal")
add(30, victim, mule, "TRANSFER", 487_650.00, fraud=1, note="account takeover")
add(30.5, mule, rnd.choice(merchants), "CASH_OUT", 487_650.00, fraud=1, note="account takeover cash-out")

# ---- fraud 2: burst of transfers from one account
burster = "C900000010"
for i in range(7):
    add(40 + i * 0.4, burster, rnd.choice(customers), "TRANSFER", 9_000 + rnd.random() * 6_000, fraud=1, note="burst")

# ---- fraud 3: repeated small transfers to one recipient (structuring)
structurer, collector = "C900000020", "C900000021"
for i in range(6):
    add(12 + i * 3, structurer, collector, "TRANSFER", 1_900 + rnd.random() * 90, fraud=1, note="repeated small transfers")

# ---- fraud 4: chain A -> B -> C -> D
chain = ["C900000030", "C900000031", "C900000032", "C900000033"]
amt = 215_000.0
for i in range(3):
    add(50 + i, chain[i], chain[i + 1], "TRANSFER", amt, fraud=1, note=f"chain hop {i + 1}")
    amt *= 0.95
add(54, chain[3], rnd.choice(merchants), "CASH_OUT", amt, fraud=1, note="chain cash-out")

# ---- legit look-alike 1: payroll (12 employees paid in the same hour, on day 1 and day 3)
employer = "C900000040"
employees = [f"C9000001{i:02d}" for i in range(12)]
for day in (0, 2):
    for e in employees:
        add(10 + 24 * day, employer, e, "TRANSFER", 3_200 + rnd.random() * 900, note="payroll (legit)")

# ---- legit look-alike 2: daily rent-like payment, same amount, same time
tenant, landlord = "C900000050", "C900000051"
for day in range(3):
    add(8 + 24 * day, tenant, landlord, "TRANSFER", 1_450.00, note="daily fixed payment (legit)")

df = pd.DataFrame(rows).sort_values("transaction_time", kind="mergesort").reset_index(drop=True)
df.insert(0, "transaction_id", [f"TX{i:06d}" for i in range(1, len(df) + 1)])
# the `scenario` column is for the presenter only; the upload ignores columns it does not map
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)
print(f"wrote {OUT}  rows={len(df):,}  fraud={int(df['is_fraud'].sum())}  "
      f"span={df['transaction_time'].iloc[0]} .. {df['transaction_time'].iloc[-1]}")
