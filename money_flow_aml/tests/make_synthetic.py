"""Writes a small synthetic dataset in the IBM AML file format, for checking that the
code runs (CPU, a few minutes). Its numbers mean nothing."""
import os
import sys

import numpy as np
import pandas as pd


def main(out_dir, name="HI-Small", n_acc=600, n_days=12, n_txn=30000, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    t0 = pd.Timestamp("2022-09-01")
    banks = rng.integers(1, 40, n_acc); accts = [f"{rng.integers(16**8):08X}" for _ in range(n_acc)]
    rows, pats = [], []

    def txn(t, a, b, amt, fmt="ACH", y=0):
        return [t.strftime("%Y/%m/%d %H:%M"), f"{banks[a]:03d}", accts[a], f"{banks[b]:03d}", accts[b],
                round(amt, 2), "US Dollar", round(amt, 2), "US Dollar", fmt, y]

    for _ in range(n_txn):
        a, b = rng.integers(n_acc, size=2)
        t = t0 + pd.Timedelta(minutes=int(rng.integers(n_days * 1440)))
        rows.append(txn(t, a, b, float(rng.lognormal(6, 1.5)), rng.choice(["ACH", "Cheque", "Credit Card", "Wire"])))
    for k in range(60):                                     # laundering: fan-out and cycles
        t = t0 + pd.Timedelta(minutes=int(rng.integers(n_days * 1440 - 600)))
        if k % 2 == 0:
            a = rng.integers(n_acc); bs = rng.choice(n_acc, 5, replace=False)
            block = [txn(t + pd.Timedelta(minutes=10 * i), a, b, 9000 + i, "Wire", 1) for i, b in enumerate(bs)]
            typ = "FAN-OUT"
        else:
            cyc = rng.choice(n_acc, 4, replace=False)
            block = [txn(t + pd.Timedelta(minutes=30 * i), cyc[i], cyc[(i + 1) % 4], 5000 - i, "Wire", 1) for i in range(4)]
            typ = "CYCLE"
        rows += block
        pats.append(f"BEGIN LAUNDERING ATTEMPT - {typ}:  synthetic")
        pats += [",".join(map(str, r)) for r in block]
        pats.append(f"END LAUNDERING ATTEMPT - {typ}")
        pats.append("")
    cols = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received", "Receiving Currency",
            "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]
    df = pd.DataFrame(rows, columns=cols).sort_values("Timestamp")
    df.to_csv(os.path.join(out_dir, f"{name}_Trans.csv"), index=False)
    open(os.path.join(out_dir, f"{name}_Patterns.txt"), "w").write("\n".join(pats) + "\n")
    print(f"wrote {len(df)} transactions ({int(df['Is Laundering'].sum())} laundering) to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/aml_synth")
