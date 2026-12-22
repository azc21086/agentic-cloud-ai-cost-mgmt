"""Compare the v1 usage-only detector with the v2 multi-driver one on labeled synthetic data (docs/DRIVERS.md).

    python scripts/compare_drivers.py --first-seed 100 --seeds 30
"""
import argparse
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gcsi import synth_drivers as sd  # noqa: E402
from gcsi.anomaly import attach_evidence, build_incidents, residual_detector  # noqa: E402
from gcsi.config import PolicyConfig  # noqa: E402
from gcsi.drivers import driver_detector, driver_incidents, match_drivers  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=30)
    a = ap.parse_args()
    pol, rows = PolicyConfig(), []
    f = Path(tempfile.mkdtemp()) / "drivers.csv"
    for noise in sd.NOISE:
        n, flagged, unexplained, other = Counter(), Counter(), Counter(), Counter()
        for seed in range(a.first_seed, a.first_seed + a.seeds):
            panel, drv, ev = sd.generate(noise, seed)
            drv.to_csv(f, index=False)
            d1 = residual_detector(panel.merge(drv[["date", "product", "usage"]], on=["date", "product"]))
            table = match_drivers(panel, [f])
            found = {"usage_only": attach_evidence(build_incidents(d1, "residual"), d1, pol),
                     "multi_driver": driver_incidents(driver_detector(panel, table), table.names, pol, drops=True)}
            n.update(ev.kind)
            for m, incs in found.items():
                used = set()
                for e in ev.itertuples():
                    hit = [i for i in incs if i.entity == e.entity and pd.Timestamp(i.detect) >= e.start and pd.Timestamp(i.start) <= e.end]
                    used |= {id(i) for i in hit}
                    if hit:
                        flagged[m, e.kind] += 1
                        unexplained[m, e.kind] += (hit[0].evidence["usage_explained_share"] or 0) < 0.6
                other.update((m, "fall" if i.detector == "driver_low" else "rise") for i in incs if id(i) not in used)
        for kind in (*sd.WASTE, "unexplained_fall", *sd.BENIGN):
            rows.append({"noise": noise, "event": kind, "events": n[kind]} | {f"{m}_{w}": c[m, kind] for m in ("usage_only", "multi_driver")
                                                                             for w, c in (("flagged", flagged), ("unexplained", unexplained))})
        print(f"{noise}: flags with no event behind them:", {" ".join(k): v for k, v in sorted(other.items())})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    print("\nAll noise levels\n" + t.drop(columns="noise").groupby("event", sort=False).sum().to_string())


if __name__ == "__main__":
    main()
