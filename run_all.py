"""Regenerate the two submission files from the fixed model.

    python run_all.py

Writes summary_table.csv and WOA_level_A_all_runs.csv with the exact column set
required by the project settings: group, method, level, season, run, seed,
best_cost, EPT, FEs_used, FEs_to_99.9, time_s, soc_violations,
peak_grid_import_kW, convergence_curve.
"""
import numpy as np
import pandas as pd

import model as M
from woa import woa

GROUP = 6
METHOD = "WOA"
LEVEL = "A"
RUNS = 30
POP = 20
MAX_ITER = 100
MAX_FE = 2000


def fe_to_tolerance(conv, fe_hist, tol=1e-3):
    """Fitness evaluations needed to reach 99.9 % of the final best value."""
    best = conv[-1]
    target = best + abs(best) * tol
    for i, v in enumerate(conv):
        if v <= target:
            return int(fe_hist[i])
    return int(fe_hist[-1])


def main():
    rows = []
    summary = []
    for season in M.SEASONS:
        S = M.Season(season)
        f = lambda e: M.simulate(S, e)
        costs, epts, times, fes, fe99 = [], [], [], [], []
        for run in range(1, RUNS + 1):
            xb, fb, fe, conv, feh, elapsed = woa(
                f, S.lo, S.hi, seed=run, pop=POP, max_iter=MAX_ITER, max_fe=MAX_FE
            )
            d = M.simulate(S, xb, detail=True)
            rows.append(dict(
                group=GROUP, method=METHOD, level=LEVEL,
                season=season.capitalize(), run=run, seed=run,
                best_cost=round(float(fb), 4), EPT=round(float(xb), 4),
                FEs_used=int(fe), **{"FEs_to_99.9": fe_to_tolerance(conv, feh)},
                time_s=round(float(elapsed), 5),
                soc_violations=int(d["soc_viol"] > 1e-9),
                peak_grid_import_kW=round(float(d["peak_import_max"]), 4),
                convergence_curve=";".join(f"{v:.4f}" for v in conv),
            ))
            costs.append(float(fb)); epts.append(float(xb))
            times.append(float(elapsed)); fes.append(int(fe))
            fe99.append(fe_to_tolerance(conv, feh))

        costs = np.array(costs); epts = np.array(epts)
        best = costs.min()
        # reference solution: exhaustive scan of the fixed model over the EPT range
        grid = np.linspace(S.lo, S.hi, 4001)
        fscan = np.array([M.simulate(S, e) for e in grid])
        ref_cost = float(fscan.min())
        ref_ept = float(grid[int(fscan.argmin())])
        summary.append(dict(
            season=season.capitalize(),
            best=round(float(best), 4),
            mean=float(costs.mean()),
            worst=float(costs.max()),
            std=float(costs.std()),
            EPT_best=round(float(epts[costs.argmin()]), 4),
            ref_cost=ref_cost,
            ref_EPT=round(ref_ept, 4),
            success_rate_pct=float((costs <= best * 1.001).mean() * 100.0),
            mean_FEs_to_99_9=float(np.mean(fe99)),
            max_FEs_to_99_9=int(np.max(fe99)),
            mean_time_s=float(np.mean(times)),
            mean_FEs_used=float(np.mean(fes)),
            soc_viol_runs=int(sum(r["soc_violations"] for r in rows
                                  if r["season"] == season.capitalize())),
            peak_import_max=round(float(M.simulate(S, epts[costs.argmin()], True)["peak_import_max"]), 4),
        ))

    runs = pd.DataFrame(rows)
    runs.to_csv("WOA_level_A_all_runs.csv", index=False)
    pd.DataFrame(summary).to_csv("summary_table.csv", index=False)
    print(f"wrote WOA_level_A_all_runs.csv ({len(runs)} rows) and summary_table.csv")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
