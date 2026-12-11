# Team 6 – WOA Energy Management Dashboard

Streamlit dashboard for the AC/DC hybrid microgrid EMS project (Level A).
The single decision variable is EPT, the electricity price threshold of the
RBDR strategy; the optimizer is WOA, 20 agents, 100 iterations, 2000 fitness
evaluations, 30 independent runs per season.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | the dashboard (Streamlit entry point) |
| `model.py` | the fixed RBDR + EPT fitness model (24 h, 1 h step) |
| `data.json` | the four seasonal tariff / load / PV profiles |
| `woa.py` | the WOA implementation |
| `run_all.py` | regenerates both submission CSVs from `model.py` and `woa.py` |
| `summary_table.csv` | per-season summary used by the dashboard |
| `WOA_level_A_all_runs.csv` | the 120 runs with the required column set |

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce the submission files

```
python run_all.py
```

This rewrites `summary_table.csv` and `WOA_level_A_all_runs.csv` with the exact
column set required by the project settings: group, method, level, season, run,
seed, best_cost, EPT, FEs_used, FEs_to_99.9, time_s, soc_violations,
peak_grid_import_kW, convergence_curve.

## What the dashboard shows

* overview KPIs for the selected season,
* the objective ECC(EPT) as a step function, with the optimal EPT band marked,
* WOA convergence for the 30 independent runs,
* the EPT spread of the 30 runs against the constant best cost,
* battery and grid operation computed live from `model.py`,
* the comparison with the research paper and with the reference scan.
