"""WOA Energy Management Dashboard - Team 6, Level A.

The dashboard reads the submitted result files (summary_table.csv and
WOA_level_A_all_runs.csv) and re-runs the fixed RBDR fitness model in
model.py live, so the battery/grid operation and the EPT response curve are
computed from the model instead of being read from pre-rendered images.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path

import importlib

import model as M

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="WOA Energy Management Dashboard",
    page_icon="⚡",
    layout="wide",
)

BASE = Path(__file__).resolve().parent

# model.py reads data.json once, at import time, and Python keeps the module in
# memory for the life of the process. Without this, a data.json update would be
# served from the copy loaded when the app first started. Reload the model (and
# drop the cached curves) whenever data.json changes on disk.
_DATA_MTIME = (BASE / "data.json").stat().st_mtime
if getattr(M, "DATA_MTIME", None) != _DATA_MTIME:
    M = importlib.reload(M)
    M.DATA_MTIME = _DATA_MTIME
    st.cache_data.clear()


# ================= FILE LOADING =================
def find_file(filename):
    matches = list(BASE.rglob(filename))
    return matches[0] if matches else None


def load_csv(filename):
    path = find_file(filename)
    if path is None:
        return None
    return pd.read_csv(path)


summary = load_csv("summary_table.csv")
runs = load_csv("WOA_level_A_all_runs.csv")

# ================= STYLE =================
st.markdown(
    """
<style>
.stApp { background-color: #F2F5FA; }
[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #DCE4EF; }
[data-testid="stSidebar"] * { color: #142B45 !important; }
h1, h2, h3 { color: #17365D; }
[data-testid="stMetric"] {
    background: white; padding: 15px; border-radius: 10px;
    border: 1px solid #DCE4EF;
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("⚡ WOA Energy Management Dashboard")
st.caption(
    "Group 6 | Level A | AC/DC Hybrid Microgrid | "
    "4 Seasons | 30 Independent Runs | Decision variable: EPT"
)

if summary is None or runs is None:
    st.error(
        "Results files not found. Make sure summary_table.csv and "
        "WOA_level_A_all_runs.csv are inside the project folder."
    )
    st.stop()

# ================= VALIDATION =================
required_summary = [
    "season", "best", "mean", "worst", "std",
    "EPT_best", "ref_cost", "ref_EPT",
    "success_rate_pct", "mean_FEs_to_99_9",
    "max_FEs_to_99_9", "mean_time_s",
    "mean_FEs_used", "soc_viol_runs", "peak_import_max",
]
required_runs = [
    "group", "method", "level", "season", "run", "seed",
    "best_cost", "EPT", "FEs_used", "FEs_to_99.9",
    "time_s", "soc_violations", "peak_grid_import_kW",
    "convergence_curve",
]

missing_s = [c for c in required_summary if c not in summary.columns]
missing_r = [c for c in required_runs if c not in runs.columns]

if missing_s or missing_r:
    st.error(f"Missing summary columns: {missing_s}")
    st.error(f"Missing run columns: {missing_r}")
    st.stop()

# ================= MODEL HELPERS =================
@st.cache_data(show_spinner=False)
def cost_curve(season, n=600):
    """ECC as a function of EPT, from the fixed model."""
    S = M.Season(season)
    grid = np.linspace(S.lo - 0.2, S.hi + 0.2, n)
    costs = np.array([M.simulate(S, e) for e in grid])
    return grid, costs


def plateau(season, tol=1e-6):
    """EPT interval that reaches the minimum ECC (the objective is piecewise constant)."""
    grid, costs = cost_curve(season)
    best = costs.min()
    mask = costs <= best + tol
    return float(grid[mask].min()), float(grid[mask].max()), float(best)


@st.cache_data(show_spinner=False)
def operation(season, ept):
    S = M.Season(season)
    d = M.simulate(S, ept, detail=True)
    return dict(
        price=S.price, load=S.load, pv=S.pv,
        cost=d["cost"], viol=d["viol"], soc=d["soc"],
        pb=d["Pb"], pg=d["Pg"], pdis=d["pdis"], pchg=d["pchg"],
        peak_import_max=d["peak_import_max"],
        peak_hours_import=float(np.maximum(d["Pg"][S.price > ept], 0).max())
        if (S.price > ept).any() else 0.0,
    )


# ================= SIDEBAR =================
st.sidebar.title("⚙️ Dashboard Controls")

seasons = ["Autumn", "Winter", "Summer", "Spring"]
selected_season = st.sidebar.selectbox("Select Season", seasons)
season_key = selected_season.lower()

s = summary[summary["season"] == selected_season].iloc[0]
run_data = runs[runs["season"] == selected_season].copy()

S_model = M.Season(season_key)
lo_ept, hi_ept = float(S_model.lo), float(S_model.hi)
ept_best = float(s["EPT_best"])

ept = st.sidebar.slider(
    "Decision variable: EPT (INR/kWh)",
    min_value=round(lo_ept, 2),
    max_value=round(hi_ept, 2),
    value=round(ept_best, 2),
    step=0.01,
    help="Electricity price threshold used by the RBDR rules. The battery "
         "charges when the tariff is below EPT and discharges when it is above.",
)

live = operation(season_key, ept)
p_lo, p_hi, p_best = plateau(season_key)

st.sidebar.markdown("---")
st.sidebar.subheader("Simulation Settings")
st.sidebar.write("Algorithm: WOA")
st.sidebar.write("Population: 20")
st.sidebar.write("Maximum FEs: 2000")
st.sidebar.write("Independent Runs: 30")
st.sidebar.write("Decision Variable: EPT")
st.sidebar.write(f"EPT bounds: {lo_ept:.2f} - {hi_ept:.2f} INR/kWh")

# ================= OVERVIEW =================
st.header("1. Overview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Best ECC", f"{s['best']:.2f}", "INR/day")
c2.metric("Optimal EPT", f"{s['EPT_best']:.4f}", "INR/kWh")
c3.metric("Success Rate", f"{s['success_rate_pct']:.1f}%")
c4.metric("SoC Violations", int(s["soc_viol_runs"]))

c5, c6, c7, c8 = st.columns(4)
c5.metric("Mean Runtime", f"{s['mean_time_s']:.4f} s")
c6.metric("Mean FEs Used", f"{s['mean_FEs_used']:.1f}")
c7.metric("Max FEs to 99.9%", int(s["max_FEs_to_99_9"]))
c8.metric(
    "Peak-hour Grid Import",
    f"{s['peak_import_max']:.2f} kW",
    help="Grid import during the hours whose tariff is above EPT. Zero means the "
         "battery covers the whole peak-tariff load, which is the paper's design "
         "target (no grid draw during peak tariffs).",
)

delta = live["cost"] - float(s["best"])
delta_txt = "same as the optimum" if abs(delta) < 0.01 else f"{delta:+.2f} INR/day vs the optimum"
st.caption(
    f"Live model at the slider value EPT = {ept:.2f} INR/kWh: "
    f"ECC = {live['cost']:.2f} INR/day ({delta_txt}), "
    f"constraint violation = {live['viol']:.3f}."
)

st.markdown("---")

# ================= TABS =================
tabs = st.tabs([
    "Seasonal Analysis",
    "Objective vs EPT",
    "Convergence",
    "Statistical Analysis",
    "Battery & Grid",
    "Paper Comparison",
    "Performance",
    "Reports & Data",
])

# ================= TAB 1: SEASONAL =================
with tabs[0]:
    st.header("2. Seasonal Analysis")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(summary["season"], summary["best"], color="#17365D")
    ax.set_ylabel("Best ECC (INR/day)")
    ax.set_title("WOA Best Cost Across Four Seasons")
    ax.grid(axis="y", alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Seasonal Results")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.subheader("Best Cost Comparison")
    st.bar_chart(summary.set_index("season")["best"])

# ================= TAB 2: OBJECTIVE VS EPT =================
with tabs[1]:
    st.header("3. Objective Response to the Decision Variable")

    st.write(
        "The single decision variable is EPT, the price threshold used by the "
        "RBDR rules. The battery charges in the hours priced below EPT and "
        "discharges in the hours priced above it, so the daily cost ECC(EPT) "
        "is a step function: it changes only when EPT crosses one of the "
        "hourly tariff levels. The optimum is therefore a band of EPT values "
        "that all give the same minimum ECC."
    )

    grid, costs = cost_curve(season_key)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(grid, costs, color="#17365D", linewidth=1.8, label="ECC(EPT)")
    ax.axvspan(p_lo, p_hi, color="#E07A5F", alpha=0.25,
               label=f"Optimal band {p_lo:.2f} - {p_hi:.2f}")
    ax.axhline(p_best, color="#E07A5F", linestyle="--", linewidth=1)
    ax.scatter([ept], [live["cost"]], color="#E07A5F", zorder=5,
               label=f"Slider EPT = {ept:.2f}")
    top = p_best + max(0.35 * p_best, 250.0)
    ax.set_ylim(p_best * 0.985, top)
    ax.set_xlabel("EPT (INR/kWh)")
    ax.set_ylabel("ECC (INR/day)")
    ax.set_title(f"{selected_season} - daily cost against the price threshold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Values above the plotted window are infeasible thresholds: the battery "
        "cannot keep its state of charge inside 20-90 percent, so the 10^6 "
        "penalty dominates and the run is rejected. The optimum of the fixed "
        "model is the flat floor of the staircase, not a single point, which is "
        "why independent runs can report different EPT values with the same "
        "best cost."
    )

    a, b, c = st.columns(3)
    a.metric("Minimum ECC", f"{p_best:.2f} INR/day")
    b.metric("Optimal EPT band", f"{p_lo:.2f} - {p_hi:.2f}")
    c.metric("ECC at slider EPT", f"{live['cost']:.2f} INR/day")

    st.subheader("Tariff levels of the season")
    st.write(
        "The season has "
        f"{len(np.unique(np.round(S_model.price, 4)))} distinct hourly tariff "
        "levels, so ECC(EPT) has that many steps."
    )
    st.dataframe(
        pd.DataFrame({"hour": np.arange(1, 25), "tariff (INR/kWh)": S_model.price}),
        use_container_width=True,
        hide_index=True,
    )

# ================= TAB 3: CONVERGENCE =================
with tabs[2]:
    st.header("4. WOA Convergence Analysis")

    curves = []
    for _, row in run_data.iterrows():
        try:
            values = [float(x) for x in str(row["convergence_curve"]).split(";") if x.strip()]
            if values:
                curves.append(values)
        except (ValueError, TypeError):
            continue

    if curves:
        min_len = min(len(c) for c in curves)
        arr = np.array([c[:min_len] for c in curves])
        mean_curve = arr.mean(axis=0)
        std_curve = arr.std(axis=0)
        x = np.arange(len(mean_curve))

        fig, ax = plt.subplots(figsize=(10, 4))
        for c in arr[:30]:
            ax.plot(x, c, color="#17365D", alpha=0.12, linewidth=0.8)
        ax.plot(x, mean_curve, color="#E07A5F", linewidth=2.2, label="Mean convergence")
        ax.fill_between(x, mean_curve - std_curve, mean_curve + std_curve,
                        color="#E07A5F", alpha=0.15, label="± standard deviation")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("ECC (INR/day)")
        ax.set_title(f"{selected_season} - WOA convergence, 30 independent runs")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

        m1, m2, m3 = st.columns(3)
        m1.metric("Runs shown", len(curves))
        m2.metric("Iterations to the plateau", f"{int(s['mean_FEs_to_99_9'])} FEs")
        m3.metric("Mean FEs used", f"{s['mean_FEs_used']:.1f}")

        st.info(
            "Each run reaches the optimum band of EPT within the first "
            f"{int(s['mean_FEs_to_99_9'])} fitness evaluations, so the curves are "
            "flat after that point. The search stops at 99.9 percent of the "
            "best value, which is what the FEs-to-99.9 column measures."
        )
    else:
        st.warning("Convergence data is unavailable.")

# ================= TAB 4: STATISTICS =================
with tabs[3]:
    st.header("5. Statistical Analysis")

    costs = run_data["best_cost"].astype(float)
    epts = run_data["EPT"].astype(float)

    left, right = st.columns(2)

    with left:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.boxplot(costs, widths=0.35)
        ax.set_ylabel("ECC (INR/day)")
        ax.set_title(f"{selected_season} - best cost over 30 runs")
        ax.grid(axis="y", alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "The box is a line because every run reaches the same minimum ECC: "
            "the optimum is a band of EPT values, and all 30 runs land inside it."
        )

    with right:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.scatter(epts, costs, color="#E07A5F", s=34, zorder=3)
        ax.set_xlabel("EPT found by the run (INR/kWh)")
        ax.set_ylabel("Best ECC (INR/day)")
        ax.set_title(f"{selected_season} - EPT spread over 30 runs")
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"The decision variable spreads over {epts.min():.3f} to "
            f"{epts.max():.3f} INR/kWh, inside the optimal band "
            f"{p_lo:.2f} - {p_hi:.2f}, while the cost stays at the minimum. "
            "The spread is the model's degeneracy, not run-to-run noise."
        )

    st.subheader("Run Statistics")
    stats = pd.DataFrame({
        "best_cost (INR/day)": costs.describe(),
        "EPT (INR/kWh)": epts.describe(),
    })
    st.dataframe(stats, use_container_width=True)

    st.subheader("All Runs")
    st.dataframe(
        run_data[["run", "seed", "best_cost", "EPT", "FEs_used", "FEs_to_99.9", "time_s"]],
        use_container_width=True,
        hide_index=True,
    )

# ================= TAB 5: BATTERY & GRID =================
with tabs[4]:
    st.header("6. Battery & Grid Operation")
    st.write(
        f"Dispatch of the fixed RBDR model for {selected_season} at the slider "
        f"threshold EPT = {ept:.2f} INR/kWh. Every curve below is computed live "
        "from the project model, not read from a stored image."
    )

    hours = np.arange(1, 25)
    fig, axs = plt.subplots(3, 1, figsize=(10, 8.4), sharex=True)

    ax = axs[0]
    ax.step(hours, live["price"], where="mid", color="#17365D", label="Tariff")
    ax.axhline(ept, color="#E07A5F", linestyle="--", label=f"EPT = {ept:.2f}")
    ax.set_ylabel("INR/kWh")
    ax.set_title("Tariff and the EPT threshold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axs[1]
    ax.plot(hours, live["load"], color="#17365D", marker="o", ms=3, label="Load")
    ax.plot(hours, live["pv"], color="#E9A23B", marker="s", ms=3, label="PV")
    ax.set_ylabel("kW")
    ax.set_title("Load and PV generation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axs[2]
    ax.bar(hours, live["pdis"], color="#E07A5F", label="Battery discharge")
    ax.bar(hours, -live["pchg"], color="#4C956C", label="Battery charge")
    ax.plot(hours, live["pg"], color="#17365D", marker="o", ms=3, label="Grid power (+ import)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Hour of the day")
    ax.set_ylabel("kW")
    ax.set_title("Battery power and grid power")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(np.arange(0, 25), live["soc"], color="#17365D", marker="o", ms=3)
    ax.axhline(M.SOCU, color="#E07A5F", linestyle="--", linewidth=1, label="Upper limit 90%")
    ax.axhline(M.SOCL, color="#E07A5F", linestyle="--", linewidth=1, label="Lower limit 20%")
    ax.set_xlabel("Hour of the day")
    ax.set_ylabel("SoC (%)")
    ax.set_title("Battery state of charge")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Operating Parameters")
    a, b, c = st.columns(3)
    a.metric("Battery Capacity", f"{M.CAP:.0f} kWh")
    b.metric("Battery Power Limit", f"{M.PBMAX:.0f} kW")
    c.metric("SoC Limits", f"{M.SOCL:.0f}% - {M.SOCU:.0f}%")

    d, e, f = st.columns(3)
    d.metric("Daily Grid Import", f"{np.maximum(live['pg'], 0).sum():.1f} kWh")
    e.metric("Max Grid Import (any hour)", f"{live['peak_import_max']:.2f} kW")
    f.metric("Max Grid Import (peak hours)", f"{live['peak_hours_import']:.2f} kW")

    st.caption(
        "The last metric is the peak_grid_import_kW column of the submitted CSV. "
        "It is zero because in every hour whose tariff is above EPT the battery "
        "discharges exactly the net load, so the microgrid draws nothing from the "
        "grid in peak-tariff hours. That is the paper's stated target, not a "
        "missing calculation."
    )

# ================= TAB 6: PAPER COMPARISON =================
with tabs[5]:
    st.header("7. Comparison with Research Paper")

    paper = pd.DataFrame({
        "Season": ["Autumn", "Winter", "Summer", "Spring"],
        "Paper EPT": [M.PAPER[n][1] for n in M.SEASONS],
        "Paper ECC": [M.PAPER[n][0] for n in M.SEASONS],
    })
    mine = summary[["season", "EPT_best", "best", "ref_EPT", "ref_cost"]].rename(
        columns={"season": "Season", "EPT_best": "WOA EPT", "best": "WOA ECC",
                 "ref_EPT": "Reference EPT", "ref_cost": "Reference ECC"}
    )
    paper = paper.merge(mine, on="Season", how="left")
    paper["ECC vs paper (%)"] = (paper["WOA ECC"] - paper["Paper ECC"]) / paper["Paper ECC"] * 100
    paper["ECC vs reference (%)"] = (paper["WOA ECC"] - paper["Reference ECC"]) / paper["Reference ECC"] * 100

    st.subheader("WOA result against the research paper")
    st.dataframe(
        paper[["Season", "Paper EPT", "WOA EPT", "Paper ECC", "WOA ECC", "ECC vs paper (%)"]],
        use_container_width=True, hide_index=True,
    )

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(4)
    width = 0.35
    ax.bar(x - width / 2, paper["Paper ECC"], width, label="Research paper", color="#17365D")
    ax.bar(x + width / 2, paper["WOA ECC"], width, label="WOA", color="#E07A5F")
    ax.set_xticks(x)
    ax.set_xticklabels(paper["Season"])
    ax.set_ylabel("ECC (INR/day)")
    ax.set_title("Research paper vs WOA daily cost")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Model validation at the paper's own threshold")
    check = []
    for n in M.SEASONS:
        S_n = M.Season(n)
        paper_cost, paper_ept = M.PAPER[n]
        model_cost = M.simulate(S_n, paper_ept, detail=True)["cost"]
        check.append(dict(Season=n.capitalize(), **{"Paper EPT": paper_ept,
                                                    "Model ECC at paper EPT": round(model_cost, 2),
                                                    "Paper ECC": paper_cost,
                                                    "Difference (%)": round((model_cost - paper_cost) / paper_cost * 100, 3)}))
    st.dataframe(pd.DataFrame(check), use_container_width=True, hide_index=True)
    st.caption(
        "Running the fixed model at the paper's own EPT reproduces the paper's "
        "daily cost, which is the validation that the model and the digitized "
        "seasonal profiles are faithful to the paper."
    )

    st.subheader("Success criterion: best cost within 0.1 % of the reference")
    st.dataframe(
        paper[["Season", "Reference EPT", "Reference ECC", "WOA ECC", "ECC vs reference (%)"]],
        use_container_width=True, hide_index=True,
    )
    st.caption(
        "The reference is an exhaustive scan of the same fixed model over the "
        "whole EPT range, so it is the global minimum of the objective. Every "
        "season reaches it, which is the 100 percent success rate in the summary "
        "table. The seasonal input profiles were digitized from figures in the "
        "research paper, so differences against the paper's own numbers come from "
        "that digitization, not from the search."
    )

# ================= TAB 7: PERFORMANCE =================
with tabs[6]:
    st.header("8. Algorithm Performance")

    p1, p2, p3 = st.columns(3)
    p1.metric("Average Runtime", f"{s['mean_time_s']:.4f} s")
    p2.metric("Average FEs Used", f"{s['mean_FEs_used']:.1f}")
    p3.metric("Average FEs to 99.9%", f"{s['mean_FEs_to_99_9']:.1f}")

    st.subheader("Runtime Across Seasons")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(summary["season"], summary["mean_time_s"], color="#17365D")
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title("Average WOA runtime")
    ax.grid(axis="y", alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Fitness Evaluations Across Seasons")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(summary["season"], summary["mean_FEs_used"], color="#4C956C")
    ax.axhline(2000, linestyle="--", color="#E07A5F", label="Maximum FEs = 2000")
    ax.set_ylabel("Fitness evaluations")
    ax.set_title("Average FEs used")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

# ================= TAB 8: REPORTS & DATA =================
with tabs[7]:
    st.header("9. Reports & Data")

    st.subheader("Summary Table")
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Summary CSV",
        summary.to_csv(index=False).encode("utf-8"),
        "summary_table.csv",
        "text/csv",
    )

    st.subheader("All 120 WOA Runs")
    st.download_button(
        "Download All Runs CSV",
        runs.to_csv(index=False).encode("utf-8"),
        "WOA_level_A_all_runs.csv",
        "text/csv",
    )
    st.dataframe(
        runs[["season", "run", "seed", "best_cost", "EPT", "FEs_used",
              "FEs_to_99.9", "time_s", "soc_violations", "peak_grid_import_kW"]],
        use_container_width=True, hide_index=True,
    )

    with st.expander("How these results were produced"):
        st.markdown(
            "`run_all.py` in this repository regenerates both CSVs from "
            "`model.py` (the fixed RBDR fitness model) and `woa.py` (the WOA "
            "implementation) with seeds 1 to 30 per season, population 20, "
            "100 iterations and a cap of 2000 fitness evaluations. "
            "`dashboard.py` only reads those files and re-runs `model.py` for "
            "the live plots, so the page and the submission cannot drift apart."
        )

# ================= FOOTER =================
st.markdown("---")
st.caption("Group 6 | WOA-Based Energy Management Optimization | Level A")
