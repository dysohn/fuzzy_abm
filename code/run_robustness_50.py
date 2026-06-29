#!/usr/bin/env python3
"""Run the final 50-replication robustness test for the Fuzzy Groupthink ABM.

Outputs are written next to this script:
- raw.csv
- paired_deltas.csv
- summary.csv
- qualitative.csv

Design:
9 default/perturbed scenarios × 4 network types × 2 connectivity levels
× 2 influencer conditions × 50 stochastic replications = 7,200 runs.
"""

from pathlib import Path
import multiprocessing as mp
import sys

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fuzzy_criteria_sim import RunConfig, simulate_one  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent

SCENARIOS = [
    ("default", {}),
    ("alpha_low_0.5", {"alpha_dd": 0.5}),
    ("alpha_high_1.5", {"alpha_dd": 1.5}),
    ("beta_low_0.5", {"beta_var": 0.5}),
    ("beta_high_1.5", {"beta_var": 1.5}),
    ("lambda_low_0.15", {"d_smooth": 0.15}),
    ("lambda_high_0.60", {"d_smooth": 0.60}),
    ("inf_ratio_high_0.02", {"influencer_ratio": 0.02}),
    ("inf_width_less_rigid_0.10", {"inf_w": 0.10}),
]

NETS = ["BA", "CP", "RGG", "DCSBM"]
KS = [8, 48]
REPS = range(50)
CONDS = ["Control", "Mono"]
BASE_SEED = 67890


def run(job):
    scenario, params, net, k, rep, cond = job
    cfg = RunConfig(N=1000, T=1000, x=0.55, **params)
    try:
        summary, _ = simulate_one(net, k, rep, cond, BASE_SEED, cfg, timeseries_stride=1000)
        summary["scenario"] = scenario
        return summary
    except Exception as e:
        return {
            "scenario": scenario,
            "net_type": net,
            "avg_k_target": k,
            "rep": rep,
            "inf_mode": cond,
            "error": f"{type(e).__name__}: {e}",
        }


def main():
    jobs = [
        (scenario, params, net, k, rep, cond)
        for scenario, params in SCENARIOS
        for net in NETS
        for k in KS
        for rep in REPS
        for cond in CONDS
    ]
    print("jobs", len(jobs))

    rows = []
    with mp.Pool(processes=max(1, mp.cpu_count() - 1)) as pool:
        for row in tqdm(pool.imap_unordered(run, jobs, chunksize=4), total=len(jobs)):
            rows.append(row)

    df = pd.DataFrame(rows)
    raw_path = OUT_DIR / "raw.csv"
    df.to_csv(raw_path, index=False)

    ok = df[df["error"].isna()].copy() if "error" in df.columns else df.copy()
    ok["w_norm"] = ((ok["mean_w_final"] - 0.03) / (0.60 - 0.03)).clip(0, 1)
    ok["GI"] = (
        ((1 - ok["H_m_final_norm"]) ** 2 + (1 - ok["H_w_final_norm"]) ** 2 + (1 - ok["w_norm"]) ** 2) ** 0.5
    ) / (3 ** 0.5)

    wide = ok.pivot_table(
        index=["scenario", "net_type", "avg_k_target", "rep"],
        columns="inf_mode",
        values=["H_m_final_norm", "H_w_final_norm", "GI"],
    ).reset_index()
    wide.columns = ["_".join([str(x) for x in col if str(x) != ""]) for col in wide.columns]
    wide["dHm"] = wide["H_m_final_norm_Mono"] - wide["H_m_final_norm_Control"]
    wide["dHw"] = wide["H_w_final_norm_Mono"] - wide["H_w_final_norm_Control"]
    wide["dGI"] = wide["GI_Mono"] - wide["GI_Control"]
    wide.to_csv(OUT_DIR / "paired_deltas.csv", index=False)

    summary = wide.groupby(["scenario", "net_type", "avg_k_target"], as_index=False).agg(
        dHm=("dHm", "mean"),
        dHw=("dHw", "mean"),
        dGI=("dGI", "mean"),
        dGI_sd=("dGI", "std"),
        n=("dGI", "count"),
    )
    summary.to_csv(OUT_DIR / "summary.csv", index=False)

    qualitative = summary.pivot_table(index=["scenario", "net_type"], columns="avg_k_target", values="dGI").reset_index()
    qualitative.columns = ["scenario", "net_type", "dGI_k8", "dGI_k48"]
    qualitative["high_minus_low"] = qualitative["dGI_k48"] - qualitative["dGI_k8"]
    qualitative.to_csv(OUT_DIR / "qualitative.csv", index=False)

    errors = int(df["error"].notna().sum()) if "error" in df.columns else 0
    print("saved", OUT_DIR, "errors", errors)
    print("raw_path", raw_path)
    print("paired_path", OUT_DIR / "paired_deltas.csv")
    print("summary_path", OUT_DIR / "summary.csv")
    print("qualitative_path", OUT_DIR / "qualitative.csv")


if __name__ == "__main__":
    main()
