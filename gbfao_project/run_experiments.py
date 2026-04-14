"""
=============================================================
 run_experiments.py  –  GBFAO Full Experimental Suite
 ─────────────────────────────────────────────────────────
 HOW TO RUN
 ──────────
 Full assignment run  (30–90 min):
   python run_experiments.py

 Quick test  (2–3 min, verifies pipeline):
   python run_experiments.py --quick

 Custom subset:
   python run_experiments.py --funcs 1,2,3,4,5,6,7,8,9,10

 SETTINGS
   MAX_FES = 60,000 | RUNS = 50 | DIM = 30
   Algorithms: GBFAO-v4/v3/v2/v1 + ARO + PSO+GWO+WOA+DE+SMA+HHO+AO
=============================================================
"""

import argparse, os, time
import numpy as np
import pandas as pd

from benchmark_suites      import AVAILABLE_SUITES, get_suite
from competitors          import COMPETITORS
from gbfao_v1             import GBFAO_v1
from gbfao_v2             import GBFAO_v2
from gbfao_v3             import GBFAO_v3
from gbfao_v4             import GBFAO_v4
from engineering_problems import ENGINEERING_PROBLEMS, run_engineering
from statistical_test     import full_wilcoxon_table, print_wilcoxon_summary
from plot_convergence     import (plot_convergence, plot_boxplots,
                                  plot_rank_heatmap, plot_engineering,
                                  plot_version_comparison)

os.makedirs("results", exist_ok=True)

ALL_ALGORITHMS = {
    "GBFAO-v4" : GBFAO_v4,
    "GBFAO-v3" : GBFAO_v3,
    "GBFAO-v2" : GBFAO_v2,
    "GBFAO-v1" : GBFAO_v1,
    **COMPETITORS,          # ARO, PSO, GWO, WOA, DE, SMA, HHO, AO
}

WILCOXON_AGAINST = [a for a in ALL_ALGORITHMS
                    if a not in ("GBFAO-v4","GBFAO-v3","GBFAO-v2","GBFAO-v1")]

def single_run(algo_func, func, lb, ub, dim, max_fes):
    best_fit, _, curve = algo_func(func, lb, ub, dim, max_fes=max_fes)
    return float(best_fit), curve

def run_benchmark(functions, func_names, bounds,
                  max_fes=60_000, runs=50, dim=30, func_ids=None, verbose=True):
    lb, ub = bounds
    if func_ids is None:
        func_ids = list(range(1, len(functions)+1))
    func_subset = [(func_names[i-1], functions[i-1]) for i in func_ids]
    algo_names  = list(ALL_ALGORITHMS.keys())
    results     = {a: {} for a in algo_names}
    med_curves  = {a: {} for a in algo_names}
    total = len(algo_names)*len(func_subset)*runs
    done  = 0; t0 = time.time()

    for fname, func in func_subset:
        for aname, afunc in ALL_ALGORITHMS.items():
            fits, curves = [], []
            for _ in range(runs):
                f, c = single_run(afunc, func, lb, ub, dim, max_fes)
                fits.append(f); curves.append(c)
                done += 1
            arr = np.array(fits)
            results[aname][fname] = arr
            ml  = min(len(c) for c in curves)
            med_curves[aname][fname] = list(np.median(
                [c[:ml] for c in curves], axis=0))
            if verbose:
                ela = time.time()-t0
                eta = ela/done*(total-done) if done<total else 0
                print(f"  {aname:12s}|{fname:4s}| "
                      f"mean={np.mean(arr):.4e} std={np.std(arr):.4e} "
                      f"[{done}/{total} ETA {eta/60:.1f}min]")
    return results, med_curves

def build_mean_std_rank_table(results, func_names,
                               save_path="results/results_table.csv"):
    algo_names = list(results.keys())
    rows = []
    for fname in func_names:
        means = {a: float(np.mean(results[a].get(fname,[np.nan]))) for a in algo_names}
        stds  = {a: float(np.std(results[a].get(fname,[np.nan])))  for a in algo_names}
        order = sorted(means, key=lambda a: means[a])
        ranks = {a: order.index(a)+1 for a in algo_names}
        for a in algo_names:
            rows.append({"Function":fname,"Algorithm":a,
                         "Mean":means[a],"Std":stds[a],"Rank":ranks[a]})
    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(f"\n[+] Results table -> {save_path}")
    pivot = df.pivot_table(index="Algorithm",columns="Function",
                           values="Rank",aggfunc="mean")
    pivot["Avg Rank"] = pivot.mean(axis=1)
    print(pivot[["Avg Rank"]].sort_values("Avg Rank").round(2).to_string())
    return df

def run_all_engineering(max_fes=60_000, runs=30,
                        save_path="results/engineering_results.csv",
                        verbose=True):
    algo_names = list(ALL_ALGORITHMS.keys())
    eng_means={a:{} for a in algo_names}
    eng_stds ={a:{} for a in algo_names}
    eng_full ={a:{} for a in algo_names}
    for prob in ENGINEERING_PROBLEMS:
        pname = prob["name"]
        if verbose: print(f"\n  [{pname}]")
        for aname, afunc in ALL_ALGORITHMS.items():
            r = run_engineering(afunc, prob, max_fes=max_fes, runs=runs)
            eng_means[aname][pname] = r["mean"]
            eng_stds[aname][pname]  = r["std"]
            eng_full[aname][pname]  = r["results"]
            if verbose:
                print(f"    {aname:12s}: mean={r['mean']:.4e}  "
                      f"std={r['std']:.4e}  best={r['best']:.4e}")
    rows=[]
    for prob in ENGINEERING_PROBLEMS:
        pname=prob["name"]
        for a in algo_names:
            rows.append({"Problem":pname,"Algorithm":a,
                         "Mean":eng_means[a][pname],"Std":eng_stds[a][pname]})
    pd.DataFrame(rows).to_csv(save_path,index=False)
    print(f"\n[+] Engineering results -> {save_path}")
    return eng_means, eng_full

def run_version_comparison(functions, func_names, bounds, func_name=None, dim=30):
    if not func_names:
        raise ValueError("Selected suite has no functions.")

    if func_name is None or func_name not in func_names:
        fallback_idx = min(6, len(func_names)-1)
        func_name = func_names[fallback_idx]

    idx  = func_names.index(func_name)
    func = functions[idx]
    lb, ub = bounds
    vers = [("GBFAO-v1",GBFAO_v1,60_000),("GBFAO-v2",GBFAO_v2,45_000),
            ("GBFAO-v3",GBFAO_v3,30_000),("GBFAO-v4",GBFAO_v4,20_000)]
    vc={}
    for label,fn,fes in vers:
        _,_,c = fn(func,lb,ub,dim,max_fes=fes)
        vc[label]=c
        print(f"  {label}: {fes:,} FEs -> best={c[-1]:.4e}")
    return vc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick",   action="store_true")
    parser.add_argument("--suite",   type=str, default="cec2014",
                        choices=AVAILABLE_SUITES)
    parser.add_argument("--max_fes", type=int, default=60_000)
    parser.add_argument("--runs",    type=int, default=50)
    parser.add_argument("--dim",     type=int, default=30)
    parser.add_argument("--funcs",   type=str, default=None)
    args = parser.parse_args()

    suite = get_suite(args.suite)
    suite_tag = suite["tag"]
    functions = suite["functions"]
    func_names = suite["func_names"]
    bounds = suite["bounds"]
    suffix = "" if suite_tag == "cec2014" else f"_{suite_tag}"

    if args.quick:
        print("="*55+f"\n  QUICK TEST ({suite_tag}, 5 runs, 6000 FEs, dim=10)\n"+"="*55)
        max_fes=6_000; runs=5; dim=10
        default_ids = [1,6,7,9,14]
        func_ids = [i for i in default_ids if i <= len(functions)]
        if not func_ids:
            func_ids = list(range(1, min(5, len(functions)) + 1))
    else:
        max_fes=args.max_fes; runs=args.runs; dim=args.dim
        func_ids=([int(x) for x in args.funcs.split(",")]
                  if args.funcs else None)

    func_names_used=([func_names[i-1] for i in func_ids]
                     if func_ids else func_names)

    print(f"\n  Suite      : {suite_tag}")
    print(f"\n  Algorithms : {list(ALL_ALGORITHMS.keys())}")
    print(f"  Functions  : {len(func_names_used)}")
    print(f"  Runs       : {runs}  |  Max FEs : {max_fes:,}  |  Dim : {dim}\n")

    print("[1/5] Benchmark functions ...")
    results, med_curves = run_benchmark(functions=functions,
                                        func_names=func_names,
                                        bounds=bounds,
                                        max_fes=max_fes,
                                        runs=runs,
                                        dim=dim,
                                        func_ids=func_ids)

    print("\n[2/5] Result tables ...")
    build_mean_std_rank_table(results, func_names_used,
                              save_path=f"results/results_table{suffix}.csv")

    print("\n[3/5] Wilcoxon test (GBFAO-v4 vs ARO + 7 competitors) ...")
    proposed_res   = results["GBFAO-v4"]
    competitor_res = {a: results[a] for a in WILCOXON_AGAINST}
    sign_tbl, _    = full_wilcoxon_table(proposed_res, competitor_res,
                                         func_names_used,
                                         save_path=f"results/wilcoxon_results{suffix}.csv")
    print_wilcoxon_summary(sign_tbl)

    print("\n[4/5] Plots ...")
    plot_convergence(med_curves, func_names_used,
                     save_dir=f"results/convergence{suffix}")
    mean_dict={a:{f:float(np.mean(results[a].get(f,[np.nan])))
                  for f in func_names_used} for a in results}
    plot_rank_heatmap(mean_dict, func_names_used,
                      save_path=f"results/rank_heatmap{suffix}.pdf")
    plot_boxplots(results, func_names_used,
                  save_dir=f"results/boxplots{suffix}")
    print("\n  Version comparison ...")
    vc = run_version_comparison(functions=functions,
                                func_names=func_names,
                                bounds=bounds,
                                dim=dim)
    plot_version_comparison(vc,
                            save_path=f"results/version_comparison{suffix}.pdf")

    print("\n[5/5] Engineering problems ...")
    eng_runs = max(10, runs//5)
    eng_means,_ = run_all_engineering(max_fes=max_fes,
                                      runs=eng_runs,
                                      save_path=f"results/engineering_results{suffix}.csv")
    plot_engineering(eng_means,
                     [p["name"] for p in ENGINEERING_PROBLEMS],
                     save_path=f"results/engineering_results{suffix}.pdf")

    print("\n"+"="*60)
    print("  ALL DONE.  Results in ./results/")
    print("  Paste these CSVs to Claude to generate the final report:")
    print(f"    results/results_table{suffix}.csv")
    print(f"    results/wilcoxon_results{suffix}.csv")
    print(f"    results/engineering_results{suffix}.csv")
    print("="*60)

if __name__ == "__main__":
    main()
