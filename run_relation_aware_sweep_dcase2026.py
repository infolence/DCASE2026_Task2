import argparse
import os
import subprocess
import sys
import time

import pandas as pd


def run_one(args, tt_mode, k_tt, w_ts, graph_tau):
    command = [
        sys.executable,
        "run_score_ensemble_dcase2026.py",
        "--dataset_name",
        args.dataset_name,
        "--branches",
        *args.branches,
        "--weights",
        *args.weights,
        "--graph_mode",
        "relation_aware",
        "--graph_alpha",
        str(args.alpha),
        "--k_ss",
        str(args.k_ss),
        "--tt_mode",
        tt_mode,
        "--k_tt",
        str(k_tt),
        "--k_ts",
        str(args.k_ts),
        "--w_ts",
        str(w_ts),
        "--graph_weighting",
        args.graph_weighting,
        "--graph_tau",
        str(graph_tau),
    ]
    if args.machines:
        command.extend(["--machines", *args.machines])

    print(
        f"\nRunning tt_mode={tt_mode}, k_tt={k_tt}, k_ts={args.k_ts}, "
        f"w_ts={w_ts}, weighting={args.graph_weighting}, tau={graph_tau}"
    )
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    print(completed.stdout)

    save_dir = None
    for line in completed.stdout.splitlines():
        if line.startswith("Save log to "):
            save_dir = line.replace("Save log to ", "").strip()
            break
    if save_dir is None:
        raise RuntimeError("Could not find save directory in runner output.")

    summary_path = os.path.join(save_dir, "summary.csv")
    summary = pd.read_csv(summary_path)
    row = summary[summary["scoring"] == args.scoring].iloc[0].to_dict()
    row.update({
        "tt_mode": tt_mode,
        "k_tt": k_tt if tt_mode == "knn" else None,
        "k_ts": args.k_ts,
        "w_tt": 1.0 - w_ts,
        "w_ts": w_ts,
        "alpha": args.alpha,
        "graph_weighting": args.graph_weighting,
        "graph_tau": graph_tau,
        "save_dir": save_dir,
    })
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="dcase2026")
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--k_ss", type=int, default=5)
    parser.add_argument("--k_ts", type=int, default=10)
    parser.add_argument("--w_ts_values", nargs="+", type=float, default=[0.1, 0.2, 0.3])
    parser.add_argument("--tt_modes", nargs="+", default=["full", "knn3", "knn5"])
    parser.add_argument("--graph_weighting", type=str, default="binary", choices=["binary", "similarity"])
    parser.add_argument("--graph_tau_values", nargs="+", type=float, default=[0.1])
    parser.add_argument("--branches", nargs="+", default=[
        "beats_ch1",
        "beats_absdiff",
        "ced_tiny_absdiff",
        "ced_tiny",
        "m2d_clap",
    ])
    parser.add_argument("--weights", nargs="+", default=[
        "beats_ch1=1.0",
        "beats_absdiff=0.75",
        "ced_tiny_absdiff=1.45",
        "ced_tiny=0.18",
        "m2d_clap=0.02",
    ])
    parser.add_argument("--scoring", type=str, default="ensemble_branch_best_weighted")
    parser.add_argument("--machines", nargs="*", default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    configs = []
    for tt_mode in args.tt_modes:
        if tt_mode == "full":
            configs.append(("full", 0))
        elif tt_mode == "knn3":
            configs.append(("knn", 3))
        elif tt_mode == "knn5":
            configs.append(("knn", 5))
        else:
            raise ValueError(f"Unsupported tt mode shorthand: {tt_mode}")

    rows = []
    for tt_mode, k_tt in configs:
        for w_ts in args.w_ts_values:
            for graph_tau in args.graph_tau_values:
                rows.append(run_one(args, tt_mode, k_tt, w_ts, graph_tau))

    results = pd.DataFrame(rows)
    results = results[[
        "scoring",
        "tt_mode",
        "k_tt",
        "k_ts",
        "w_tt",
        "w_ts",
        "alpha",
        "graph_weighting",
        "graph_tau",
        "auc_source",
        "auc_target",
        "pauc",
        "official_score",
        "save_dir",
    ]].sort_values("official_score", ascending=False)

    output = args.output or os.path.join(
        "out",
        f"{args.dataset_name}_test",
        "relation_aware_graph_results",
        f"relation_aware_graph_results_{time.strftime('%Y%m%d-%H%M%S')}.csv",
    )
    os.makedirs(os.path.dirname(output), exist_ok=True)
    results.to_csv(output, index=False)
    print("\nRelation-aware sweep results:")
    print(results.to_string(index=False))
    print(f"\nSaved sweep CSV to {output}")


if __name__ == "__main__":
    main()
