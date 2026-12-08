#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev


METRICS = ["precision", "recall", "f1", "mcc", "AUC", "AUPRC"]
DATASET_ORDER = {
    "EF_fold": 0,
    "EF_superfamily": 1,
    "HA_superfamily": 2,
    "NN": 3,
    "PC": 4,
    "MEAN": 5,
}


def cap_slug(cap):
    return str(cap).replace(".", "p")


def latest_summary(run_dir):
    summaries = sorted(run_dir.glob("results/test_all_summary_*.tsv"))
    if not summaries:
        fallback = run_dir / "results/test_all_summary.tsv"
        return fallback if fallback.exists() else None
    return summaries[-1]


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate CatRes-GraphPLM seed test summaries.")
    parser.add_argument("--runs-dir", default=str(Path(__file__).resolve().parent / "runs"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--caps", nargs="+", default=["30"])
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--run-id", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")

    rows = []
    missing = []
    for cap in args.caps:
        for seed in args.seeds:
            run_dir = runs_dir / "seed_{}".format(seed) / "pos_weight_cap_{}".format(cap_slug(cap))
            summary = latest_summary(run_dir)
            if summary is None:
                missing.append((seed, cap, str(run_dir)))
                continue
            with summary.open() as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                for row in reader:
                    row_out = {
                        "seed": str(seed),
                        "pos_weight_cap": str(cap),
                        "source_summary": str(summary),
                    }
                    row_out.update(row)
                    rows.append(row_out)

    combined_path = out_dir / "robustness_seed_summary_{}.tsv".format(run_id)
    aggregate_path = out_dir / "robustness_seed_mean_std_{}.tsv".format(run_id)

    combined_header = [
        "seed",
        "pos_weight_cap",
        "dataset",
        "precision",
        "recall",
        "f1",
        "mcc",
        "AUC",
        "AUPRC",
        "threshold",
        "source_summary",
    ]
    with combined_path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=combined_header, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["pos_weight_cap"], row["dataset"])].append(row)

    with aggregate_path.open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        header = ["pos_weight_cap", "dataset", "n"]
        for metric in METRICS:
            header.extend([metric + "_mean", metric + "_std"])
        writer.writerow(header)

        def sort_key(item):
            cap, dataset = item
            try:
                cap_value = float(cap)
            except ValueError:
                cap_value = float("inf")
            return (cap_value, DATASET_ORDER.get(dataset, 99), dataset)

        for key in sorted(groups, key=sort_key):
            cap, dataset = key
            group_rows = groups[key]
            out = [cap, dataset, len(group_rows)]
            for metric in METRICS:
                values = [float(row[metric]) for row in group_rows if row.get(metric, "NA") != "NA"]
                out.append("{:.8f}".format(mean(values)) if values else "NA")
                out.append("{:.8f}".format(stdev(values)) if len(values) > 1 else "0.00000000")
            writer.writerow(out)

    if missing:
        print("[WARN] Missing summaries:")
        for seed, cap, run_dir in missing:
            print("  seed={} cap={} run_dir={}".format(seed, cap, run_dir))
    print("[COMBINED] {}".format(combined_path.resolve()))
    print("[AGGREGATE] {}".format(aggregate_path.resolve()))


if __name__ == "__main__":
    main()
