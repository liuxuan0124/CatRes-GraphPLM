#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev


DEFAULT_VARIANTS = [
    "prot5_only",
    "esm2_only",
    "prot5_esm2",
    "local_graph_only",
    "without_gated_fusion",
]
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


def latest_summary(run_root):
    summaries = sorted((run_root / "results").glob("test_all_summary_*.tsv"))
    if summaries:
        return summaries[-1]
    fallback = run_root / "results" / "test_all_summary.tsv"
    return fallback if fallback.exists() else None


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate full-dataset ablation results across seeds.")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--caps", nargs="+", default=["30"])
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--run-id", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")

    rows = []
    missing = []
    for variant in args.variants:
        for cap in args.caps:
            for seed in args.seeds:
                run_root = root / variant / "runs" / "seed_{}".format(seed) / "pos_weight_cap_{}".format(cap_slug(cap))
                summary = latest_summary(run_root)
                if summary is None:
                    missing.append((variant, seed, cap, str(run_root)))
                    continue
                with summary.open() as handle:
                    reader = csv.DictReader(handle, delimiter="\t")
                    for row in reader:
                        out = {
                            "variant": variant,
                            "seed": str(seed),
                            "pos_weight_cap": str(cap),
                            "source_summary": str(summary),
                        }
                        out.update(row)
                        rows.append(out)

    combined_path = out_dir / "ablation_multiseed_summary_{}.tsv".format(run_id)
    aggregate_path = out_dir / "ablation_multiseed_mean_std_{}.tsv".format(run_id)

    combined_header = [
        "variant",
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
        groups[(row["variant"], row["pos_weight_cap"], row["dataset"])].append(row)

    with aggregate_path.open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        header = ["variant", "pos_weight_cap", "dataset", "n"]
        for metric in METRICS:
            header.extend([metric + "_mean", metric + "_std"])
        writer.writerow(header)

        def sort_key(item):
            variant, cap, dataset = item
            try:
                cap_value = float(cap)
            except ValueError:
                cap_value = float("inf")
            return (DEFAULT_VARIANTS.index(variant) if variant in DEFAULT_VARIANTS else 99, cap_value, DATASET_ORDER.get(dataset, 99), dataset)

        for key in sorted(groups, key=sort_key):
            variant, cap, dataset = key
            group_rows = groups[key]
            out = [variant, cap, dataset, len(group_rows)]
            for metric in METRICS:
                values = [float(row[metric]) for row in group_rows if row.get(metric, "NA") != "NA"]
                out.append("{:.8f}".format(mean(values)) if values else "NA")
                out.append("{:.8f}".format(stdev(values)) if len(values) > 1 else "0.00000000")
            writer.writerow(out)

    if missing:
        print("[WARN] Missing summaries:")
        for variant, seed, cap, run_root in missing:
            print("  variant={} seed={} cap={} run_root={}".format(variant, seed, cap, run_root))
    print("[COMBINED] {}".format(combined_path.resolve()))
    print("[AGGREGATE] {}".format(aggregate_path.resolve()))


if __name__ == "__main__":
    main()
