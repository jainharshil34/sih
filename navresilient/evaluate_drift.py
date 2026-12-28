"""Single-drive entry point for the shared outage evaluator."""

import argparse

from navresilient.evaluate import evaluate


def evaluate_engine_drift(s_csv, outage_start_s=25.0, outage_duration_s=50.0,
                          out_dir="figures", *, v_csv=None, map_path=None, seed=0):
    return evaluate(s_csv, v_csv, outage_start_s, outage_duration_s, out_dir,
                    map_path=map_path, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", "--s-csv", required=True)
    parser.add_argument("--v-csv", help="Synchronized vehicle GNSS reference")
    parser.add_argument("--outage-start", type=float, default=25.0)
    parser.add_argument("--outage-len", type=float, default=50.0)
    parser.add_argument("--out", default="figures")
    parser.add_argument("--map", help="Independent OSM or GraphML snapshot")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    evaluate_engine_drift(args.csv, args.outage_start, args.outage_len, args.out,
                          v_csv=args.v_csv, map_path=args.map, seed=args.seed)


if __name__ == "__main__":
    main()
