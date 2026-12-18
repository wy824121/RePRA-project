import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from repra.retrieval.database import build_retrieval_database, get_dataset_splits
from repra.data.data_provider import OPEN_DATASETS, resolve_dataset_path

def main():
    parser = argparse.ArgumentParser(description="RePRA retrieval database construction")
    parser.add_argument(
        "--dataset", type=str, default="csv",
        choices=["csv", "milan_call", "milan_internet", "trentino_call", "trentino_internet"],
        help="Dataset name: generic csv or one of the open-source Milan/Trentino datasets",
    )
    parser.add_argument("--data_root", type=str, default="./data", help="Root directory of open-source CSV files")
    parser.add_argument("--data_path", type=str, default=None, help="Path to the CSV data file (required for dataset=csv)")
    parser.add_argument("--lookback_length", type=int, default=144, help="Input window length T")
    parser.add_argument("--prediction_length", type=int, default=36, help="Prediction window length H")
    parser.add_argument("--stride", type=int, default=1, help="Sliding window stride")
    parser.add_argument("--train_ratio", type=float, default=0.7, help="Training set ratio")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation set ratio")
    parser.add_argument("--output_dir", type=str, default="./retrieval_database", help="Output directory")
    parser.add_argument("--dataset_name", type=str, default=None, help="Dataset name")
    parser.add_argument("--value_cols", type=str, nargs="+", default=None, help="Value column names (space-separated)")

    args = parser.parse_args()

    node_wise = args.dataset in OPEN_DATASETS
    args.data_path = resolve_dataset_path(args.dataset, args.data_path, args.data_root)
    if args.data_path is None:
        print("Error: --data_path is required when --dataset csv")
        sys.exit(1)

    if args.dataset_name is None:
        if args.dataset != "csv":
            args.dataset_name = args.dataset
        else:
            args.dataset_name = os.path.splitext(os.path.basename(args.data_path))[0]

    print("=" * 60)
    print("RePRA retrieval database construction")
    print("=" * 60)
    print(f"Data file: {args.data_path}")
    print(f"Dataset name: {args.dataset_name}")
    print(f"Node-wise retrieval: {node_wise}")
    print(f"Input window T: {args.lookback_length}")
    print(f"Prediction window H: {args.prediction_length}")
    print(f"Stride: {args.stride}")
    print(f"Train ratio: {args.train_ratio}")
    print(f"Validation ratio: {args.val_ratio}")
    print(f"Output directory: {args.output_dir}")
    print("=" * 60)

    if not os.path.exists(args.data_path):
        print(f"Error: data file not found: {args.data_path}")
        print("For open datasets run prepare_data.py first.")
        sys.exit(1)

    df = pd.read_csv(args.data_path)
    total_len = len(df)
    print(f"\nTotal data length: {total_len}")

    if args.value_cols is None:
        value_cols = list(df.columns[1:])
    else:
        value_cols = args.value_cols

    print(f"Number of value columns: {len(value_cols)}")
    print(f"Value columns: {value_cols[:5]}{'...' if len(value_cols) > 5 else ''}")

    min_required = args.lookback_length + args.prediction_length
    train_end = int(total_len * args.train_ratio)
    if train_end < min_required:
        print(f"Error: training set length ({train_end}) is too short to build the retrieval database (minimum required {min_required})")
        sys.exit(1)

    splits = get_dataset_splits(
        total_length=total_len,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        lookback_length=args.lookback_length,
        prediction_length=args.prediction_length,
    )
    print("\nDataset splits:")
    for split_name, (start, end) in splits.items():
        print(f"  {split_name:6s}: [{start:6d}, {end:6d})  length: {end-start:6d}")

    print("\nBuilding retrieval database...")
    paths = build_retrieval_database(
        data_path=args.data_path,
        value_cols=value_cols,
        lookback_length=args.lookback_length,
        prediction_length=args.prediction_length,
        stride=args.stride,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        node_wise=node_wise,
    )

    print("\n" + "=" * 60)
    print("Retrieval database built!")
    print("=" * 60)
    for name, path in paths.items():
        print(f"  {name}: {path}")
    print(f"\nTip: set --retrieval_db_dir={args.output_dir} during training/evaluation")

if __name__ == "__main__":
    main()
