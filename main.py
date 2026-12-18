import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    parser = argparse.ArgumentParser(description="RePRA: Residual-Pursuit Retrieval with Candidate-Aware Attention")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["build_db", "train", "evaluate"],
        help="Run mode: build_db / train / evaluate",
    )

    args, remaining = parser.parse_known_args()

    if args.mode == "build_db":
        from retrieval_build import main as build_db_main
        sys.argv = [sys.argv[0]] + remaining
        build_db_main()

    elif args.mode == "train":
        from train import main as train_main
        sys.argv = [sys.argv[0]] + remaining
        train_main()

    elif args.mode == "evaluate":
        from evaluate import main as eval_main
        sys.argv = [sys.argv[0]] + remaining
        eval_main()

if __name__ == "__main__":
    main()
