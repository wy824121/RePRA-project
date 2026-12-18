import os
import sys
import json
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import parse_args
from repra.models import RePRAModel
from repra.data import get_data_loader
from repra.utils import set_seed, compute_metrics, compute_peak_metrics, load_checkpoint
from repra.retrieval.residual_pursuit import ResidualPursuitRetriever

@torch.no_grad()
def evaluate_model(model, test_loader, device):

    model.eval()
    all_preds = []
    all_trues = []
    all_gates = []
    retrieval_stats = []

    for batch in tqdm(test_loader, desc="Evaluating"):
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        cand_in = batch["candidate_inputs"].to(device)
        cand_out = batch["candidate_outputs"].to(device)
        num_cand = batch["num_candidates"]

        result = model(x, cand_in, cand_out, target=y, return_gate=True)
        pred = result["prediction"]

        all_preds.append(pred.cpu().numpy())
        all_trues.append(y.cpu().numpy())

        if "gate_weights" in result:
            all_gates.append(result["gate_weights"].cpu().numpy())

        retrieval_stats.extend(num_cand.numpy().tolist())

    all_preds = np.concatenate(all_preds, axis=0)
    all_trues = np.concatenate(all_trues, axis=0)

    if all_gates:
        all_gates = np.concatenate(all_gates, axis=0)
    else:
        all_gates = None

    return all_preds, all_trues, all_gates, np.array(retrieval_stats)

def main():
    config = parse_args()
    set_seed(config.seed)

    if config.device == "cuda" and torch.cuda.is_available():
        device = f"cuda:{config.gpu_id}"
        torch.cuda.set_device(config.gpu_id)
    else:
        device = "cpu"

    print(f"Device: {device}")

    checkpoint_path = config.checkpoint_path
    if checkpoint_path is None:
        checkpoint_path = os.path.join(config.checkpoint_dir, config.model_name, "checkpoint.pth")

    if not os.path.exists(checkpoint_path):
        print(f"Error: checkpoint not found: {checkpoint_path}")
        print("Run the training script first or provide a valid --checkpoint_path")
        sys.exit(1)

    result_dir = os.path.join(config.result_dir, config.model_name)
    os.makedirs(result_dir, exist_ok=True)

    if getattr(config, "dataset", "csv") != "csv":
        dataset_name = config.dataset
    else:
        dataset_name = os.path.splitext(os.path.basename(config.data_path))[0]
    retrieval_db_test = os.path.join(
        config.retrieval_db_dir, f"{dataset_name}_test_retrieval.pkl"
    )

    if not os.path.exists(retrieval_db_test):
        raise FileNotFoundError(
            f"Test retrieval database not found: {retrieval_db_test}. "
            f"Run: python retrieval_build.py --dataset {config.dataset} --data_root {config.data_root}"
        )

    retriever_config = {
        "coarse_size": config.coarse_size,
        "residual_threshold": config.residual_threshold,
        "max_candidates": config.max_candidates,
    }

    print("\nLoading test data...")
    test_loader = get_data_loader(
        data_path=config.data_path,
        split="test",
        lookback_length=config.lookback_length,
        prediction_length=config.prediction_length,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        batch_size=config.eval_batch_size,
        shuffle=False,
        retrieval_db_path=retrieval_db_test,
        retriever_config=retriever_config,
        value_cols=config.value_cols,
        num_workers=0,
        dataset=getattr(config, "dataset", "csv"),
        data_root=getattr(config, "data_root", "./data"),
        sample_stride=getattr(config, "sample_stride", 1),
    )
    print(f"Test samples: {len(test_loader.dataset)}")

    print("\nCreating RePRA model with frozen Chronos-Bolt backbone...")
    model = RePRAModel(
        input_dim=config.input_dim,
        output_dim=config.output_dim,
        d_model=config.d_model,
        lookback_length=config.lookback_length,
        prediction_length=config.prediction_length,
        num_heads=config.num_heads,
        dropout=config.dropout,
        max_candidates=config.max_candidates,
        token_length=config.token_length,
        backbone_model=config.backbone_model,
        backbone_device=config.backbone_device,
    )

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = load_checkpoint(checkpoint_path, model, device)
    model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} (trainable: {trainable_params:,})")

    print("\nStarting zero-shot evaluation...")
    preds, trues, gates, retrieval_counts = evaluate_model(model, test_loader, device)

    metrics = compute_metrics(preds, trues)
    peak_metrics = compute_peak_metrics(preds, trues, peak_percentile=config.peak_percentile)

    print("\n" + "=" * 60)
    print("Zero-shot test results")
    print("=" * 60)
    print(f"MAE:    {metrics['mae']:.6f}")
    print(f"MSE:    {metrics['mse']:.6f}")
    print(f"RMSE:   {metrics['rmse']:.6f}")
    print(f"MAPE:   {metrics['mape']:.4f}%")
    print(f"SMAPE:  {metrics['smape']:.4f}%")
    print(f"R²:     {metrics['r2']:.6f}")
    print(f"ND:     {metrics['nd']:.6f}")
    print("-" * 60)
    print(f"Peak evaluation (Top {100-config.peak_percentile:.0f}% high load):")
    print(f"  Peak samples: {peak_metrics['peak_count']}")
    print(f"  Peak threshold: {peak_metrics['peak_threshold']:.4f}")
    print(f"  Peak MAE:   {peak_metrics['mae']:.6f}")
    print(f"  Peak RMSE:  {peak_metrics['rmse']:.6f}")
    print(f"  Peak R²:    {peak_metrics['r2']:.6f}")
    print("-" * 60)
    print(f"Retrieval stats:")
    print(f"  Mean candidates: {np.mean(retrieval_counts):.2f}")
    print(f"  Median candidates: {np.median(retrieval_counts):.1f}")
    print(f"  Min/Max candidates: {np.min(retrieval_counts)} / {np.max(retrieval_counts)}")
    print("=" * 60)

    results = {
        "dataset": dataset_name,
        "model_name": config.model_name,
        "checkpoint": checkpoint_path,
        "lookback_length": config.lookback_length,
        "prediction_length": config.prediction_length,
        "num_samples": len(preds),
        "metrics": {k: float(v) for k, v in metrics.items()},
        "peak_metrics": {k: float(v) if isinstance(v, (int, float, np.floating)) else v
                        for k, v in peak_metrics.items()},
        "retrieval_stats": {
            "mean_candidates": float(np.mean(retrieval_counts)),
            "median_candidates": float(np.median(retrieval_counts)),
            "min_candidates": int(np.min(retrieval_counts)),
            "max_candidates": int(np.max(retrieval_counts)),
        },
    }

    result_path = os.path.join(result_dir, "evaluation_results.json")
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nEvaluation results saved to: {result_path}")

if __name__ == "__main__":
    main()
