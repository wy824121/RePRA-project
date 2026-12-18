import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import parse_args
from repra.models import RePRAModel
from repra.data import get_data_loader
from repra.data.data_provider import resolve_dataset_path
from repra.utils import EarlyStopping, set_seed, compute_metrics, print_model_info

def train_one_epoch(model, train_loader, optimizer, device, grad_clip=1.0):

    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(train_loader, desc="Training", leave=False)
    for batch in pbar:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        cand_in = batch["candidate_inputs"].to(device)
        cand_out = batch["candidate_outputs"].to(device)

        result = model(x, cand_in, cand_out, target=y)
        loss = result["loss"]

        optimizer.zero_grad()
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], grad_clip
            )

        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / max(num_batches, 1)

@torch.no_grad()
def evaluate(model, val_loader, device):

    model.eval()
    all_preds = []
    all_trues = []
    total_loss = 0.0
    num_batches = 0

    for batch in tqdm(val_loader, desc="Evaluating", leave=False):
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        cand_in = batch["candidate_inputs"].to(device)
        cand_out = batch["candidate_outputs"].to(device)

        result = model(x, cand_in, cand_out, target=y)
        loss = result["loss"]
        pred = result["prediction"]

        total_loss += loss.item()
        num_batches += 1

        all_preds.append(pred.cpu().numpy())
        all_trues.append(y.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_trues = np.concatenate(all_trues, axis=0)

    avg_loss = total_loss / max(num_batches, 1)
    metrics = compute_metrics(all_preds, all_trues)

    return avg_loss, metrics, all_preds, all_trues

def main():

    config = parse_args()
    set_seed(config.seed)

    if config.device == "cuda" and torch.cuda.is_available():
        device = f"cuda:{config.gpu_id}"
        torch.cuda.set_device(config.gpu_id)
    else:
        device = "cpu"

    print(f"Device: {device}")
    print(f"Random seed: {config.seed}")

    checkpoint_path = os.path.join(config.checkpoint_dir, config.model_name)
    os.makedirs(checkpoint_path, exist_ok=True)
    os.makedirs(config.result_dir, exist_ok=True)

    config_save_path = os.path.join(checkpoint_path, "config.json")
    with open(config_save_path, "w") as f:
        json.dump(dict(config), f, indent=2, default=str)
    print(f"Config saved to: {config_save_path}")

    pretrain_data_path = config.pretrain_data_path
    if not pretrain_data_path or not os.path.exists(pretrain_data_path):
        raise FileNotFoundError(
            f"Offline pretraining corpus not found: {pretrain_data_path}. "
            "Place a disjoint Chronos pretraining corpus CSV at --pretrain_data_path."
        )

    target_data_path = resolve_dataset_path(
        config.dataset, config.data_path, config.data_root
    )
    if target_data_path is not None and os.path.exists(target_data_path):
        if os.path.abspath(pretrain_data_path) == os.path.abspath(target_data_path):
            raise ValueError(
                "Offline pretraining data must be disjoint from the target dataset."
            )

    pretrain_name = config.pretrain_name
    retrieval_db_train = os.path.join(
        config.retrieval_db_dir, f"{pretrain_name}_train.pkl"
    )
    retrieval_db_val = os.path.join(
        config.retrieval_db_dir, f"{pretrain_name}_val_retrieval.pkl"
    )

    if not os.path.exists(retrieval_db_train) or not os.path.exists(retrieval_db_val):
        raise FileNotFoundError(
            f"Offline retrieval database not found for '{pretrain_name}': "
            f"{retrieval_db_train} / {retrieval_db_val}. "
            f"Run: python retrieval_build.py --dataset {config.pretrain_dataset} "
            f"--data_path {pretrain_data_path} --dataset_name {pretrain_name}"
        )

    print(f"Offline pretraining corpus: {pretrain_data_path}")
    print(f"Target zero-shot dataset: {config.dataset} ({target_data_path})")

    retriever_config = {
        "coarse_size": config.coarse_size,
        "residual_threshold": config.residual_threshold,
        "max_candidates": config.max_candidates,
    }

    print("\nLoading offline training data...")
    train_loader = get_data_loader(
        data_path=pretrain_data_path,
        split="train",
        lookback_length=config.lookback_length,
        prediction_length=config.prediction_length,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        batch_size=config.batch_size,
        shuffle=True,
        retrieval_db_path=retrieval_db_train,
        retriever_config=retriever_config,
        value_cols=config.value_cols,
        num_workers=0,
        dataset=config.pretrain_dataset,
        data_root=config.data_root,
        sample_stride=getattr(config, "sample_stride", 1),
    )
    print(f"Training samples: {len(train_loader.dataset)}")

    print("Loading offline validation data...")
    val_loader = get_data_loader(
        data_path=pretrain_data_path,
        split="val",
        lookback_length=config.lookback_length,
        prediction_length=config.prediction_length,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        batch_size=config.eval_batch_size,
        shuffle=False,
        retrieval_db_path=retrieval_db_val,
        retriever_config=retriever_config,
        value_cols=config.value_cols,
        num_workers=0,
        dataset=config.pretrain_dataset,
        data_root=config.data_root,
        sample_stride=getattr(config, "sample_stride", 1),
    )
    print(f"Validation samples: {len(val_loader.dataset)}")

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
    model.to(device)
    print_model_info(model)

    param_info = model.count_parameters()
    print("\nParameters per module:")
    for name, count in param_info.items():
        print(f"  {name}: {count:,}")

    optimizer = Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    early_stopping = EarlyStopping(
        patience=config.patience,
        verbose=True,
        delta=0.0,
    )

    print(f"\nTraining for {config.train_epochs} epochs...")
    best_metrics = None
    history = {"train_loss": [], "val_loss": [], "val_mae": [], "val_rmse": [], "val_r2": []}

    for epoch in range(1, config.train_epochs + 1):
        epoch_start = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, config.grad_clip
        )

        val_loss, val_metrics, _, _ = evaluate(model, val_loader, device)

        epoch_time = time.time() - epoch_start

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mae"].append(val_metrics["mae"])
        history["val_rmse"].append(val_metrics["rmse"])
        history["val_r2"].append(val_metrics["r2"])

        print(
            f"Epoch {epoch:3d}/{config.train_epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Val MAE: {val_metrics['mae']:.4f} | "
            f"Val RMSE: {val_metrics['rmse']:.4f} | "
            f"Val R²: {val_metrics['r2']:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        early_stopping(val_loss, model, checkpoint_path)
        if early_stopping.early_stop:
            print(f"Early stopping triggered after {epoch} epochs.")
            break

        if best_metrics is None or val_metrics["rmse"] < best_metrics["rmse"]:
            best_metrics = val_metrics.copy()

    history_path = os.path.join(checkpoint_path, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining history saved to: {history_path}")

    print(f"\nBest validation metrics:")
    print(f"  MAE: {best_metrics['mae']:.4f}")
    print(f"  RMSE: {best_metrics['rmse']:.4f}")
    print(f"  R²:  {best_metrics['r2']:.4f}")
    print(f"Model saved to: {checkpoint_path}")

if __name__ == "__main__":
    main()
