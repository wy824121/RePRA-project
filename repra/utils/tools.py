import os
import random
import numpy as np
import torch
import json
from typing import Dict, Any, Optional

class dotdict(dict):

    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

def set_seed(seed: int = 42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class EarlyStopping:

    def __init__(self, patience: int = 7, verbose: bool = False, delta: float = 0.0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_loss: float, model: torch.nn.Module, path: str):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss: float, model: torch.nn.Module, path: str):
        if self.verbose:
            print(
                f"Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ..."
            )
        os.makedirs(path, exist_ok=True)
        state_dict = (
            model.state_dict_for_save()
            if hasattr(model, "state_dict_for_save")
            else model.state_dict()
        )
        torch.save(
            {"model_state_dict": state_dict, "val_loss": val_loss},
            os.path.join(path, "checkpoint.pth"),
        )
        self.val_loss_min = val_loss

def save_checkpoint(model: torch.nn.Module, path: str, epoch: int = 0, extra: Optional[Dict] = None):

    os.makedirs(os.path.dirname(path), exist_ok=True)
    state_dict = (
        model.state_dict_for_save()
        if hasattr(model, "state_dict_for_save")
        else model.state_dict()
    )
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": state_dict,
    }
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, path)

def load_checkpoint(path: str, model: torch.nn.Module, device: str = "cpu"):

    checkpoint = torch.load(path, map_location=device)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    result = model.load_state_dict(state_dict, strict=False)
    unexpected = list(result.unexpected_keys)
    missing_non_backbone = [
        key for key in result.missing_keys if not key.startswith("backbone.")
    ]
    if unexpected or missing_non_backbone:
        raise RuntimeError(
            f"Checkpoint mismatch: unexpected={unexpected}, missing={missing_non_backbone}"
        )
    return checkpoint

def save_config(config: dotdict, path: str):

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(dict(config), f, indent=2, default=str)

def load_config(path: str) -> dotdict:

    with open(path, "r") as f:
        config_dict = json.load(f)
    return dotdict(config_dict)

def print_model_info(model: torch.nn.Module):

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Trainable ratio: {trainable_params/total_params*100:.2f}%")
