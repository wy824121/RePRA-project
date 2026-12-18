import argparse
import os
from typing import Dict, Any
from repra.utils.tools import dotdict

def get_default_config() -> dotdict:

    config = dotdict()

    config.dataset = "csv"
    config.data_root = "./data"
    config.data_path = "./data/traffic.csv"
    config.value_cols = None
    config.scale = False
    config.sample_stride = 1
    config.train_ratio = 0.7
    config.val_ratio = 0.1
    config.test_ratio = 0.2

    config.pretrain_data_path = "./data/pretrain_corpus.csv"
    config.pretrain_dataset = "csv"
    config.pretrain_name = "pretrain"

    config.lookback_length = 144
    config.prediction_length = 36
    config.input_dim = 1
    config.output_dim = 1

    config.d_model = 512
    config.num_heads = 8
    config.dropout = 0.1
    config.token_length = None
    config.backbone_model = "amazon/chronos-bolt-small"
    config.backbone_device = "cpu"

    config.coarse_size = 20
    config.residual_threshold = 0.1
    config.max_candidates = 10
    config.retrieval_stride = 1
    config.retrieval_db_dir = "./retrieval_database"

    config.batch_size = 32
    config.learning_rate = 2e-4
    config.train_epochs = 50
    config.patience = 10
    config.weight_decay = 1e-5
    config.grad_clip = 1.0
    config.seed = 42

    config.device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    config.gpu_id = 0

    config.checkpoint_dir = "./checkpoints"
    config.result_dir = "./results"
    config.log_dir = "./logs"
    config.model_name = "repra_base"

    config.eval_batch_size = 64
    config.peak_percentile = 90.0

    return config

def parse_args() -> dotdict:

    config = get_default_config()

    parser = argparse.ArgumentParser(description="RePRA: Residual-Pursuit Retrieval with Candidate-Aware Attention")

    parser.add_argument(
        "--dataset", type=str, default=config.dataset,
        choices=["csv", "milan_call", "milan_internet", "trentino_call", "trentino_internet"],
        help="Dataset name: generic csv or one of the open-source Milan/Trentino datasets",
    )
    parser.add_argument("--data_root", type=str, default=config.data_root, help="Root directory of open-source CSV files")
    parser.add_argument("--data_path", type=str, default=config.data_path, help="Data file path")
    parser.add_argument("--scale", action="store_true", help="Standardize values on the training split (default: original scale)")
    parser.add_argument("--sample_stride", type=int, default=config.sample_stride, help="Stride between consecutive windows")
    parser.add_argument("--train_ratio", type=float, default=config.train_ratio, help="Training set ratio")
    parser.add_argument("--val_ratio", type=float, default=config.val_ratio, help="Validation set ratio")
    parser.add_argument("--pretrain_data_path", type=str, default=config.pretrain_data_path, help="Offline Chronos pretraining corpus CSV")
    parser.add_argument("--pretrain_dataset", type=str, default=config.pretrain_dataset, help="Dataset type of the offline pretraining corpus")
    parser.add_argument("--pretrain_name", type=str, default=config.pretrain_name, help="Name used for offline pretraining retrieval databases")

    parser.add_argument("--lookback_length", type=int, default=config.lookback_length, help="Input window length T")
    parser.add_argument("--prediction_length", type=int, default=config.prediction_length, help="Prediction window length H")
    parser.add_argument("--input_dim", type=int, default=config.input_dim, help="Input channels")

    parser.add_argument("--d_model", type=int, default=config.d_model, help="Hidden dimension")
    parser.add_argument("--num_heads", type=int, default=config.num_heads, help="Attention heads")
    parser.add_argument("--dropout", type=float, default=config.dropout, help="Dropout probability")
    parser.add_argument("--token_length", type=int, default=config.token_length, help="Latent token length L (default: d_model)")
    parser.add_argument("--backbone_model", type=str, default=config.backbone_model, help="Frozen Chronos-Bolt backbone model name")
    parser.add_argument("--backbone_device", type=str, default=config.backbone_device, help="Device used to load the frozen backbone")

    parser.add_argument("--coarse_size", type=int, default=config.coarse_size, help="Pearson coarse-screening candidate count M")
    parser.add_argument("--residual_threshold", type=float, default=config.residual_threshold, help="Residual energy threshold ε")
    parser.add_argument("--max_candidates", type=int, default=config.max_candidates, help="Maximum retrieval candidate count K_max")
    parser.add_argument("--retrieval_db_dir", type=str, default=config.retrieval_db_dir, help="Retrieval database directory")

    parser.add_argument("--batch_size", type=int, default=config.batch_size, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=config.learning_rate, help="Learning rate")
    parser.add_argument("--train_epochs", type=int, default=config.train_epochs, help="Training epochs")
    parser.add_argument("--patience", type=int, default=config.patience, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=config.seed, help="Random seed")

    parser.add_argument("--device", type=str, default=config.device, help="Device (cpu/cuda)")
    parser.add_argument("--gpu_id", type=int, default=config.gpu_id, help="GPU ID")

    parser.add_argument("--checkpoint_dir", type=str, default=config.checkpoint_dir, help="Checkpoint directory")
    parser.add_argument("--result_dir", type=str, default=config.result_dir, help="Results directory")
    parser.add_argument("--model_name", type=str, default=config.model_name, help="Model name")
    parser.add_argument("--peak_percentile", type=float, default=config.peak_percentile, help="Percentile threshold for peak sample evaluation")

    parser.add_argument("--mode", type=str, default="train", choices=["train", "evaluate", "build_db"],
                        help="Run mode: train/evaluate/build_db")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Checkpoint path used for evaluation")

    args = parser.parse_args()

    for key, value in vars(args).items():
        if key in config:
            config[key] = value

    return config

class Config:

    def __init__(self, config_dict: Dict[str, Any] = None):
        if config_dict is None:
            config_dict = get_default_config()
        self._config = dotdict(config_dict)

    def __getattr__(self, name):
        if name.startswith("_"):
            return super().__getattr__(name)
        return getattr(self._config, name)

    def __getitem__(self, key):
        return self._config[key]

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._config)

    def update(self, updates: Dict[str, Any]):
        self._config.update(updates)
