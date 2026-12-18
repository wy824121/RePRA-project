import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from tqdm import tqdm

class RetrievalDatabase:

    def __init__(
        self,
        lookback_length: int = 144,
        prediction_length: int = 36,
        stride: int = 1,
    ):
        self.lookback_length = lookback_length
        self.prediction_length = prediction_length
        self.stride = stride

        self.inputs = np.empty((0, lookback_length, 1), dtype=np.float32)
        self.outputs = np.empty((0, prediction_length, 1), dtype=np.float32)
        self.metadata: Dict = {}
        self._built = False

    def build_from_array(
        self,
        data: np.ndarray,
        start_idx: int = 0,
        end_idx: Optional[int] = None,
        metadata: Optional[Dict] = None,
    ) -> None:

        if data.ndim == 1:
            data = data.reshape(-1, 1)

        if end_idx is None:
            end_idx = data.shape[0]

        max_start = end_idx - self.lookback_length - self.prediction_length

        if max_start <= start_idx:
            raise ValueError(
                f"Insufficient data: at least {self.lookback_length + self.prediction_length} points are required, "
                f"but only {end_idx - start_idx} points are available."
            )

        inputs, outputs = [], []
        for t in range(start_idx, max_start + 1, self.stride):
            x = data[t : t + self.lookback_length, :]
            y = data[t + self.lookback_length : t + self.lookback_length + self.prediction_length, :]
            inputs.append(x)
            outputs.append(y)

        if inputs:
            self.inputs = np.stack(inputs, axis=0).astype(np.float32)
            self.outputs = np.stack(outputs, axis=0).astype(np.float32)
        else:
            C = data.shape[1] if data.ndim > 1 else 1
            self.inputs = np.empty((0, self.lookback_length, C), dtype=np.float32)
            self.outputs = np.empty((0, self.prediction_length, C), dtype=np.float32)

        self.metadata = metadata or {}
        self.metadata.update({
            "lookback_length": self.lookback_length,
            "prediction_length": self.prediction_length,
            "stride": self.stride,
            "num_candidates": len(self.inputs),
            "num_channels": data.shape[1] if data.ndim > 1 else 1,
            "node_wise": False,
        })
        self._built = True

    def build_from_nodes(
        self,
        data: np.ndarray,
        start_idx: int = 0,
        end_idx: Optional[int] = None,
        stride: int = 1,
        node_indices: Optional[List[int]] = None,
        metadata: Optional[Dict] = None,
    ) -> None:

        if data.ndim == 1:
            data = data.reshape(-1, 1)
        if end_idx is None:
            end_idx = data.shape[0]

        max_start = end_idx - self.lookback_length - self.prediction_length
        if max_start < start_idx:
            raise ValueError(
                f"Insufficient data: at least "
                f"{self.lookback_length + self.prediction_length} points are "
                f"required, but only {end_idx - start_idx} are available."
            )

        num_nodes = data.shape[1]
        if node_indices is None:
            node_indices = list(range(num_nodes))
        starts = np.arange(start_idx, max_start + 1, max(stride, 1))

        input_parts, output_parts = [], []
        for node in node_indices:
            series = data[:, node].astype(np.float32)
            windows = np.lib.stride_tricks.sliding_window_view(
                series, self.lookback_length + self.prediction_length
            )
            selected = windows[starts]
            input_parts.append(selected[:, :self.lookback_length, None])
            output_parts.append(selected[:, self.lookback_length:, None])

        if input_parts:
            self.inputs = np.concatenate(input_parts, axis=0).astype(np.float32)
            self.outputs = np.concatenate(output_parts, axis=0).astype(np.float32)
        else:
            self.inputs = np.empty((0, self.lookback_length, 1), dtype=np.float32)
            self.outputs = np.empty((0, self.prediction_length, 1), dtype=np.float32)

        self.metadata = metadata or {}
        self.metadata.update({
            "lookback_length": self.lookback_length,
            "prediction_length": self.prediction_length,
            "stride": stride,
            "num_candidates": len(self.inputs),
            "num_channels": 1,
            "num_nodes": len(node_indices),
            "node_indices": [int(n) for n in node_indices],
            "node_wise": True,
        })
        self._built = True

    def build_from_dataframe(
        self,
        df: pd.DataFrame,
        value_cols: List[str],
        start_idx: int = 0,
        end_idx: Optional[int] = None,
        metadata: Optional[Dict] = None,
    ) -> None:

        data = df[value_cols].values.astype(np.float32)
        meta = metadata or {}
        meta["value_cols"] = value_cols
        self.build_from_array(data, start_idx, end_idx, meta)

    def save(self, file_path: str) -> None:

        save_data = {
            "inputs": self.inputs,
            "outputs": self.outputs,
            "metadata": self.metadata,
            "lookback_length": self.lookback_length,
            "prediction_length": self.prediction_length,
            "stride": self.stride,
        }
        parent = os.path.dirname(file_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(save_data, f)

    def load(self, file_path: str) -> None:

        with open(file_path, "rb") as f:
            data = pickle.load(f)

        inputs = data["inputs"]
        outputs = data["outputs"]
        if isinstance(inputs, list):
            inputs = np.stack(inputs, axis=0).astype(np.float32)
            outputs = np.stack(outputs, axis=0).astype(np.float32)
        self.inputs = np.asarray(inputs, dtype=np.float32)
        self.outputs = np.asarray(outputs, dtype=np.float32)
        self.metadata = data["metadata"]
        self.lookback_length = data["lookback_length"]
        self.prediction_length = data["prediction_length"]
        self.stride = data["stride"]
        self._built = True

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        return self.inputs[idx], self.outputs[idx]

def build_retrieval_database(
    data_path: str,
    value_cols: Optional[List[str]] = None,
    lookback_length: int = 144,
    prediction_length: int = 36,
    stride: int = 1,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    output_dir: str = "./retrieval_database",
    dataset_name: str = "traffic",
    node_wise: bool = False,
) -> Dict[str, str]:

    df = pd.read_csv(data_path)
    total_len = len(df)
    if value_cols is None:
        value_cols = list(df.columns[1:])
    data = df[value_cols].values.astype(np.float32)

    train_end = int(total_len * train_ratio)
    val_end = train_end + int(total_len * val_ratio)

    os.makedirs(output_dir, exist_ok=True)

    def _build(split_meta: str, end_idx: int) -> RetrievalDatabase:
        db = RetrievalDatabase(lookback_length, prediction_length, stride)
        meta = {"dataset": dataset_name, "split": split_meta}
        if node_wise:
            db.build_from_nodes(
                data, start_idx=0, end_idx=end_idx, stride=stride, metadata=meta
            )
        else:
            db.build_from_dataframe(
                df, value_cols, start_idx=0, end_idx=end_idx, metadata=meta
            )
        return db

    paths = {}

    db_train = _build("train", train_end)
    train_path = os.path.join(output_dir, f"{dataset_name}_train.pkl")
    db_train.save(train_path)
    paths["train"] = train_path
    print(f"Train retrieval database saved: {train_path} ({len(db_train)} candidates)")

    db_val = _build("val_retrieval", train_end)
    val_path = os.path.join(output_dir, f"{dataset_name}_val_retrieval.pkl")
    db_val.save(val_path)
    paths["val_retrieval"] = val_path
    print(f"Validation retrieval database saved: {val_path} ({len(db_val)} candidates)")

    db_test = _build("test_retrieval", val_end)
    test_path = os.path.join(output_dir, f"{dataset_name}_test_retrieval.pkl")
    db_test.save(test_path)
    paths["test_retrieval"] = test_path
    print(f"Test retrieval database saved: {test_path} ({len(db_test)} candidates)")

    return paths

def get_dataset_splits(
    total_length: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    lookback_length: int = 144,
    prediction_length: int = 36,
) -> Dict[str, Tuple[int, int]]:

    train_end = int(total_length * train_ratio)
    val_end = train_end + int(total_length * val_ratio)

    train_start = 0

    val_start = train_end - lookback_length
    if val_start < 0:
        val_start = 0

    test_start = val_end - lookback_length
    if test_start < 0:
        test_start = 0

    return {
        "train": (train_start, train_end),
        "val": (val_start, val_end),
        "test": (test_start, total_length),
    }
