import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional, Dict
import os

from repra.retrieval.residual_pursuit import ResidualPursuitRetriever
from repra.retrieval.database import RetrievalDatabase

class RePRADataset(Dataset):

    def __init__(
        self,
        data: np.ndarray,
        split: str = "train",
        lookback_length: int = 144,
        prediction_length: int = 36,
        train_ratio: float = 0.7,
        val_ratio: float = 0.1,
        retrieval_db: Optional[RetrievalDatabase] = None,
        retriever: Optional[ResidualPursuitRetriever] = None,
        pre_retrieved_indices: Optional[np.ndarray] = None,
    ):
        super().__init__()

        if data.ndim == 1:
            data = data.reshape(-1, 1)

        self.data = data.astype(np.float32)
        self.split = split
        self.lookback_length = lookback_length
        self.prediction_length = prediction_length
        self.retrieval_db = retrieval_db
        self.retriever = retriever
        self.pre_retrieved_indices = pre_retrieved_indices

        total_len = len(data)
        train_end = int(total_len * train_ratio)
        val_end = train_end + int(total_len * val_ratio)

        if split == "train":
            self.start_idx = 0
            self.end_idx = train_end
        elif split == "val":
            self.start_idx = max(train_end - lookback_length, 0)
            self.end_idx = val_end
        elif split == "test":
            self.start_idx = max(val_end - lookback_length, 0)
            self.end_idx = total_len
        else:
            raise ValueError(f"Unknown split: {split}")

        num_samples = self.end_idx - self.start_idx - lookback_length - prediction_length + 1
        if num_samples <= 0:
            raise ValueError(
                f"Split '{split}' has insufficient data: {lookback_length + prediction_length} points needed, "
                f"but only {self.end_idx - self.start_idx} points are available."
            )
        self.sample_starts = np.arange(self.start_idx, self.start_idx + num_samples)

    def __len__(self) -> int:
        return len(self.sample_starts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = self.sample_starts[idx]
        x = self.data[start : start + self.lookback_length]
        y = self.data[start + self.lookback_length : start + self.lookback_length + self.prediction_length]

        if self.retrieval_db is None or self.retriever is None:
            raise RuntimeError(
                "Retrieval database and retriever are required; build the retrieval database before loading data."
            )
        result = self.retriever.retrieve(
            query_input=x,
            candidate_inputs=self.retrieval_db.inputs,
            candidate_outputs=self.retrieval_db.outputs,
        )
        if result["num_candidates"] == 0:
            raise RuntimeError("Retrieval returned zero candidates.")
        candidate_inputs = np.stack(result["selected_inputs"], axis=0)
        candidate_outputs = np.stack(result["selected_outputs"], axis=0)
        num_candidates = result["num_candidates"]

        return {
            "x": torch.from_numpy(x).float(),
            "y": torch.from_numpy(y).float(),
            "candidate_inputs": torch.from_numpy(candidate_inputs).float(),
            "candidate_outputs": torch.from_numpy(candidate_outputs).float(),
            "num_candidates": num_candidates,
        }

class RePRANodeDataset(Dataset):

    def __init__(
        self,
        data: np.ndarray,
        split: str = "train",
        lookback_length: int = 144,
        prediction_length: int = 36,
        train_ratio: float = 0.7,
        val_ratio: float = 0.1,
        retrieval_db: Optional[RetrievalDatabase] = None,
        retriever: Optional[ResidualPursuitRetriever] = None,
        node_indices: Optional[np.ndarray] = None,
        sample_stride: int = 1,
    ):
        super().__init__()

        if data.ndim == 1:
            data = data.reshape(-1, 1)

        self.data = data.astype(np.float32)
        self.split = split
        self.lookback_length = lookback_length
        self.prediction_length = prediction_length
        self.retrieval_db = retrieval_db
        self.retriever = retriever

        total_len = len(data)
        train_end = int(total_len * train_ratio)
        val_end = train_end + int(total_len * val_ratio)

        if split == "train":
            self.start_idx = 0
            self.end_idx = train_end
        elif split == "val":
            self.start_idx = max(train_end - lookback_length, 0)
            self.end_idx = val_end
        elif split == "test":
            self.start_idx = max(val_end - lookback_length, 0)
            self.end_idx = total_len
        else:
            raise ValueError(f"Unknown split: {split}")

        num_samples = (
            self.end_idx - self.start_idx
            - lookback_length - prediction_length + 1
        )
        if num_samples <= 0:
            raise ValueError(
                f"Split '{split}' has insufficient data: "
                f"{lookback_length + prediction_length} points needed, "
                f"but only {self.end_idx - self.start_idx} points are available."
            )

        stride = max(int(sample_stride), 1)
        self.sample_starts = np.arange(
            self.start_idx, self.start_idx + num_samples, stride
        )

        num_nodes = data.shape[1]
        if node_indices is None:
            self.node_indices = np.arange(num_nodes)
        else:
            self.node_indices = np.asarray(node_indices, dtype=np.int64)

        self.num_windows = len(self.sample_starts)
        self.num_nodes = len(self.node_indices)

    def __len__(self) -> int:
        return self.num_nodes * self.num_windows

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        node = int(self.node_indices[idx // self.num_windows])
        start = int(self.sample_starts[idx % self.num_windows])

        x = self.data[start:start + self.lookback_length, node:node + 1]
        y = self.data[
            start + self.lookback_length:
            start + self.lookback_length + self.prediction_length,
            node:node + 1,
        ]

        if self.retrieval_db is None or self.retriever is None:
            raise RuntimeError(
                "Retrieval database and retriever are required; build the retrieval database before loading data."
            )
        result = self.retriever.retrieve(
            query_input=x,
            candidate_inputs=self.retrieval_db.inputs,
            candidate_outputs=self.retrieval_db.outputs,
        )
        if result["num_candidates"] == 0:
            raise RuntimeError("Retrieval returned zero candidates.")
        candidate_inputs = np.stack(result["selected_inputs"], axis=0)
        candidate_outputs = np.stack(result["selected_outputs"], axis=0)
        num_candidates = result["num_candidates"]

        return {
            "x": torch.from_numpy(np.ascontiguousarray(x)).float(),
            "y": torch.from_numpy(np.ascontiguousarray(y)).float(),
            "candidate_inputs": torch.from_numpy(
                np.ascontiguousarray(candidate_inputs)
            ).float(),
            "candidate_outputs": torch.from_numpy(
                np.ascontiguousarray(candidate_outputs)
            ).float(),
            "num_candidates": num_candidates,
        }

def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    max_nr = max(item["num_candidates"] for item in batch)
    T = batch[0]["x"].shape[0]
    H = batch[0]["y"].shape[0]
    C = batch[0]["x"].shape[1]
    B = len(batch)

    x_batch = torch.stack([item["x"] for item in batch], dim=0)
    y_batch = torch.stack([item["y"] for item in batch], dim=0)

    cand_in_batch = torch.zeros(B, max_nr, T, C)
    cand_out_batch = torch.zeros(B, max_nr, H, C)
    num_cand_batch = torch.zeros(B, dtype=torch.long)

    for i, item in enumerate(batch):
        nr = item["num_candidates"]
        cand_in_batch[i, :nr] = item["candidate_inputs"]
        cand_out_batch[i, :nr] = item["candidate_outputs"]
        num_cand_batch[i] = nr

    return {
        "x": x_batch,
        "y": y_batch,
        "candidate_inputs": cand_in_batch,
        "candidate_outputs": cand_out_batch,
        "num_candidates": num_cand_batch,
    }

class RePRADataLoader(DataLoader):

    def __init__(self, dataset: RePRADataset, batch_size: int = 32, shuffle: bool = False, **kwargs):
        super().__init__(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
            **kwargs,
        )
