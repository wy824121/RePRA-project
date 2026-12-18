import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .data_loader import (
    OPEN_DATASETS,
    Dataset_MobileTraffic,
    Dataset_Milan_Call,
    Dataset_Milan_Internet,
    Dataset_Trentino_Call,
    Dataset_Trentino_Internet,
)
from .data_factory import data_dict, data_provider
from ..dataset import (
    RePRADataset,
    RePRANodeDataset,
    RePRADataLoader,
)
from repra.retrieval.database import RetrievalDatabase
from repra.retrieval.residual_pursuit import ResidualPursuitRetriever

def load_traffic_dataset(
    data_path: str,
    value_cols: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    df = pd.read_csv(data_path)

    if value_cols is None:
        value_cols = list(df.columns[1:])

    data = df[value_cols].values.astype(np.float32)
    return data, value_cols

def resolve_dataset_path(
    dataset: str = "csv",
    data_path: Optional[str] = None,
    data_root: str = "./data",
) -> str:
    if dataset in OPEN_DATASETS:
        default_generic = os.path.normpath("./data/traffic.csv")
        if (
            data_path
            and os.path.normpath(str(data_path)) != default_generic
            and os.path.exists(data_path)
        ):
            return data_path
        return os.path.join(data_root, OPEN_DATASETS[dataset]["data_path"])
    return data_path

def get_data_loader(
    data_path: Optional[str] = None,
    split: str = "train",
    lookback_length: int = 144,
    prediction_length: int = 36,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    batch_size: int = 32,
    shuffle: bool = False,
    retrieval_db_path: Optional[str] = None,
    retriever_config: Optional[Dict] = None,
    value_cols: Optional[List[str]] = None,
    num_workers: int = 0,
    dataset: str = "csv",
    data_root: str = "./data",
    sample_stride: int = 1,
) -> RePRADataLoader:
    data_path = resolve_dataset_path(dataset, data_path, data_root)
    if data_path is None or not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Data file not found: {data_path}. "
            f"For open datasets run prepare_data.py first."
        )

    data, value_cols = load_traffic_dataset(data_path, value_cols)

    if retrieval_db_path is None or not os.path.exists(retrieval_db_path):
        raise FileNotFoundError(
            f"Retrieval database not found: {retrieval_db_path}. "
            "Run retrieval_build.py before loading data."
        )

    retrieval_db = RetrievalDatabase(
        lookback_length=lookback_length,
        prediction_length=prediction_length,
    )
    retrieval_db.load(retrieval_db_path)

    if retriever_config is None:
        retriever_config = {}

    retriever = ResidualPursuitRetriever(
        coarse_size=retriever_config.get("coarse_size", 20),
        residual_threshold=retriever_config.get("residual_threshold", 0.1),
        max_candidates=retriever_config.get("max_candidates", 10),
    )

    if dataset in OPEN_DATASETS:
        dataset_obj = RePRANodeDataset(
            data=data,
            split=split,
            lookback_length=lookback_length,
            prediction_length=prediction_length,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            retrieval_db=retrieval_db,
            retriever=retriever,
            sample_stride=sample_stride,
        )
    else:
        dataset_obj = RePRADataset(
            data=data,
            split=split,
            lookback_length=lookback_length,
            prediction_length=prediction_length,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            retrieval_db=retrieval_db,
            retriever=retriever,
        )

    loader = RePRADataLoader(
        dataset_obj,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    return loader

__all__ = [
    "OPEN_DATASETS",
    "Dataset_MobileTraffic",
    "Dataset_Milan_Call",
    "Dataset_Milan_Internet",
    "Dataset_Trentino_Call",
    "Dataset_Trentino_Internet",
    "data_dict",
    "data_provider",
    "load_traffic_dataset",
    "resolve_dataset_path",
    "get_data_loader",
    "RePRADataset",
    "RePRANodeDataset",
    "RePRADataLoader",
]
