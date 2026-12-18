import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


OPEN_DATASETS: Dict[str, Dict] = {
    "milan_call": {
        "city": "Milan",
        "service": "call",
        "data_path": "Milan_call.csv",
        "num_grids": 321,
        "interval_minutes": 20,
        "time_span": "2013-11-01 to 2013-12-31 (2 months)",
    },
    "milan_internet": {
        "city": "Milan",
        "service": "internet",
        "data_path": "Milan_internet.csv",
        "num_grids": 321,
        "interval_minutes": 20,
        "time_span": "2013-11-01 to 2013-12-31 (2 months)",
    },
    "trentino_call": {
        "city": "Trentino",
        "service": "call",
        "data_path": "Trentino_call.csv",
        "num_grids": 136,
        "interval_minutes": 20,
        "time_span": "2013-11-01 to 2013-12-31 (2 months)",
    },
    "trentino_internet": {
        "city": "Trentino",
        "service": "internet",
        "data_path": "Trentino_internet.csv",
        "num_grids": 136,
        "interval_minutes": 20,
        "time_span": "2013-11-01 to 2013-12-31 (2 months)",
    },
}


def get_dataset_config(dataset_name: str) -> Dict:
    if dataset_name not in OPEN_DATASETS:
        raise KeyError(
            f"Unknown open dataset '{dataset_name}'. "
            f"Available: {list(OPEN_DATASETS.keys())}"
        )
    return OPEN_DATASETS[dataset_name]


class Dataset_MobileTraffic(Dataset):

    dataset_name: str = None

    def __init__(
        self,
        root_path: str = "./data",
        flag: str = "train",
        size: Optional[List[int]] = None,
        features: str = "M",
        data_path: Optional[str] = None,
        target: str = "OT",
        scale: bool = False,
        timeenc: int = 0,
        freq: str = "t",
        percent: float = 100,
        return_index: bool = False,
        return_feature_id: bool = False,
    ):
        if size is None:
            size = [144, 0, 36]
        assert flag in ["train", "val", "test"], f"Unknown flag: {flag}"
        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]

        self.root_path = root_path
        self.flag = flag
        self.seq_len = int(size[0])
        self.label_len = int(size[1])
        self.pred_len = int(size[2])
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent
        self.return_index = return_index
        self.return_feature_id = return_feature_id

        if self.dataset_name is not None:
            cfg = get_dataset_config(self.dataset_name)
            if data_path is None:
                data_path = cfg["data_path"]
            self.num_grids = cfg["num_grids"]
            self.interval_minutes = cfg["interval_minutes"]
        else:
            self.num_grids = None
            self.interval_minutes = 20
        self.data_path = data_path

        self.__read_data__()

        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1
        if self.tot_len <= 0:
            raise ValueError(
                f"Split '{flag}' has insufficient data: need "
                f"{self.seq_len + self.pred_len} points, got {len(self.data_x)}."
            )

        self.enc_in = self.data_x.shape[-1]
        self.channel = self.enc_in
        self.period = max(1, int(round(24 * 60 / self.interval_minutes)))

    def __read_data__(self):
        self.scaler = StandardScaler()
        full_path = os.path.join(self.root_path, self.data_path)
        df_raw = pd.read_csv(full_path)

        date_col = "date" if "date" in df_raw.columns else df_raw.columns[0]
        value_cols = [c for c in df_raw.columns if c != date_col]
        self.value_cols = value_cols
        self.node_names = value_cols

        n_total = len(df_raw)
        num_train = int(n_total * 0.7)
        num_test = int(n_total * 0.2)
        num_vali = n_total - num_train - num_test

        border1s = [
            0,
            max(num_train - self.seq_len, 0),
            max(n_total - num_test - self.seq_len, 0),
        ]
        border2s = [num_train, num_train + num_vali, n_total]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0:
            border2 = int(
                (border2 - self.seq_len) * self.percent // 100 + self.seq_len
            )

        df_data = df_raw[value_cols]
        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values.astype(np.float32)

        df_stamp = df_raw[[date_col]][border1:border2].copy()
        dates = pd.to_datetime(df_stamp[date_col])
        df_stamp["month"] = dates.dt.month.values
        df_stamp["day"] = dates.dt.day.values
        df_stamp["weekday"] = dates.dt.weekday.values
        df_stamp["hour"] = dates.dt.hour.values
        df_stamp["minute"] = dates.dt.minute.values
        data_stamp = df_stamp[
            ["month", "day", "weekday", "hour", "minute"]
        ].values.astype(np.float32)

        self.data_x = data[border1:border2].astype(np.float32)
        self.data_y = self.data_x
        self.data_stamp = data_stamp

    def __getitem__(self, index: int):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin + self.label_len:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        seq_x = torch.tensor(seq_x, dtype=torch.float32)
        seq_y = torch.tensor(seq_y, dtype=torch.float32)
        seq_x_mark = torch.tensor(seq_x_mark, dtype=torch.float32)
        seq_y_mark = torch.tensor(seq_y_mark, dtype=torch.float32)

        if self.return_index:
            return seq_x, seq_y, seq_x_mark, seq_y_mark, index
        if self.return_feature_id:
            return seq_x, seq_y, seq_x_mark, seq_y_mark, feat_id
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self) -> int:
        return self.tot_len * self.enc_in

    def get_node_names(self) -> List[str]:
        return list(self.node_names)

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return self.scaler.inverse_transform(data)


class Dataset_Milan_Call(Dataset_MobileTraffic):
    dataset_name = "milan_call"


class Dataset_Milan_Internet(Dataset_MobileTraffic):
    dataset_name = "milan_internet"


class Dataset_Trentino_Call(Dataset_MobileTraffic):
    dataset_name = "trentino_call"


class Dataset_Trentino_Internet(Dataset_MobileTraffic):
    dataset_name = "trentino_internet"
