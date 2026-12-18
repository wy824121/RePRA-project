from torch.utils.data import DataLoader

from .data_loader import (
    OPEN_DATASETS,
    Dataset_MobileTraffic,
    Dataset_Milan_Call,
    Dataset_Milan_Internet,
    Dataset_Trentino_Call,
    Dataset_Trentino_Internet,
)


data_dict = {
    "milan_call": Dataset_Milan_Call,
    "milan_internet": Dataset_Milan_Internet,
    "trentino_call": Dataset_Trentino_Call,
    "trentino_internet": Dataset_Trentino_Internet,
}


def _get_attr(args, names, default=None):
    for name in names:
        if isinstance(args, dict) and name in args:
            return args[name]
        if hasattr(args, name):
            return getattr(args, name)
    return default


def data_provider(
    args,
    flag: str,
    drop_last_test: bool = False,
):
    dataset_name = _get_attr(args, ["dataset", "data"], "milan_call")
    if dataset_name not in data_dict:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Available open datasets: {list(data_dict.keys())}"
        )

    Data = data_dict[dataset_name]

    if flag == "test":
        shuffle_flag = False
        drop_last = drop_last_test
    else:
        shuffle_flag = True
        drop_last = False

    seq_len = _get_attr(args, ["lookback_length", "seq_len"], 144)
    pred_len = _get_attr(args, ["prediction_length", "pred_len"], 36)
    label_len = _get_attr(args, ["label_len"], 0)
    root_path = _get_attr(args, ["data_root", "root_path"], "./data")
    data_path = _get_attr(args, ["data_path"], None)
    if data_path in (None, "", "./data/traffic.csv") or not str(data_path).endswith(".csv"):
        data_path = None

    dataset = Data(
        root_path=root_path,
        flag=flag,
        size=[seq_len, label_len, pred_len],
        features=_get_attr(args, ["features"], "M"),
        data_path=data_path,
        scale=_get_attr(args, ["scale"], False),
        timeenc=_get_attr(args, ["timeenc"], 0),
        freq=_get_attr(args, ["freq"], "t"),
        percent=_get_attr(args, ["percent"], 100),
        return_index=_get_attr(args, ["return_index"], False),
        return_feature_id=_get_attr(args, ["return_feature_id"], False),
    )

    loader = DataLoader(
        dataset,
        batch_size=_get_attr(args, ["batch_size"], 32),
        shuffle=shuffle_flag,
        num_workers=_get_attr(args, ["num_workers"], 0),
        drop_last=drop_last,
    )
    return dataset, loader
