# RePRA: Residual-Pursuit Retrieval with Candidate-Aware Attention

**Zero-Shot Mobile Traffic Forecasting in Carrier Networks**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25366932.svg)](https://doi.org/10.5281/zenodo.25366932)

## Introduction

**RePRA** is a zero-shot retrieval-augmented forecasting framework for mobile traffic. It replaces fixed top-K retrieval and black-box latent matching with **residual-pursuit retrieval** in the raw data space and **candidate-aware cross-attention** over the retrieved samples.

![Figure 1: Overall framework of RePRA](assets/figure/3.png)

RePRA consists of three modules:

- **(1) Residual-pursuit retrieval** — Pearson coarse screening followed by orthogonal marginal-gain selection with adaptive stopping, returning a small set of complementary candidates.
- **(2) Dual time-frequency cross-attention** — the query attends to candidate inputs/outputs in both the time domain and the rFFT spectrum, so local transients and global periodic structure are modeled separately.
- **(3) Adaptive gated fusion** — a learned gate injects frequency-domain context into the time-domain backbone, suppressing it during volatile periods.

The Chronos-Bolt-small backbone (`amazon/chronos-bolt-small`, loaded through `chronos-forecasting`) is frozen; only the added candidate projections, attention, gating, and prediction head are trained offline.

![Figure 2: Fixed top-K retrieval vs. residual-pursuit retrieval](assets/figure/2.png)

This repository only includes the open-source Milan/Trentino pipeline; proprietary carrier and live-network data are not included.

## Installation

```bash
conda create -n repra python=3.9
conda activate repra
pip install -r requirements.txt
```

## Data

This repository only distributes **open-source data**: the Milan (2013) and Trentino (2013) mobile traffic datasets from the Telecom Italia Big Data Challenge (Barlacchi et al., *Scientific Data*, 2015). Proprietary carrier datasets are not included.

| Dataset key | City (Year) | Subset / RAT | Spatial scale | Sampling | Time span |
|---|---|---|---|---|---|
| `milan_call` | Milan (2013) | Call | 321 grid nodes | 20 min | 2 months |
| `milan_internet` | Milan (2013) | Internet | 321 grid nodes | 20 min | 2 months |
| `trentino_call` | Trentino (2013) | Call | 136 grid nodes | 20 min | 2 months |
| `trentino_internet` | Trentino (2013) | Internet | 136 grid nodes | 20 min | 2 months |

### 1. Download the raw Telecom Italia data

Download the 10-minute raw files for Milan (`sms-call-internet-mi-YYYY-MM-DD.txt`) and Trentino (`sms-call-internet-tn-YYYY-MM-DD.txt`) covering 2013-11-01 to 2013-12-31 from the Telecom Italia Big Data Challenge repository, and place them under a raw directory, e.g.:

```
raw/
├── sms-call-internet-mi-2013-11-01.txt
├── ...
└── sms-call-internet-tn-2013-12-31.txt
```

### 2. Preprocess into 20-minute grid CSVs

```bash
python prepare_data.py --raw_dir ./raw --output_dir ./data
```

The script aggregates the raw 10-minute records into 20-minute intervals (`--agg sum` by default, `--agg mean` optional), retains the active grid cells with sustained call and internet activity (top 321 for Milan and top 136 for Trentino), and writes four CSVs in the Cross-RAG format (first column `date`, remaining columns `grid_*`, original scale). To use an exact grid-ID list, pass `--grid_ids_file <file>` (a `{city}` placeholder such as `grids_{city}.txt` is supported):

```
data/
├── Milan_call.csv
├── Milan_internet.csv
├── Trentino_call.csv
└── Trentino_internet.csv
```

A generic CSV time series (first column timestamp, remaining columns values) is also supported with `--dataset csv --data_path ./data/traffic.csv`.

### 3. Offline pretraining corpus

Per the paper, the added modules are trained offline on data drawn from the Chronos pretraining corpus, disjoint from the target cities. The corpus itself is not redistributed here; place a generic CSV (first column timestamp, remaining columns values) at `./data/pretrain_corpus.csv` or pass `--pretrain_data_path`.

## Usage

The commands below use the open-source Milan call dataset (`--dataset milan_call`) as the zero-shot target; replace it with `milan_internet`, `trentino_call`, or `trentino_internet` for the other subsets.

- Step 1) Build the offline retrieval database from the disjoint pretraining corpus

  ```bash
  python retrieval_build.py --dataset csv --data_path ./data/pretrain_corpus.csv \
      --dataset_name pretrain --output_dir ./retrieval_database
  ```

- Step 2) Offline training of the added modules on the disjoint corpus

  ```bash
  python train.py --pretrain_data_path ./data/pretrain_corpus.csv \
      --pretrain_dataset csv --pretrain_name pretrain --train_epochs 50
  ```

- Step 3) Build the target retrieval database from the target historical repository (70% / 10% / 20% chronological split)

  ```bash
  python retrieval_build.py --dataset milan_call --data_root ./data \
      --output_dir ./retrieval_database
  ```

- Step 4) Zero-shot evaluation on the target dataset

  ```bash
  python evaluate.py --dataset milan_call --data_root ./data \
      --checkpoint_path ./checkpoints/repra_base/checkpoint.pth
  ```

The same steps are wrapped in `scripts/pretrain.sh` (steps 1–2) and `scripts/zeroshot.sh` (steps 3–4). For `pretrain.sh`, set `PRETRAIN_DATA_PATH`; for `zeroshot.sh`, set `DATASET=milan_call` or another dataset key via environment variables.

The data provider follows the Cross-RAG `data_provider` layout (`repra/data/data_provider/data_loader.py` and `data_factory.py`): the four dataset classes `Dataset_Milan_Call`, `Dataset_Milan_Internet`, `Dataset_Trentino_Call`, and `Dataset_Trentino_Internet` provide per-grid chronological windows, while `get_data_loader` integrates them with residual-pursuit retrieval for training and zero-shot evaluation. Training and evaluation fail if the required retrieval database is missing.

## Zero-shot protocol

![Figure 3: Zero-shot evaluation protocol](assets/figure/4.png)

The frozen Chronos-Bolt-small backbone produces query features directly, and only the candidate projections, time/frequency cross-attention, gated fusion, and prediction head are trained. Offline training uses the disjoint Chronos pretraining corpus specified by `--pretrain_data_path`; `train.py` rejects a pretraining corpus identical to the target dataset. At evaluation time no gradients are computed on the target domain, and retrieval is restricted to the target historical repository (first 70% for validation and first 80% for test). The target dataset is split chronologically into 70% retrieval repository / 10% validation / 20% test.

## File Structure

```
RePRA/
├── main.py                        # Unified entry point (build_db / train / evaluate)
├── train.py                       # Offline training
├── evaluate.py                    # Zero-shot evaluation
├── retrieval_build.py             # Retrieval database construction
├── prepare_data.py                # Milan/Trentino raw data -> 20-min grid CSVs
├── config/config.py               # Defaults and command-line arguments
│
├── repra/
│   ├── retrieval/                 # Residual-pursuit retrieval and database
│   ├── models/                    # RePRA model, Chronos-Bolt backbone, time/frequency attention, gated fusion
│   ├── data/                      # Dataset and data provider
│   │   └── data_provider/         # data_loader.py / data_factory.py (Cross-RAG style)
│   └── utils/                     # Metrics and utilities
│
├── scripts/                       # pretrain.sh / zeroshot.sh
├── assets/figure/                 # Paper figures
├── data/                          # Generated open-source CSVs (Milan/Trentino)
├── checkpoints/                   # Generated at runtime
├── results/                       # Generated at runtime
└── retrieval_database/            # Generated at runtime
```

## Citation

If you find this work useful, please cite:

```bibtex
@unpublished{repra2026,
  title={RePRA: Residual-Pursuit Retrieval with Candidate-Aware Attention for Zero-Shot Mobile Traffic Forecasting in Carrier Networks},
  author={[Author Names]}
}
```

The archived code release is available on Zenodo: [10.5281/zenodo.25366932](https://doi.org/10.5281/zenodo.25366932) (version v1.0.1: [10.5281/zenodo.25366933](https://doi.org/10.5281/zenodo.25366933)).

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

The backbone is based on [Chronos-Bolt](https://github.com/amazon-science/chronos-forecasting).
