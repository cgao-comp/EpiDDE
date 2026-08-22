# EpiDDE

Code for **Graph Neural Delay Differential Equations for Continuous Epidemic Forecasting**, *Proceedings of the 35th ACM International Conference on Information and Knowledge Management (CIKM '26)*, 2026.

EpiDDE integrates a continuous history encoder, a delay-aware transmission graph, and graph-coupled neural delay differential equations for multi-region epidemic forecasting.

## Project Structure

```text
EpiDDE/
├── configs/              Experiment presets
├── data/                 Epidemic series and adjacency matrices
├── epidde/               Model, data pipeline, metrics, and training engine
├── scripts/              Experiment launchers
├── outputs/              Experiment outputs
├── run_epidde.py         Unified experiment entry point
├── environment.yml       Conda environment specification
└── README.md
```

## Environment

```bash
conda env create -f environment.yml
conda activate ml
python -c "import torch; print(torch.cuda.is_available())"
```

The project uses Python 3.10, PyTorch 2.5, and CUDA 12.4.

## Usage

Run commands from the repository root.

### Single Experiment

```bash
bash scripts/regular.sh
bash scripts/irregular.sh
```

`regular.sh` runs a regular-observation experiment. `irregular.sh` runs an irregular-observation experiment with a default missing rate of 20%.

Both launchers support `DATASET`, `HORIZON`, `SEED`, and `OUTPUT_DIR`. The irregular launcher additionally supports `MISSING_RATE`. Default settings are loaded from `configs/regular.json` and `configs/irregular.json`; environment variables override these defaults.

### Full Experiment Suite

```bash
bash scripts/full.sh
```

This runs 60 regular and 300 irregular configurations across four datasets, prediction horizons of 5, 10, and 15, five random seeds, and missing rates from 10% to 50%.

To run a single setting group:

```bash
MODE=regular bash scripts/full.sh
MODE=irregular bash scripts/full.sh
```

Completed runs with an existing `metrics.json` are skipped automatically. You may also override `PYTHON_BIN`, `DEVICE`, `EPOCHS`, `BATCH_SIZE`, `HIDDEN_DIM`, and `OUTPUT_ROOT`.

Each run saves `config.json`, `best_model.pt`, `history.csv`, `metrics.json`, and `predictions.npz` under `outputs/`. The prediction archive contains forecasts, ground truth, and forecast origins.

## Data

Each dataset is stored as a time-by-region series with a corresponding adjacency matrix.

| Dataset    | Time Series             | Adjacency Matrix      |
| ---------- | ----------------------- | --------------------- |
| US-Regions | `region785.txt`       | `region_adj.txt`    |
| US-States  | `state360.txt`        | `state_adj.txt`     |
| AU-COVID   | `australia-covid.txt` | `australia_adj.txt` |
| JP-COVID   | `japan_covid.txt`     | `japan_adj.txt`     |

## Acknowledgment

We thank the open-source implementations of [STDDE](https://github.com/jeongwhanchoi/STDDE) and [EARTH](https://github.com/GuanchengWan/EARTH), which informed this project.
