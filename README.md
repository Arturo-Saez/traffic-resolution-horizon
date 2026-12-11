# traffic-resolution-horizon

Controlled empirical study of temporal resolution and forecast horizon in traffic forecasting on Dutch motorway loop-detector data (NDW).

This repository contains the code for the paper:

> *Temporal Resolution and Forecast Horizon in Traffic Forecasting: A Controlled Empirical Study on Dutch Motorway Loop Detector Data* (ICAART).

<!--The follow-up work on whole motorway corridors is in a separate repository: [ndw-corridor-forecasting](https://github.com/TU_USUARIO/ndw-corridor-forecasting).-->

## Data

The study uses one NDW (Nationaal Dataportaal Wegverkeer) inductive-loop station:

| Item | Value |
|---|---|
| Station | `RWS01_MONIBAS_0011hrl0464ra` |
| Lanes | 2 |
| Measurements | Per-lane flow and time-mean speed, every minute |
| Years | 2021, 2022, 2024 and 2025 (until 25 November); 2023 is not part of the extraction |
| Timestamps | Local clock time (Europe/Amsterdam) |

The raw NDW exports (`intensiteit-snelheid-export` inside yearly zip files) are **not redistributed**.

<!-- TODO: describe how the exports were requested from NDW so that others can obtain the same files. -->

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A CUDA GPU is recommended for training. For NVIDIA Blackwell GPUs (RTX 50xx), install PyTorch built for CUDA 12.8:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

## Reproducing the paper

Run every command from the repository root, in this order. Each script documents its options with `--help`.

```bash
# 1. Extract and clean the station → datos/station_0011hrl0464ra_raw_clean.csv
python extract_station.py --zips path/to/ndw/*.zip

# 2. Main sweep: resolution × horizon, ablation, iso-horizon and baselines
python run_main_v4.py --mode verify
python run_main_v4.py --mode tune          # optional: main_v4_best_params.json is provided
python run_main_v4.py --mode sweep
python run_main_v4.py --mode ablation
python run_main_v4.py --mode iso
python run_main_v4.py --mode baselines
python summarize_main_v4.py

# 3. Common Physical Target (CPT) experiment
python run_cpt_v4.py --mode verify
python run_cpt_v4.py --mode tune           # optional: cpt_v4_best_params.json is provided
python run_cpt_v4.py --mode controlled
python run_cpt_v4.py --mode best
python run_cpt_v4.py --mode baselines
python stats_cpt.py --controlled cpt_controlled_v4_results.json --best cpt_best_v4_results.json --preds cpt_v4_preds --tag v4
python make_cpt_tex.py --tag v4
python run_ffill_sens.py                   # sensitivity of the zero-flow input-speed treatment

# 4. Data accounting, figures and tables → main_tex/ and cpt_tex/
python data_accounting_v4.py
python make_figs_v4.py
python make_main_tex.py
```

## Repository layout

| File | Role |
|---|---|
| `extract_station.py` | Extraction and cleaning of one station from the NDW exports |
| `data.py`, `data_v4.py` | Dataset construction: resolutions, targets, splits, imputation |
| `model.py`, `train.py`, `train_v4.py`, `metrics.py` | BiLSTM with attention, training loop and metrics |
| `run_main_v4.py`, `summarize_main_v4.py` | Main sweep, ablation, iso-horizon and baselines |
| `run_cpt_v4.py`, `stats_cpt.py`, `run_ffill_sens.py` | CPT experiment, statistical tests (Friedman, Wilcoxon, TOST, Diebold–Mariano) and sensitivity analysis |
| `data_accounting_v4.py`, `make_figs_v4.py`, `make_main_tex.py`, `make_cpt_tex.py` | Data accounting, figures, LaTeX tables and macros |
| `main_v4_best_params.json`, `cpt_v4_best_params.json` | Tuned hyperparameters |

<!-- ## Citation -->
<!-- TODO: add the BibTeX entry of the ICAART paper. -->

## License
MIT. Use it freely, adapt it to your workflow, and contribute back when you can.
NDW data are subject to NDW's own terms of use.

<!-- TODO: choose a licence for the code (e.g. MIT). NDW data are subject to NDW's own terms of use. -->

<!-- ## Contact -->
<!-- TODO: name, affiliation and e-mail. -->
