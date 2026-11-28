# EXALT: exact arrival-clocked liquid time-constant networks for flow intrusion detection

Code for the manuscript *"Exact Arrival-Clocked Integration and Stiffness Analysis of Liquid Time-Constant Networks for Leakage-Controlled Flow Intrusion Detection"*.

EXALT is a liquid time-constant (LTC) recurrent cell. Each host-pair flow stream is integrated exactly over its measured inter-arrival gaps: the gate is frozen over each interval, so the state follows an exponential update over a per-neuron warped horizon. Alerts come from a split-conformal benign test that fixes the false-alarm rate. The repository also contains the explicit Euler, semi-implicit and RK4 LTC updates, eleven baselines and the full evaluation protocol.

## Files

All files sit in one folder.

| File | Purpose |
|---|---|
| `download_data.sh` | Downloads the corrected CIC-IDS2017 flows, the original CIC-IDS2017 labelled flows (used only to recover start hours) and the UNSW-NB15 full records from Hugging Face |
| `prep_cic.py` | Recovers sub-second start times for the corrected CIC-IDS2017 flows, maps labels to families, removes identifiers and testbed fingerprints |
| `prep_unsw.py` | Builds the UNSW-NB15 flow table, removes identifiers, TTL fields and TCP base sequence numbers |
| `segments.py`, `build_segments.py` | Host-pair streams, five-minute time-block splits (60/10/10/20), segments of 32 records, normalization |
| `models.py` | EXALT / LTC cell (exact, semi-implicit, explicit Euler, RK4; unit-step or arrival clock), CfC, ODE-RNN, neural CDE, LSTM, GRU, transformer |
| `train.py` | Logit-adjusted training, early stopping, LightGBM baseline with causal context features (GPU used when present) |
| `evaluate.py` | Metrics, conformal alerting and unknown queue, test-time perturbations, block bootstrap, Holm correction |
| `run.py` | Experiment runner (main comparison, ablations, leave-one-family-out, sensitivity) |
| `analysis.py`, `sig.py`, `condition_analysis.py`, `figs2.py`, `fig_arch.py`, `latency.py` | Tables, significance tests, onset and gap analysis, figures, per-record latency |
| `run_all.sh` | End-to-end reproduction |
| `EXALT_Colab.ipynb` | The same pipeline as a single Colab notebook (free tier, CPU or T4) |
| `results_*.json` | Results reported in the paper: `results_main_table.json`, `results_significance.json`, `results_conditions.json`, `results_latency.json`, `results_datastats.json`, and `results_all_runs.json` (all 157 individual runs) |
| `fig*.png` | The eight figures of the paper |

## Quick start

```bash
pip install -r requirements.txt
QUICK=1 ./run_all.sh        # one seed, five models, about 30 min on two CPU cores
./run_all.sh                # full study: three seeds, 12 models, ablations, LOAFO, sensitivity
```

Or open `EXALT_Colab.ipynb` in Google Colab and run all cells (`QUICK = True` by default).

Run a single model:

```bash
NT=2 python run.py cic m exalt 0,1,2 --robust      # dataset, tag, model(s), seeds
NT=2 python run.py unsw loafo_Worms exalt 0 --holdout Worms
```

Model keys: `exalt`, `ltc_semi_fixed`, `ltc_euler_fixed`, `ltc_rk4_fixed`, `ltc_exp_fixed`, `cfc`, `odernn`, `ncde`, `gru`, `lstm`, `transformer`, `lgbm`. Ablations: `exalt_semi`, `exalt_euler`, `exalt_nowarp`, `exalt_nogap`, `exalt_single`, `exalt_nodelta`.

## Main results (test flows, mean ± s.d. over three seeds)

| Model | CIC-IDS2017 macro-F1 | UNSW-NB15 macro-F1 | µs per record |
|---|---|---|---|
| EXALT | 0.905 ± 0.039 | 0.559 ± 0.016 | 126 |
| LTC semi-implicit, unit step | 0.905 ± 0.029 | 0.573 ± 0.002 | 123 |
| LTC explicit Euler, unit step | 0.899 ± 0.038 | 0.556 ± 0.013 | 120 |
| LTC RK4, unit step | 0.870 ± 0.076 | 0.562 ± 0.012 | 280 |
| CfC | 0.951 ± 0.007 | 0.572 ± 0.009 | 127 |
| GRU | 0.937 ± 0.050 | 0.559 ± 0.013 | 119 |
| LightGBM | 0.992 ± 0.003 | 0.622 ± 0.003 | – |

Further findings:

- At a conformal alert level of 1%, the empirical benign false-alarm rate is 0.44% to 1.14% for every model.
- Explicit Euler with the arrival-clocked horizon diverges in 6 of 6 runs.
- Fixed-step RK4 is the slowest LTC update at the onset of attack runs.
- Feature noise (standard deviation 0.2) costs LightGBM 0.172 (CIC-IDS2017) and 0.299 (UNSW-NB15) macro-F1, against at most 0.070 for the neural models.

## Data

The scripts download the data automatically; nothing is redistributed here.

- **Corrected CIC-IDS2017** (Engelen et al., 2021): mirror `bvk/CICIDS-2017`. This mirror stores only minutes, seconds and tenths of each start time. `prep_cic.py` recovers the hour by joining on the unordered five-tuple and start minute with the original `GeneratedLabelledFlows` (`bencorn/CICIDS2017`), which matches 99.6% to 99.9% of flows per day.
- **UNSW-NB15** full records (Moustafa and Slay, 2015): `research-simulation26/unsw-nb15-parquet`.

## Requirements

Python 3.10+, about 6 GB RAM for the CIC-IDS2017 preparation step. A GPU is optional.

## License

MIT (see `LICENSE`).
