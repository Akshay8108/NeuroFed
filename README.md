# NeuroFed — Federated MDD Detection Research Platform

Python · PyTorch · FastAPI · Federated Learning · LSTM · EEG · Explainable AI

A research prototype implementing sample-weighted FedAvg, a temporal/spectral EEG LSTM, optional synchronized auxiliary modality input, model evaluation, and a browser dashboard. **Not a diagnostic device. All included demonstrations use artificial signals, not patient data.** No real MODMA accuracy is claimed.

## Run locally

Python 3.11 recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m mdd.train --demo --rounds 5
uvicorn mdd.api:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000 for the dashboard or http://localhost:8000/docs for API documentation. Click **Run synthetic inference** to see an artificial waveform, classifier scores, and channel importance. The demo trains three clients and evaluates a distinct fourth site's subjects. It learns deliberately artificial patterns; results cannot be generalized to real EEG or MDD.

Docker alternative: `docker build -t neurofed . && docker run --rm -p 8000:8000 neurofed`.

## Architecture

```
Client A local EEG -> local LSTM training -> parameters + sample count --\
Client B local EEG -> local LSTM training -> parameters + sample count ----> FedAvg coordinator
Client C local EEG -> local LSTM training -> parameters + sample count --/         |
                         <---------------- global weights ------------------------+
                                  Global model -> held-out evaluation
                                  Demo checkpoint -> FastAPI -> dashboard / XAI
```

FedAvg computes each floating tensor as the sample-count-weighted mean. The coordinator does not receive raw windows in the aggregation interface. Clients are simulated in one process, not independent networked hospitals; model updates can leak information. No differential privacy, secure aggregation, cryptography or formal privacy guarantee is implemented. Do not claim those features.

The default model combines time-domain and FFT-magnitude LSTM streams. These are two **views of EEG**, not two independent modalities. The optional `--aux-dim` stream accepts aligned auxiliary sequences (for example audio features) for multimodal fusion; no real audio alignment or multimodal MODMA experiment is supplied. An artificial auxiliary stream can be exercised with `--demo --aux-dim 4`.

## MODMA integration

Dataset sources: [official MODMA portal](https://modma.lzu.edu.cn/data/index/), [UK Data Service record](https://reshare.ukdataservice.ac.uk/854301/), [dataset paper](https://doi.org/10.1038/s41597-022-01211-x). The corpus contains 128-channel EEG, three-channel EEG and speech recordings. Obtain access and comply with its terms; data are not redistributed here. Use one EEG acquisition protocol consistently. Choose channels in documented order; perform protocol-appropriate filtering, artifact rejection, resampling and electrode alignment before converting to local `.npy` recordings (time × channel). Map labels from official metadata, not guesses from filenames.

Create a local CSV `subject_id,site,label,path` with pseudonymous subject IDs, binary research labels (0 control, 1 MDD), site names for simulated training clients and `holdout` for test subjects. Split at subject level before windowing, ensure both classes are represented, and avoid tuning against the test set. For example:

```csv
subject_id,site,label,path
s001,site_a,0,local/s001.npy
s002,site_b,1,local/s002.npy
s003,holdout,0,local/s003.npy
```

Run using a **new empty directory** for converted partitions:

```bash
python -m mdd.train --manifest local/manifest.csv --data data/modma --output artifacts/modma --channels 3 --rounds 10 --epochs 2 --window 128
```

For preprocessed auxiliary modalities, prepare per-client `.npz` files with `eeg` (N,T,C), `labels` (N,), `subject_ids` (N,), optional `aux` (N,T2,A). Place test data in `holdout.npz`. Supply `--aux-dim A` with matching data and omit `--manifest`. The trainer checks that no subject appears in multiple partitions. Holdout metrics are at the window level; clinical research also needs subject-level metrics, confidence intervals, nested validation and external replication. The public inference API deliberately refuses real-data checkpoints. Real-data evaluation is local only.

## API

- `GET /health` — checkpoint availability
- `GET /api/report` — training rounds and evaluation report
- `POST /api/predict` — synthetic checkpoint inference with EEG arrays and optional auxiliary arrays; returns two model scores and normalized channel attribution
- `GET /docs` — interactive OpenAPI reference

Gradient × input attribution summarizes absolute sensitivity by channel for the predicted class; it does not establish clinical significance or causality.

## Tests and limitations

`python -m pytest -q` checks FedAvg, LSTM fusion, attribution, subject isolation, end-to-end synthetic training and API behavior. GitHub Actions configuration included. Actual MODMA preprocessing, training, external validation, secure cross-site networking, authentication and production hosting have not been completed. Public deployment should only contain synthetic assets and enforce request-size/rate limits. Never commit personal EEG, credentials or trained real-data checkpoints.
