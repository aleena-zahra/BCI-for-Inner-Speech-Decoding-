# Voice: EEG Inner Speech Analysis

Voice is a Python library and Streamlit dashboard for loading event-labeled BIDS
EEG, preprocessing trials, extracting temporal/spectral features, training
classifiers, and inspecting held-out model representations. The dashboard is
the interface to reusable functionality in `src/voice`; it does not implement
a separate analysis pipeline. Cross-language transfer is outside the project
scope.

## Install and run

From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[ui,dev]"
voice-ui
```

The Voice dashboard provides these library-backed pages:

1. **Dataset collection** — upload a BIDS ZIP or load a local BIDS folder; inspect trials, subjects, channels, labels, and recordings.
2. **EEG preprocessing** — configure filtering, notch frequency, resampling, epoch window, common-average reference, baseline handling, and optional amplitude rejection; compare PSD before and after.
3. **Feature extraction and patching** — configure overlapping patches and RevIN, and inspect spectral band summaries.
4. **Decoding models** — train CSP + SVM, EEGNet, or EEGConformer with trial holdout or leave-one-subject-out evaluation.
5. **Latent analysis and interpretability** — view PCA/t-SNE/UMAP projections and clustering metrics, plus EEGNet channel sensitivity or Conformer attention summaries.

EEGNet and EEGConformer require PyTorch. UMAP is also optional:

```powershell
python -m pip install -e ".[ui,dev,deep-learning]"
```

## Data requirements

The BIDS loader supports event-labeled EEG in `.bdf`, `.set`, `.fif`, or
`.vhdr` recordings. Event labels must be present in a matching `events.tsv` or
usable recording annotations. It will not invent labels for unlabeled data.
The current loader also requires consistent channel names/order and sampling
rate across runs in one dataset. CSV-only and MATLAB archives are not accepted
by this BIDS ingestion path.

## Development checks

```powershell
python -m pytest
```

The neural model tests require the optional PyTorch dependency.

## Merged POC preprocessing and interpretation

In **Preprocessing**, choose **POC literature FIR** for the 0.5–100 Hz,
250 Hz resampling, CAR, and per-channel z-score profile. Cutoffs and the
event-relative interval remain configurable. Optional amplitude rejection is
measured in microvolts before normalization. The before/after PSD plots show
the actual transformed trials.

ICA only removes explicitly reviewed components. Review the preview
decomposition on the Preprocessing page, then review and save exclusions
separately for each training fold in **Training**. Evaluation fits ICA on the
training subset and applies that fitted decomposition to validation/test data.
Unreviewed folds do not exclude components. The preview's component indices
are not reused across different decompositions.

**Interpretability** supports coloring held-out embeddings by word class or
subject, class/subject silhouettes, intra/inter-class distance, EEGNet
class-specific input-gradient sensitivity, and Conformer layer/head attention
with event-relative patch timing. The subject silhouette is N/A for a fold
with only one subject; these views do not prove causal or semantic decoding.

See [the merged pipeline API and limitations](docs/poc_pipeline_merge.md) for
continuous MNE Raw/events processing and library examples.

---

## POC 2.0 — Full-Stack NeuroTech Dashboard (`POC_2.0/`)

In addition to the core Streamlit app (`voice-ui`), `POC_2.0/` provides a decoupled **full-stack web workbench** built directly on top of `src/voice` (without modifying the original `POC/`):

- **Frontend UI (`POC_2.0/server/public/index.html` + React/TypeScript/Tailwind source in `POC_2.0/client/`):** Editorial multi-stage dashboard with collapsible icon-rail sidebar, interactive HiDPI Canvas visualizations, and browser Web Speech API (TTS) output.
- **Backend API & Persistence (`POC_2.0/server/`):** Node.js API gateway (`standalone_server.mjs` for zero-dependency offline runs, plus `index.js` with Express + Mongoose for MongoDB when `MONGODB_URI` is set) that persists benchmark runs into a permanent Experiment Leaderboard.
- **Python ML Microservice (`POC_2.0/ml_service/main.py`):** FastAPI + Uvicorn service wrapping `src/voice` with auto-generated Swagger docs at `/docs`.

### Key Capabilities in POC 2.0
1. **Overview & Leaderboard:** Persistent comparison of all **7 registered models** (`CSP + SVM`, `EEGNet`, `EEGConformer`, `FBCNet`, `DiffE`, `LaBraM`, `EEGMamba`) against random chance, plus convergence curves and confusion matrix inspector.
2. **Stage 1 — Multi-Language Dataset Ingestion:** English, Spanish, and Chinese dataset slots supporting any local BIDS folder path or direct BIDS `.zip` upload, with signal health diagnostics, DC-centered multi-channel EEG waveforms, and class balance.
3. **Stage 2 — 9-Stage Signal DSP:** Zero-phase FIR bandpass (`0.5–100 Hz`), notch, resampling (`250 Hz`), CAR, FastICA (`0–30` components), `1.5–3.5s` IoI windowing, Z-score normalization, and side-by-side multi-channel Before/After PSD plots.
4. **Stage 3 — Patching & Spectra:** Overlapping temporal tokens (`P`, `S`), Welch Delta–Gamma band power chart, and per-channel STFT Time-Frequency Spectrogram with colorbar.
5. **Stage 4 — Unified SOTA Training:** Train any of the 7 models via `BaseEEGModel` with `Trial Holdout` or `LOSO`, configurable epochs, batch size, and learning rate, reporting Accuracy, Weighted F1, Precision, Recall, and Calibrated ECE.
6. **Stage 5 — Latent Lab & Clinical Safety Gate:** UMAP / t-SNE / PCA embeddings (Word vs. Subject Silhouette), input-gradient channel saliency, Conformer MHSA attention heatmap, and a live `tau` abstention threshold simulator (`[UNCLEAR / ABSTAIN]`).

### How to Run POC 2.0

**Prerequisites:** Python 3.9+ (with `voice` installed) and Node.js 18+.

1. Install the `voice` package and FastAPI microservice dependencies from the repository root:
   ```powershell
   python -m pip install -e ".[ui,deep-learning,dev]"
   python -m pip install -r POC_2.0/requirements.txt
   ```
2. Launch both services (one-click script on Windows):
   ```powershell
   .\POC_2.0\start_dashboard.ps1
   ```
   Or start manually in two terminals:
   ```powershell
   # Terminal 1 — FastAPI ML Microservice (port 8000)
   cd POC_2.0/ml_service
   uvicorn main:app --host 127.0.0.1 --port 8000

   # Terminal 2 — Node.js Gateway & Web Dashboard (port 5000)
   cd POC_2.0/server
   node standalone_server.mjs
   ```
3. Open the dashboard at **http://localhost:5000** (and FastAPI Swagger docs at **http://127.0.0.1:8000/docs**).

### Cloud Deployment (Free Public HTTPS URL — No Localhost Needed)

Because PyTorch + MNE require >1 GB RAM (beyond Vercel's 250 MB serverless limit), the repository includes a root `Dockerfile` configured for **Hugging Face Spaces (Free 16 GB RAM Docker Space)** or any Docker host:

1. Create a free Space at [huggingface.co/new-space](https://huggingface.co/new-space) and select **Docker (Blank)** as the SDK.
2. Push or mirror this repository to your Space (or link it via GitHub Actions) — Hugging Face automatically builds `Dockerfile` and serves **POC 2.0** live on port `7860` with a public HTTPS URL.
3. *(Optional)* Set `MONGODB_URI` in Space Secrets to persist experiment runs in MongoDB Atlas.


