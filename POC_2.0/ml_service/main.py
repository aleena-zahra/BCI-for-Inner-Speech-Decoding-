"""FastAPI ML Microservice wrapping src/voice for the MERN Dashboard.

Runs independently in f:/FYP/09_VOICE_MERN_Dashboard/ml_service without
modifying 01_GitHub_Codebase_VOICE or POC/.
"""

from __future__ import annotations

import gc
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Resolve the repository's src/ directory portably (works on any machine)
VOICE_SRC = Path(__file__).resolve().parents[2] / "src"
if str(VOICE_SRC) not in sys.path:
    sys.path.insert(0, str(VOICE_SRC))

from voice.data.loader import extract_bids_archive, scan_bids_eeg_dataset
from voice.data.trials import EEGTrials, load_bids_trials
from voice.evaluation.calibration import SafetyCalibrator
from voice.evaluation.features import MultiBandCSPExtractor
from voice.evaluation.interpretability import eegnet_channel_saliency
from voice.evaluation.latent_space import LatentSpaceAuditor
from voice.models.base import MODEL_REGISTRY, list_deep_models
from voice.models.training import evaluate_deep_model
from voice.pipeline import InnerSpeechPipeline
from voice.preprocessing.pipeline import EEGPreprocessor

app = FastAPI(title="V.O.I.C.E. ML Microservice", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_BIDS_PATH = ""

# In-memory active dataset & trained model state for low-latency UI queries
STATE: dict[str, Any] = {
    "active_language": "English",
    "datasets": {},      # language -> {"path": str, "trials": EEGTrials, "summary": dict}
    "dataset_path": None,
    "trials": None,
    "processed": None,  # {signals, labels, subjects, sfreq, settings}
    "last_trained": {},  # run_id -> {model, kind, result, logits, labels, classes, test_signals}
}


class LoadDatasetRequest(BaseModel):
    path: str = DEFAULT_BIDS_PATH
    language: str = "English"
    use_demo_if_missing: bool = False


class SelectLanguageRequest(BaseModel):
    language: str = "English"


class PreprocessRequest(BaseModel):
    l_freq: float = 0.5
    h_freq: float = 100.0
    notch_freq: float = 50.0
    target_sfreq: float = 250.0
    t_start: float = 1.5
    t_end: float = 3.5
    car: bool = True
    ica_components: int = 15
    zscore: bool = True


class FeaturesRequest(BaseModel):
    patch_len: int = 25
    stride: int = 6
    channel_index: int = 0


class TrainRequest(BaseModel):
    model_name: str
    strategy: str = "trial"
    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 1e-3
    target_sfreq: float = 250.0
    l_freq: float = 0.5
    h_freq: float = 40.0
    use_revin: bool = False


class AuditRequest(BaseModel):
    run_id: str
    method: str = "UMAP"


class SimulateRequest(BaseModel):
    run_id: str
    trial_index: int = 0
    tau: float = 0.65


def _generate_demo_trials() -> EEGTrials:
    """Fast synthetic 4-class multi-subject EEG dataset for instant offline testing."""
    rng = np.random.default_rng(42)
    n_trials, n_ch, n_time = 96, 16, 256
    ch_names = tuple(
        ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "C3", "C4", "Cz", "P3", "P4", "Pz", "T7", "T8", "O1", "O2"]
    )
    t = np.linspace(0, 1.0, n_time, dtype=np.float32)
    labels = np.tile([1, 2, 3, 4], n_trials // 4)
    subjects = np.repeat(["sub-01", "sub-02", "sub-03"], n_trials // 3)
    signals = rng.normal(0, 8.0, size=(n_trials, n_ch, n_time)).astype(np.float32)
    # Inject subtle class-dependent rhythmic components (mu/beta/gamma)
    freqs = {1: 10.0, 2: 18.0, 3: 26.0, 4: 34.0}
    for i in range(n_trials):
        f = freqs[int(labels[i])]
        signals[i, :4] += (4.5 * np.sin(2 * np.pi * f * t)).astype(np.float32)
    return EEGTrials(
        signals=signals,
        labels=labels,
        subjects=subjects,
        runs=np.repeat("demo_run", n_trials),
        label_names=("Four", "Six", "Ten", "Three"),
        channel_names=ch_names,
        sfreq=256.0,
    )


def _summarize_trials(trials: EEGTrials, source_path: str) -> dict[str, Any]:
    sig = trials.signals
    # Signal health metrics
    ch_stds = np.std(sig, axis=(0, 2))
    ch_max = np.max(np.abs(sig), axis=(0, 2))
    flat_channels = [trials.channel_names[i] for i, s in enumerate(ch_stds) if s < 1e-4]
    noisy_channels = [trials.channel_names[i] for i, m in enumerate(ch_max) if m > 300.0]

    # Sample waveform preview (first 6 channels, DC-centered so raw oscillations are clearly visible)
    n_preview_ch = min(6, sig.shape[1])
    step = max(1, sig.shape[2] // 140)
    ch_means = np.mean(sig[0, :n_preview_ch, :], axis=1)
    waveforms = []
    for t_idx in range(0, sig.shape[2], step):
        row: dict[str, Any] = {"t": round(t_idx / float(trials.sfreq), 3)}
        for c_idx in range(n_preview_ch):
            row[trials.channel_names[c_idx]] = round(float(sig[0, c_idx, t_idx] - ch_means[c_idx]), 2)
        waveforms.append(row)

    # Class distribution
    class_counts = []
    for idx, name in enumerate(trials.label_names, start=1):
        class_counts.append({"name": name, "count": int(np.sum(trials.labels == idx))})

    trial_duration_sec = round(float(sig.shape[2]) / float(trials.sfreq), 2)
    total_duration_sec = round(trial_duration_sec * float(sig.shape[0]), 1)
    unique_runs = sorted(set(trials.runs.tolist()))

    return {
        "source_path": source_path,
        "n_trials": int(sig.shape[0]),
        "n_channels": int(sig.shape[1]),
        "n_timepoints": int(sig.shape[2]),
        "trial_duration_sec": trial_duration_sec,
        "total_duration_sec": total_duration_sec,
        "recordings": unique_runs,
        "n_recordings": len(unique_runs),
        "n_subjects": int(len(set(trials.subjects.tolist()))),
        "subjects": sorted(set(trials.subjects.tolist())),
        "sfreq": float(trials.sfreq),
        "classes": list(trials.label_names),
        "channel_names": list(trials.channel_names),
        "preview_channels": list(trials.channel_names[:n_preview_ch]),
        "class_counts": class_counts,
        "health": {
            "flat_channels": len(flat_channels),
            "noisy_channels": len(noisy_channels),
            "mean_std_uv": round(float(np.mean(ch_stds)), 2),
            "status": "Optimal" if len(flat_channels) == 0 else "Review",
        },
        "waveforms": waveforms,
    }


@app.get("/ml/health")
def health():
    return {"status": "ok", "dataset_loaded": STATE["trials"] is not None}


@app.get("/ml/models")
def get_models():
    deep_names = list_deep_models()
    models = [
        {
            "name": "CSP + SVM",
            "category": "Classical",
            "description": "Multi-band Common Spatial Patterns with Linear SVM",
        }
    ]
    for name in deep_names:
        spec = MODEL_REGISTRY[name]
        models.append(
            {
                "name": spec.name,
                "category": "Foundation" if spec.name in {"LaBraM", "EEGMamba"} else "Deep Learning",
                "description": spec.description,
            }
        )
    return {"models": models}


@app.post("/ml/dataset/load")
def load_dataset(req: LoadDatasetRequest):
    try:
        target = Path(req.path).expanduser()
        if req.use_demo_if_missing and not target.exists():
            trials = _generate_demo_trials()
            source = "Synthetic Multi-Subject Benchmark (Demo)"
        elif req.path == "__DEMO__":
            trials = _generate_demo_trials()
            source = "Synthetic Multi-Subject Benchmark (Demo)"
        else:
            if not target.exists():
                raise HTTPException(status_code=404, detail=f"Dataset path not found: {req.path}")
            manifest = scan_bids_eeg_dataset(target)
            if not manifest:
                raise HTTPException(status_code=400, detail="No supported BIDS EEG files found.")
            trials = load_bids_trials(target)
            source = str(target.resolve())

        summary = _summarize_trials(trials, source)
        summary["language"] = req.language
        STATE["datasets"][req.language] = {"path": source, "trials": trials, "summary": summary}
        STATE["active_language"] = req.language
        STATE["trials"] = trials
        STATE["dataset_path"] = source
        STATE["processed"] = None
        summary["loaded_languages"] = list(STATE["datasets"].keys())
        return summary
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ml/dataset/select-language")
def select_language(req: SelectLanguageRequest):
    slot = STATE["datasets"].get(req.language)
    if not slot:
        raise HTTPException(status_code=404, detail=f"No dataset loaded in the {req.language} slot yet.")
    STATE["active_language"] = req.language
    STATE["trials"] = slot["trials"]
    STATE["dataset_path"] = slot["path"]
    STATE["processed"] = None
    out = dict(slot["summary"])
    out["loaded_languages"] = list(STATE["datasets"].keys())
    return out


class LoadZipPathRequest(BaseModel):
    zip_path: str
    language: str = "English"


UPLOAD_JOBS: dict[str, dict[str, Any]] = {}
_UPLOAD_JOBS_LOCK = threading.Lock()


def _load_zip_archive_sync(archive_path: Path, language: str) -> dict[str, Any]:
    """Extract a saved BIDS ZIP archive on disk, load trials, and clean up temp files."""
    upload_dir = archive_path.parent
    try:
        if not archive_path.is_file() or archive_path.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded ZIP file is missing or empty.")

        # Free previous state in the target slot before allocating new epoch tensors
        # so 512 MB cloud containers do not hold two large recordings at once.
        STATE["processed"] = None
        STATE["datasets"].pop(language, None)
        if STATE["active_language"] == language:
            STATE["trials"] = None
        gc.collect()

        extract_dir = upload_dir / f"extracted_{uuid4().hex[:8]}"
        extracted_root = extract_bids_archive(archive_path, extract_dir)
        archive_path.unlink(missing_ok=True)

        manifest = scan_bids_eeg_dataset(extracted_root)
        if not manifest:
            raise HTTPException(
                status_code=400,
                detail="No valid BIDS EEG recordings found inside ZIP (check that .bdf files are real data, not 211-byte Git-Annex pointers).",
            )
        trials = load_bids_trials(extracted_root)
        source = f"{language} ZIP ({len(manifest)} recordings)"
        summary = _summarize_trials(trials, source)
        summary["language"] = language
        STATE["datasets"][language] = {"path": source, "trials": trials, "summary": summary}
        STATE["active_language"] = language
        STATE["trials"] = trials
        STATE["dataset_path"] = source
        STATE["processed"] = None
        summary["loaded_languages"] = list(STATE["datasets"].keys())
        return summary
    finally:
        shutil.rmtree(upload_dir, ignore_errors=True)
        gc.collect()


@app.post("/ml/dataset/load-zip-path")
def load_dataset_zip_path(req: LoadZipPathRequest):
    """Extract and load a BIDS .zip already streamed to disk by the Node.js gateway."""
    try:
        archive_path = Path(req.zip_path).expanduser().resolve()
        return _load_zip_archive_sync(archive_path, req.language)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/ml/dataset/load-zip-path-async")
def load_dataset_zip_path_async(req: LoadZipPathRequest):
    """Start background ZIP extraction & loading so reverse proxies never hit HTTP timeouts."""
    archive_path = Path(req.zip_path).expanduser().resolve()
    if not archive_path.is_file() or archive_path.stat().st_size == 0:
        raise HTTPException(status_code=400, detail="Uploaded ZIP file is missing or empty.")

    job_id = uuid4().hex
    with _UPLOAD_JOBS_LOCK:
        UPLOAD_JOBS[job_id] = {"status": "running", "stage": f"Extracting & loading {req.language} BIDS ZIP..."}

    def _worker():
        try:
            summary = _load_zip_archive_sync(archive_path, req.language)
            with _UPLOAD_JOBS_LOCK:
                UPLOAD_JOBS[job_id] = {"status": "done", "summary": summary}
        except HTTPException as exc:
            with _UPLOAD_JOBS_LOCK:
                UPLOAD_JOBS[job_id] = {"status": "error", "detail": exc.detail, "status_code": exc.status_code}
        except Exception as exc:
            with _UPLOAD_JOBS_LOCK:
                UPLOAD_JOBS[job_id] = {"status": "error", "detail": str(exc), "status_code": 400}

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.get("/ml/dataset/upload-status/{job_id}")
def get_upload_job_status(job_id: str):
    """Poll background BIDS ZIP loading status."""
    with _UPLOAD_JOBS_LOCK:
        job = UPLOAD_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Upload job not found or expired.")
        if job["status"] != "running":
            return UPLOAD_JOBS.pop(job_id)
        return dict(job)


@app.post("/ml/dataset/upload-zip")
async def upload_dataset_zip(request: Request, language: str = "English"):
    """Stream raw BIDS .zip bytes to disk, extract safely via voice.data.loader, and load trials."""
    upload_root = Path(__file__).resolve().parent.parent / "server" / "data" / "uploads" / uuid4().hex
    try:
        upload_root.mkdir(parents=True, exist_ok=True)
        archive_path = upload_root / "dataset.zip"
        total_bytes = 0
        with archive_path.open("wb") as fh:
            async for chunk in request.stream():
                if chunk:
                    fh.write(chunk)
                    total_bytes += len(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Empty ZIP file uploaded.")
        return await run_in_threadpool(_load_zip_archive_sync, archive_path, language)
    except HTTPException:
        raise
    except Exception as exc:
        shutil.rmtree(upload_root, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ml/preprocess")
def run_preprocess(req: PreprocessRequest):
    trials: EEGTrials | None = STATE["trials"]
    if trials is None:
        raise HTTPException(status_code=400, detail="Load a dataset in Stage 1 first.")
    try:
        from scipy.signal import welch

        raw_sig = trials.signals
        raw_sfreq = float(trials.sfreq)
        duration = raw_sig.shape[2] / raw_sfreq
        eff_sfreq = min(float(req.target_sfreq), raw_sfreq)
        eff_h = min(float(req.h_freq), eff_sfreq / 2.0 - 1.0)
        t_start = max(0.0, min(float(req.t_start), duration - 0.2))
        t_end = max(t_start + 0.2, min(float(req.t_end), duration))

        # Before PSD (multi-channel, averaged across trials)
        f_b, p_b = welch(raw_sig[: min(16, len(raw_sig))], fs=raw_sfreq, nperseg=min(512, raw_sig.shape[2]), axis=-1)
        psd_b_ch = np.mean(10 * np.log10(np.maximum(p_b, 1e-12)), axis=0)  # (C, F)

        ica_n = int(req.ica_components) if int(req.ica_components) >= 2 else None
        if ica_n is not None:
            ica_n = min(ica_n, raw_sig.shape[1] - 1)

        processor = EEGPreprocessor(
            sfreq=raw_sfreq,
            target_sfreq=eff_sfreq,
            lowcut=float(req.l_freq),
            highcut=eff_h,
            notch_freq=float(req.notch_freq) if req.notch_freq < eff_sfreq / 2.0 else None,
            t_start=t_start,
            t_end=t_end,
            common_average_reference=req.car,
            filter_method="fir",
            ica_components=ica_n,
            zscore=req.zscore,
        )
        clean_sig, clean_labels, kept = processor.fit_transform_with_indices(raw_sig, trials.labels)
        clean_subjects = trials.subjects[kept]

        # After PSD (multi-channel, averaged across trials)
        f_a, p_a = welch(clean_sig[: min(16, len(clean_sig))], fs=eff_sfreq, nperseg=min(512, clean_sig.shape[2]), axis=-1)
        psd_a_ch = np.mean(10 * np.log10(np.maximum(p_a, 1e-12)), axis=0)  # (C, F)

        f_limit = min(120.0, eff_sfreq / 2.0)
        mask_b = f_b <= f_limit
        mask_a = f_a <= f_limit
        step_b = max(1, int(np.sum(mask_b)) // 60)
        step_a = max(1, int(np.sum(mask_a)) // 60)

        # Pick up to 16 evenly spaced channels for crisp multi-channel PSD overlay + mean curve
        ch_step = max(1, psd_b_ch.shape[0] // 16)
        b_freqs = [round(float(v), 1) for v in f_b[mask_b][::step_b]]
        a_freqs = [round(float(v), 1) for v in f_a[mask_a][::step_a]]
        b_channels = [[round(float(v), 2) for v in ch[mask_b][::step_b]] for ch in psd_b_ch[::ch_step]]
        a_channels = [[round(float(v), 2) for v in ch[mask_a][::step_a]] for ch in psd_a_ch[::ch_step]]
        b_mean = [round(float(v), 2) for v in np.mean(psd_b_ch, axis=0)[mask_b][::step_b]]
        a_mean = [round(float(v), 2) for v in np.mean(psd_a_ch, axis=0)[mask_a][::step_a]]

        STATE["processed"] = {
            "signals": clean_sig,
            "labels": clean_labels,
            "subjects": clean_subjects,
            "sfreq": eff_sfreq,
            "settings": req.model_dump(),
        }
        return {
            "language": STATE["active_language"],
            "shape": list(clean_sig.shape),
            "kept_trials": int(len(clean_sig)),
            "dropped_trials": int(len(raw_sig) - len(clean_sig)),
            "sfreq": eff_sfreq,
            "ica_components": ica_n or 0,
            "highcut": round(eff_h, 1),
            "psd_before_multi": {"freqs": b_freqs, "channels": b_channels, "mean": b_mean},
            "psd_after_multi": {"freqs": a_freqs, "channels": a_channels, "mean": a_mean},
            "psd_before": [{"hz": f, "db": d} for f, d in zip(b_freqs, b_mean)],
            "psd_after": [{"hz": f, "db": d} for f, d in zip(a_freqs, a_mean)],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ml/features")
def extract_features_stage(req: FeaturesRequest):
    proc = STATE["processed"]
    trials: EEGTrials | None = STATE["trials"]
    if proc is None and trials is None:
        raise HTTPException(status_code=400, detail="Load a dataset first.")
    try:
        from scipy.signal import stft, welch

        sig = proc["signals"] if proc is not None else trials.signals
        sfreq = float(proc["sfreq"]) if proc is not None else float(trials.sfreq)
        ch_names = list(trials.channel_names) if trials is not None else [f"Ch{i}" for i in range(sig.shape[1])]
        n_trials, n_ch, n_time = sig.shape
        patch_len = max(4, min(int(req.patch_len), n_time))
        stride = max(1, int(req.stride))
        n_patches = max(1, (n_time - patch_len) // stride + 1)

        # Match POC SpectralFeatureExtractor: Welch PSD (nperseg=min(T, 128)) across ALL trials
        freqs, psd = welch(sig, fs=sfreq, nperseg=min(n_time, 128), axis=-1)
        mean_psd = np.mean(psd, axis=(0, 1))
        bands = [
            ("Delta", 0.5, 4.0),
            ("Theta", 4.0, 8.0),
            ("Alpha", 8.0, 13.0),
            ("Beta", 13.0, 30.0),
            ("Gamma", 30.0, min(100.0, sfreq / 2.0)),
        ]
        band_powers = []
        for label, lo, hi in bands:
            mask = (freqs >= lo) & (freqs <= hi)
            val = float(np.mean(mean_psd[mask])) if np.any(mask) else 0.0
            band_powers.append({"band": label, "range": f"{lo:g}-{hi:g} Hz", "power": round(val, 5)})

        # Match POC STFT Spectrogram: stft(nperseg=32, noverlap=28) -> smooth time resolution for Gamma bursts
        ch_idx = max(0, min(int(req.channel_index), n_ch - 1))
        nperseg = min(32, n_time)
        noverlap = max(0, min(28, nperseg - 2))
        f_s, t_s, Zxx = stft(sig[0, ch_idx], fs=sfreq, nperseg=nperseg, noverlap=noverlap)
        f_mask = f_s <= min(100.0, sfreq / 2.0)
        mag = np.abs(Zxx[f_mask])
        s_min, s_max = float(np.min(mag)), float(np.max(mag))
        S_norm = ((mag - s_min) / max(1e-8, s_max - s_min)).tolist()

        return {
            "n_trials": int(n_trials),
            "n_patches": int(n_patches),
            "token_dim": int(n_ch * patch_len),
            "patch_ms": round((patch_len / sfreq) * 1000.0, 1),
            "stride_ms": round((stride / sfreq) * 1000.0, 1),
            "sfreq": sfreq,
            "used_preprocessed": proc is not None,
            "channel_name": ch_names[ch_idx],
            "channel_names": ch_names,
            "band_powers": band_powers,
            "spectrogram": {
                "freqs": [round(float(v), 1) for v in f_s[f_mask]],
                "times": [round(float(v), 2) for v in t_s],
                "max_mag": round(s_max, 4),
                "matrix": S_norm,
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ml/train")
def train_model(req: TrainRequest):
    trials: EEGTrials | None = STATE["trials"]
    if trials is None:
        raise HTTPException(status_code=400, detail="Load a dataset before training.")

    t0 = time.perf_counter()
    try:
        effective_sfreq = min(float(req.target_sfreq), float(trials.sfreq))
        duration = trials.signals.shape[2] / float(trials.sfreq)
        preprocessor = EEGPreprocessor(
            sfreq=float(trials.sfreq),
            target_sfreq=effective_sfreq,
            lowcut=req.l_freq,
            highcut=min(req.h_freq, effective_sfreq / 2.0 - 1.0),
            t_start=0.0,
            t_end=duration,
            common_average_reference=True,
            zscore=True,
        )

        if req.model_name == "CSP + SVM":
            extractor = MultiBandCSPExtractor(n_components=4, sfreq=effective_sfreq)
            pipeline = InnerSpeechPipeline(preprocessor=preprocessor, feature_extractor=extractor)
            if req.strategy == "loso":
                res = pipeline.evaluate_leave_one_subject_out(trials.signals, trials.labels, trials.subjects)
            else:
                res = pipeline.evaluate_trial_holdout(trials.signals, trials.labels, trials.subjects)
            history = []
            ece_before, ece_after, gated_acc, abstention_rate = None, None, None, None
            logits_np = None
            model_obj = None
            test_signals = None
            features = np.asarray(res["features"])
            y_true = np.asarray(res["y_true"])
            subjects = np.asarray(res["subjects"])
        else:
            res = evaluate_deep_model(
                trials.signals,
                trials.labels,
                trials.subjects,
                model_name=req.model_name,
                strategy=req.strategy,
                epochs=int(req.epochs),
                batch_size=int(req.batch_size),
                use_revin=req.use_revin,
                sfreq=effective_sfreq,
                channel_names=trials.channel_names,
                preprocessor=preprocessor,
            )
            fold_key = "trial holdout" if req.strategy == "trial" else list(res["models"].keys())[0]
            model_obj = res["models"][fold_key]
            test_signals = res["fold_test_signals"][fold_key]
            features = np.asarray(res["fold_latents"][fold_key])
            y_true = np.asarray(res["fold_true_labels"][fold_key])
            subjects = np.asarray(res["fold_test_subjects"][fold_key])
            history = res["histories"][fold_key]

            # Compute logits & SafetyCalibrator metrics on held-out test signals
            import torch

            model_obj.eval()
            with torch.no_grad():
                logits_t = model_obj(torch.as_tensor(test_signals, dtype=torch.float32))
                logits_np = logits_t.cpu().numpy()
                probs_before = torch.softmax(logits_t, dim=1).cpu().numpy()
            classes = list(res["classes"])
            y_idx = np.asarray([classes.index(int(v)) for v in y_true], dtype=int)
            cal = SafetyCalibrator(threshold=0.65)
            ece_before = float(cal.compute_ece(probs_before, y_idx)["ece"])
            cal.scaler.fit(logits_t.detach(), torch.as_tensor(y_idx, dtype=torch.long))
            with torch.no_grad():
                probs_after = torch.softmax(cal.scaler(logits_t), dim=1).cpu().numpy()
            ece_after = float(cal.compute_ece(probs_after, y_idx)["ece"])
            confs = np.max(probs_after, axis=1)
            preds_cal = np.argmax(probs_after, axis=1)
            accepted = confs >= 0.65
            abstention_rate = float(1.0 - np.mean(accepted))
            gated_acc = (
                float(np.mean(preds_cal[accepted] == y_idx[accepted]))
                if np.any(accepted)
                else float(res["accuracy"])
            )

        elapsed = round(time.perf_counter() - t0, 2)
        run_id = f"run_{int(time.time() * 1000)}"
        STATE["last_trained"][run_id] = {
            "model_name": req.model_name,
            "model": model_obj,
            "features": features,
            "y_true": y_true,
            "subjects": subjects,
            "test_signals": test_signals,
            "logits": logits_np,
            "classes": [int(c) for c in res["classes"]],
            "label_names": list(trials.label_names),
            "channel_names": list(trials.channel_names),
        }

        return {
            "run_id": run_id,
            "model_name": req.model_name,
            "strategy": req.strategy,
            "epochs": req.epochs,
            "batch_size": req.batch_size,
            "dataset": STATE["dataset_path"],
            "accuracy": round(float(res["accuracy"]), 4),
            "f1": round(float(res.get("f1", res["accuracy"])), 4),
            "precision": round(float(res.get("precision", res["accuracy"])), 4),
            "recall": round(float(res.get("recall", res["accuracy"])), 4),
            "chance_level": round(1.0 / max(1, len(res["classes"])), 4),
            "ece_before": round(ece_before, 4) if ece_before is not None else None,
            "ece_after": round(ece_after, 4) if ece_after is not None else None,
            "gated_accuracy": round(gated_acc, 4) if gated_acc is not None else None,
            "abstention_rate": round(abstention_rate, 4) if abstention_rate is not None else None,
            "duration_sec": elapsed,
            "confusion_matrix": np.asarray(res["confusion_matrix"]).tolist(),
            "classes": [trials.label_names[int(c) - 1] if int(c) - 1 < len(trials.label_names) else str(c) for c in res["classes"]],
            "per_subject_accuracy": res.get("per_subject_accuracy", {}),
            "history": history,
            "n_test_trials": int(len(y_true)),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ml/audit")
def audit_latent(req: AuditRequest):
    entry = STATE["last_trained"].get(req.run_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Run not found in active ML memory. Train a model first.")
    try:
        features = entry["features"]
        y_true = entry["y_true"]
        subjects = entry["subjects"]
        n_samples = len(features)
        perplexity = max(2, min(15, n_samples // 3))
        n_neighbors = max(2, min(15, n_samples - 1))

        audit = LatentSpaceAuditor.audit(
            features,
            y_true,
            subjects,
            method=req.method,
            perplexity=perplexity,
            n_neighbors=n_neighbors,
        )
        key = req.method.lower().replace("-", "")
        coords = audit["projections"][key]
        names = {i + 1: n for i, n in enumerate(entry["label_names"])}

        points = [
            {
                "x": round(float(coords[i, 0]), 4),
                "y": round(float(coords[i, 1]), 4),
                "word": names.get(int(y_true[i]), str(y_true[i])),
                "subject": str(subjects[i]),
            }
            for i in range(n_samples)
        ]

        saliency = []
        attention_matrix = None
        if entry["model"] is not None and entry["test_signals"] is not None:
            import torch

            imp = eegnet_channel_saliency(entry["model"], torch.as_tensor(entry["test_signals"][:16], dtype=torch.float32))
            top_idx = np.argsort(imp)[::-1][:12]
            saliency = [
                {"channel": entry["channel_names"][int(i)], "score": round(float(imp[int(i)]), 4)}
                for i in top_idx
            ]
            if hasattr(entry["model"], "attention_maps"):
                with torch.no_grad():
                    maps = entry["model"].attention_maps(
                        torch.as_tensor(entry["test_signals"][:4], dtype=torch.float32)
                    )
                    if maps:
                        # Average across batch & heads in last transformer layer -> (P, P)
                        attn = maps[-1].mean(dim=(0, 1)).cpu().numpy()
                        a_min, a_max = float(np.min(attn)), float(np.max(attn))
                        attention_matrix = ((attn - a_min) / max(1e-8, a_max - a_min)).tolist()

        return {
            "method": req.method,
            "points": points,
            "word_silhouette": audit["class_metrics"]["silhouette_score"],
            "subject_silhouette": audit["subject_metrics"]["silhouette_score"],
            "distance_ratio": audit["class_metrics"]["intra_inter_distance_ratio"],
            "saliency": saliency,
            "attention_matrix": attention_matrix,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ml/simulate")
def simulate_clinical_trial(req: SimulateRequest):
    entry = STATE["last_trained"].get(req.run_id)
    if not entry or entry["logits"] is None:
        raise HTTPException(status_code=404, detail="No calibrated deep model run available for simulation.")
    logits = entry["logits"]
    idx = int(req.trial_index) % len(logits)
    trial_logits = logits[idx : idx + 1]

    shifted = trial_logits - trial_logits.max(axis=1, keepdims=True)
    probs = (np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True))[0]
    top_idx = int(np.argmax(probs))
    confidence = float(probs[top_idx])
    accepted = confidence >= float(req.tau)

    classes = entry["classes"]
    names = {i + 1: n for i, n in enumerate(entry["label_names"])}
    class_labels = [names.get(int(c), str(c)) for c in classes]
    true_label = names.get(int(entry["y_true"][idx]), str(entry["y_true"][idx]))

    # Waveform snippet for that trial (channel 0)
    sig = entry["test_signals"][idx, 0]
    step = max(1, len(sig) // 80)
    trace = [{"t": i, "uv": round(float(sig[i]), 2)} for i in range(0, len(sig), step)]

    return {
        "trial_index": idx,
        "total_trials": int(len(logits)),
        "true_word": true_label,
        "predicted_word": class_labels[top_idx],
        "output_text": class_labels[top_idx] if accepted else "[UNCLEAR / ABSTAIN]",
        "accepted": accepted,
        "confidence": round(confidence, 4),
        "tau": float(req.tau),
        "probabilities": [
            {"word": class_labels[i], "prob": round(float(probs[i]), 4)}
            for i in range(len(class_labels))
        ],
        "trace": trace,
    }
