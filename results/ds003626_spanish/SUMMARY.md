# OpenNeuro `ds003626` (Spanish Inner Speech — Nieto et al., 2022) — Complete 7-Model Benchmark Summary

**Dataset:** Nieto et al. (2022), *Thinking out loud, an open-access EEG-based BCI dataset for inner speech recognition*, **Nature Scientific Data** (`9:52`, DOI: `10.1038/s41597-022-01147-2`).  
**Subjects Verified (`ses-01` Inner Speech condition):** `sub-01` (80 trials), `sub-02` (80 trials), `sub-03` (40 trials) → **200 real human EEG trials total** (`128 ch BioSemi @ 256 Hz`).  
**Vocabulary (4 Spanish Directional Words, Chance = 25.00%):** `arriba` (up), `abajo` (down), `derecha` (right), `izquierda` (left).  
**Published Reference Baseline (Nieto et al., 2022):** Classical CSP + SVM ~`30.1%` 4-class accuracy.

---

## 1. Master Comparison Across `sub-01`, `sub-02`, `sub-03` & 3-Subject LOSO-CV

| Model | `sub-01` (80) | `sub-02` (80) | `sub-03` (40) | Within-Subj Mean ± Std | **3-Subj LOSO (200 trials)** | LOSO Weighted F1 | LOSO ECE (Before → After) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CSP + SVM** | 31.25% | 6.25% | 12.50% | 16.67% ± 13.01% | **26.50%** (+1.50%) | 0.2650 | — |
| **EEGNet** | 50.00% | 31.25% | 37.50% | 39.58% ± 9.55% | **21.50%** (-3.50%) | 0.2154 | `0.1896 → 0.1674` |
| **EEGConformer** | 37.50% | 18.75% | 37.50% | 31.25% ± 10.83% | **25.00%** (+0.00%) | 0.2443 | `0.0108 → 0.0145` |
| **FBCNet** | 6.25% | 25.00% | 37.50% | 22.92% ± 15.73% | **24.00%** (-1.00%) | 0.2349 | `0.1723 → 0.1279` |
| **DiffE** | 25.00% | 31.25% | 25.00% | 27.08% ± 3.61% | **27.00%** (+2.00%) | 0.2581 | `0.3345 → 0.2864` |
| **LaBraM** | 25.00% | 25.00% | 25.00% | 25.00% ± 0.00% | **25.00%** (+0.00%) | 0.1652 | `0.0183 → 0.0183` |
| **EEGMamba** | 25.00% | 25.00% | 25.00% | 25.00% ± 0.00% | **24.00%** (-1.00%) | 0.2002 | `0.034 → 0.0283` |

---

## 2. Folder Structure

```text
results/ds003626_spanish/
├── SUMMARY.md
├── sub-01/benchmark_sub01_all7.{csv,json}
├── sub-02/benchmark_sub02_all7.{csv,json}
├── sub-03/benchmark_sub03_all7.{csv,json}
└── all_subjects_loso/benchmark_all_subjects_loso_all7.{csv,json}
```

## 3. How Teammates Can Download Spanish `ds003626` Derivatives

```powershell
foreach ($s in @("sub-01","sub-02","sub-03")) {
  mkdir "ds003626_spanish\derivatives\$s\ses-01" -Force | Out-Null
  foreach ($f in @("${s}_ses-01_events.dat","${s}_ses-01_eeg-epo.fif")) {
    Invoke-WebRequest -Uri "https://openneuro.org/crn/datasets/ds003626/files/derivatives:${s}:ses-01:${f}" `
      -OutFile "ds003626_spanish\derivatives\$s\ses-01\$f"
  }
}
```
