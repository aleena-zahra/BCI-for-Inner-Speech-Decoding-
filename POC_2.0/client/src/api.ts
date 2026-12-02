export interface ModelInfo {
  name: string;
  category: string;
  description: string;
}

export interface DatasetSummary {
  source_path: string;
  n_trials: number;
  n_channels: number;
  n_timepoints: number;
  n_subjects: number;
  subjects: string[];
  sfreq: number;
  classes: string[];
  channel_names: string[];
  preview_channels: string[];
  class_counts: { name: string; count: number }[];
  health: {
    flat_channels: number;
    noisy_channels: number;
    mean_std_uv: number;
    status: string;
  };
  waveforms: Record<string, number>[];
}

export interface ExperimentRun {
  run_id: string;
  model_name: string;
  strategy: string;
  epochs: number;
  batch_size: number;
  dataset: string;
  accuracy: number;
  f1: number;
  ece_before: number | null;
  ece_after: number | null;
  gated_accuracy: number | null;
  abstention_rate: number | null;
  duration_sec: number;
  confusion_matrix: number[][];
  classes: string[];
  per_subject_accuracy: Record<string, number>;
  history: {
    epoch: number;
    train_loss: number;
    train_accuracy: number;
    validation_loss: number;
    validation_accuracy: number;
  }[];
  n_test_trials: number;
  createdAt?: string;
}

export interface AuditResult {
  method: string;
  points: { x: number; y: number; word: string; subject: string }[];
  word_silhouette: number | null;
  subject_silhouette: number | null;
  distance_ratio: number | null;
  saliency: { channel: string; score: number }[];
}

export interface SimulationResult {
  trial_index: number;
  total_trials: number;
  true_word: string;
  predicted_word: string;
  output_text: string;
  accepted: boolean;
  confidence: number;
  tau: number;
  probabilities: { word: string; prob: number }[];
  trace: { t: number; uv: number }[];
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || data.detail || `Request failed (${res.status})`);
  }
  return data;
}

export const api = {
  health: () => request<{ server: string; database: string; ml_service: { status: string; dataset_loaded: boolean } }>("/api/health"),
  models: () => request<{ models: ModelInfo[] }>("/api/models"),
  runs: () => request<{ runs: ExperimentRun[]; database: string }>("/api/runs"),
  deleteRun: (runId: string) => request<{ deleted: string }>(`/api/runs/${runId}`, { method: "DELETE" }),
  loadDataset: (path: string) =>
    request<DatasetSummary>("/api/dataset/load", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  train: (payload: {
    model_name: string;
    strategy: string;
    epochs: number;
    batch_size: number;
    target_sfreq: number;
    l_freq: number;
    h_freq: number;
    use_revin: boolean;
  }) =>
    request<ExperimentRun>("/api/train", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  audit: (run_id: string, method: string) =>
    request<AuditResult>("/api/audit", {
      method: "POST",
      body: JSON.stringify({ run_id, method }),
    }),
  simulate: (run_id: string, trial_index: number, tau: number) =>
    request<SimulationResult>("/api/simulate", {
      method: "POST",
      body: JSON.stringify({ run_id, trial_index, tau }),
    }),
};
