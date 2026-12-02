/**
 * Express + MongoDB (with automatic local JSON store fallback) API Gateway
 * for Project V.O.I.C.E. NeuroTech Dashboard.
 */

import fs from "fs";
import path from "path";
import express from "express";
import cors from "cors";
import mongoose from "mongoose";
import { fileURLToPath } from "url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();
app.use(cors());
app.use(express.json({ limit: "20mb" }));

const PORT = process.env.PORT || 5000;
const ML_SERVICE_URL = process.env.ML_SERVICE_URL || "http://127.0.0.1:8000";
const MONGODB_URI = process.env.MONGODB_URI || "";

// Persistent local fallback store when MongoDB daemon is not running locally
const DATA_DIR = path.join(__dirname, "data");
const RUNS_FILE = path.join(DATA_DIR, "experiments.json");
fs.mkdirSync(DATA_DIR, { recursive: true });
if (!fs.existsSync(RUNS_FILE)) {
  fs.writeFileSync(RUNS_FILE, "[]", "utf-8");
}

// Mongoose Schema (active automatically when MONGODB_URI is provided)
const ExperimentSchema = new mongoose.Schema(
  {
    run_id: { type: String, required: true, unique: true },
    model_name: String,
    strategy: String,
    epochs: Number,
    batch_size: Number,
    dataset: String,
    accuracy: Number,
    f1: Number,
    ece_before: Number,
    ece_after: Number,
    gated_accuracy: Number,
    abstention_rate: Number,
    duration_sec: Number,
    confusion_matrix: [[Number]],
    classes: [String],
    per_subject_accuracy: Object,
    history: [Object],
    n_test_trials: Number,
  },
  { timestamps: true }
);
const Experiment = mongoose.model("Experiment", ExperimentSchema);

let useMongo = false;
if (MONGODB_URI) {
  mongoose
    .connect(MONGODB_URI, { serverSelectionTimeoutMS: 3000 })
    .then(() => {
      useMongo = true;
      console.log("[DB] Connected to MongoDB");
    })
    .catch((err) => {
      console.warn("[DB] MongoDB unavailable, using local persistent JSON store:", err.message);
    });
} else {
  console.log("[DB] Running with local persistent JSON store (set MONGODB_URI for MongoDB)");
}

async function listRuns() {
  if (useMongo) {
    return Experiment.find().sort({ createdAt: -1 }).lean();
  }
  const raw = fs.readFileSync(RUNS_FILE, "utf-8");
  return JSON.parse(raw).sort((a, b) => (b.createdAt || "").localeCompare(a.createdAt || ""));
}

async function saveRun(doc) {
  const record = { ...doc, createdAt: new Date().toISOString() };
  if (useMongo) {
    await Experiment.create(record);
    return record;
  }
  const existing = await listRuns();
  existing.unshift(record);
  fs.writeFileSync(RUNS_FILE, JSON.stringify(existing, null, 2), "utf-8");
  return record;
}

async function deleteRun(runId) {
  if (useMongo) {
    await Experiment.deleteOne({ run_id: runId });
    return;
  }
  const existing = await listRuns();
  const filtered = existing.filter((r) => r.run_id !== runId);
  fs.writeFileSync(RUNS_FILE, JSON.stringify(filtered, null, 2), "utf-8");
}

async function proxyML(endpoint, options = {}) {
  const res = await fetch(`${ML_SERVICE_URL}${endpoint}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || `ML service error (${res.status})`);
  }
  return data;
}

app.get("/api/health", async (_req, res) => {
  try {
    const ml = await proxyML("/ml/health");
    res.json({
      server: "ok",
      database: useMongo ? "MongoDB" : "Local Document Store",
      ml_service: ml,
    });
  } catch (err) {
    res.status(503).json({ server: "ok", ml_service: "offline", error: err.message });
  }
});

app.get("/api/models", async (_req, res) => {
  try {
    const data = await proxyML("/ml/models");
    res.json(data);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get("/api/runs", async (_req, res) => {
  try {
    const runs = await listRuns();
    res.json({ runs, database: useMongo ? "MongoDB" : "Local Document Store" });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.delete("/api/runs/:runId", async (req, res) => {
  try {
    await deleteRun(req.params.runId);
    res.json({ deleted: req.params.runId });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post("/api/dataset/load", async (req, res) => {
  try {
    const data = await proxyML("/ml/dataset/load", {
      method: "POST",
      body: JSON.stringify(req.body || {}),
    });
    res.json(data);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post("/api/train", async (req, res) => {
  try {
    const result = await proxyML("/ml/train", {
      method: "POST",
      body: JSON.stringify(req.body || {}),
    });
    const saved = await saveRun(result);
    res.json(saved);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post("/api/audit", async (req, res) => {
  try {
    const data = await proxyML("/ml/audit", {
      method: "POST",
      body: JSON.stringify(req.body || {}),
    });
    res.json(data);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post("/api/simulate", async (req, res) => {
  try {
    const data = await proxyML("/ml/simulate", {
      method: "POST",
      body: JSON.stringify(req.body || {}),
    });
    res.json(data);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.listen(PORT, () => {
  console.log(`[API] Express server listening on http://localhost:${PORT}`);
});
