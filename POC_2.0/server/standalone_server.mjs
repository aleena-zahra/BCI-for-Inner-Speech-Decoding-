/**
 * Zero-dependency Node.js 20 API Gateway + Persistent Document Store + Static UI Server
 * for Project V.O.I.C.E. (works 100% offline when npm registry is unreachable).
 *
 * Bridges:
 *   Browser UI (http://localhost:5000)
 *     -> Node.js API + Persistent JSON Store (server/data/experiments.json)
 *     -> Python FastAPI ML Microservice (http://127.0.0.1:8000 -> src/voice/)
 */

import http from "http";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 5000);
const ML_SERVICE_URL = process.env.ML_SERVICE_URL || "http://127.0.0.1:8000";

const DATA_DIR = path.join(__dirname, "data");
const RUNS_FILE = path.join(DATA_DIR, "experiments.json");
const PUBLIC_DIR = path.join(__dirname, "public");

fs.mkdirSync(DATA_DIR, { recursive: true });
fs.mkdirSync(PUBLIC_DIR, { recursive: true });
if (!fs.existsSync(RUNS_FILE)) {
  fs.writeFileSync(RUNS_FILE, "[]", "utf-8");
}

function listRuns() {
  const raw = fs.readFileSync(RUNS_FILE, "utf-8");
  return JSON.parse(raw).sort((a, b) => (b.createdAt || "").localeCompare(a.createdAt || ""));
}

function saveRun(doc) {
  const record = { ...doc, createdAt: new Date().toISOString() };
  const existing = listRuns();
  existing.unshift(record);
  fs.writeFileSync(RUNS_FILE, JSON.stringify(existing, null, 2), "utf-8");
  return record;
}

function deleteRun(runId) {
  const existing = listRuns().filter((r) => r.run_id !== runId);
  fs.writeFileSync(RUNS_FILE, JSON.stringify(existing, null, 2), "utf-8");
}

function readRawBuffer(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on("data", (chunk) => chunks.push(chunk));
    req.on("end", () => resolve(Buffer.concat(chunks)));
    req.on("error", reject);
  });
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let body = "";
    req.on("data", (chunk) => (body += chunk));
    req.on("end", () => {
      try {
        resolve(body ? JSON.parse(body) : {});
      } catch (err) {
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

function sendJson(res, status, data) {
  res.writeHead(status, {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET,POST,DELETE,OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
  });
  res.end(JSON.stringify(data));
}

async function readMlJson(res) {
  const raw = await res.text();
  let data = {};
  if (raw) {
    try {
      data = JSON.parse(raw);
    } catch {
      throw new Error(`ML service returned non-JSON (${res.status}): ${raw.slice(0, 180)}`);
    }
  } else if (!res.ok) {
    throw new Error(`ML service error (${res.status}): empty response`);
  }
  if (!res.ok) {
    throw new Error(data.detail || data.error || `ML service error (${res.status})`);
  }
  return data;
}

async function proxyML(endpoint, options = {}, maxRetries = 12) {
  let lastErr;
  for (let attempt = 1; attempt <= maxRetries; attempt++) {
    try {
      const res = await fetch(`${ML_SERVICE_URL}${endpoint}`, {
        headers: { "Content-Type": "application/json" },
        ...options,
      });
      return await readMlJson(res);
    } catch (err) {
      lastErr = err;
      const isConnErr = err.cause?.code === "ECONNREFUSED" || /fetch failed|ECONNREFUSED/i.test(err.message);
      if (isConnErr && attempt < maxRetries) {
        await new Promise((r) => setTimeout(r, 1500));
        continue;
      }
      throw err;
    }
  }
  throw lastErr;
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://localhost:${PORT}`);
  const pathname = url.pathname;

  if (req.method === "OPTIONS") {
    res.writeHead(204, {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET,POST,DELETE,OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
    });
    return res.end();
  }

  try {
    // REST API Routes
    if (pathname === "/api/health" && req.method === "GET") {
      try {
        const ml = await proxyML("/ml/health");
        return sendJson(res, 200, {
          server: "ok",
          database: "Local Document Store",
          ml_service: ml,
        });
      } catch (err) {
        return sendJson(res, 503, { server: "ok", ml_service: "offline", error: err.message });
      }
    }

    if (pathname === "/api/models" && req.method === "GET") {
      return sendJson(res, 200, await proxyML("/ml/models"));
    }

    if (pathname === "/api/runs" && req.method === "GET") {
      return sendJson(res, 200, { runs: listRuns(), database: "Local Document Store" });
    }

    if (pathname.startsWith("/api/runs/") && req.method === "DELETE") {
      const runId = pathname.replace("/api/runs/", "");
      deleteRun(runId);
      return sendJson(res, 200, { deleted: runId });
    }

    if (pathname === "/api/dataset/load" && req.method === "POST") {
      const body = await readBody(req);
      const data = await proxyML("/ml/dataset/load", { method: "POST", body: JSON.stringify(body) });
      return sendJson(res, 200, data);
    }

    if (pathname === "/api/dataset/select-language" && req.method === "POST") {
      const body = await readBody(req);
      const data = await proxyML("/ml/dataset/select-language", { method: "POST", body: JSON.stringify(body) });
      return sendJson(res, 200, data);
    }

    // Chunked disk-streaming ZIP upload (handles 150MB+ BIDS archives cleanly on localhost & Render)
    if (pathname === "/api/dataset/upload-chunk" && req.method === "POST") {
      const uploadId = (url.searchParams.get("upload_id") || "").replace(/[^a-zA-Z0-9_-]/g, "");
      if (!uploadId) return sendJson(res, 400, { error: "Missing upload_id" });
      const uploadDir = path.join(DATA_DIR, "uploads", uploadId);
      fs.mkdirSync(uploadDir, { recursive: true });
      const zipPath = path.join(uploadDir, "dataset.zip");
      const flags = url.searchParams.get("index") === "0" ? "w" : "a";
      await new Promise((resolve, reject) => {
        const ws = fs.createWriteStream(zipPath, { flags });
        req.pipe(ws);
        ws.on("finish", resolve);
        ws.on("error", reject);
        req.on("error", reject);
      });
      return sendJson(res, 200, { ok: true, upload_id: uploadId });
    }

    if (pathname === "/api/dataset/upload-finish" && req.method === "POST") {
      const body = await readBody(req);
      const uploadId = String(body.upload_id || "").replace(/[^a-zA-Z0-9_-]/g, "");
      const lang = body.language || "English";
      const zipPath = path.join(DATA_DIR, "uploads", uploadId, "dataset.zip");
      if (!fs.existsSync(zipPath)) return sendJson(res, 400, { error: "Uploaded ZIP not found on disk." });
      const data = await proxyML("/ml/dataset/load-zip-path-async", {
        method: "POST",
        body: JSON.stringify({ zip_path: zipPath, language: lang }),
      });
      return sendJson(res, 202, data);
    }

    if (pathname === "/api/dataset/upload-status" && req.method === "GET") {
      const jobId = String(url.searchParams.get("job_id") || "").replace(/[^a-zA-Z0-9_-]/g, "");
      if (!jobId) return sendJson(res, 400, { error: "Missing job_id" });
      const data = await proxyML(`/ml/dataset/upload-status/${encodeURIComponent(jobId)}`);
      return sendJson(res, 200, data);
    }

    if (pathname === "/api/dataset/upload-zip" && req.method === "POST") {
      const lang = url.searchParams.get("language") || "English";
      const uploadId = `zip_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
      const uploadDir = path.join(DATA_DIR, "uploads", uploadId);
      fs.mkdirSync(uploadDir, { recursive: true });
      const zipPath = path.join(uploadDir, "dataset.zip");
      await new Promise((resolve, reject) => {
        const ws = fs.createWriteStream(zipPath);
        req.pipe(ws);
        ws.on("finish", resolve);
        ws.on("error", reject);
        req.on("error", reject);
      });
      const data = await proxyML("/ml/dataset/load-zip-path", {
        method: "POST",
        body: JSON.stringify({ zip_path: zipPath, language: lang }),
      });
      return sendJson(res, 200, data);
    }

    if (pathname === "/api/preprocess" && req.method === "POST") {
      const body = await readBody(req);
      const data = await proxyML("/ml/preprocess", { method: "POST", body: JSON.stringify(body) });
      return sendJson(res, 200, data);
    }

    if (pathname === "/api/features" && req.method === "POST") {
      const body = await readBody(req);
      const data = await proxyML("/ml/features", { method: "POST", body: JSON.stringify(body) });
      return sendJson(res, 200, data);
    }

    if (pathname === "/api/train" && req.method === "POST") {
      const body = await readBody(req);
      const result = await proxyML("/ml/train", { method: "POST", body: JSON.stringify(body) });
      const saved = saveRun(result);
      return sendJson(res, 200, saved);
    }

    if (pathname === "/api/audit" && req.method === "POST") {
      const body = await readBody(req);
      const data = await proxyML("/ml/audit", { method: "POST", body: JSON.stringify(body) });
      return sendJson(res, 200, data);
    }

    if (pathname === "/api/simulate" && req.method === "POST") {
      const body = await readBody(req);
      const data = await proxyML("/ml/simulate", { method: "POST", body: JSON.stringify(body) });
      return sendJson(res, 200, data);
    }

    // Serve Static Frontend UI
    const filePath = path.join(PUBLIC_DIR, pathname === "/" ? "index.html" : pathname);
    if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
      const ext = path.extname(filePath);
      const mime = { ".html": "text/html", ".js": "application/javascript", ".css": "text/css" }[ext] || "application/octet-stream";
      res.writeHead(200, { "Content-Type": mime });
      return fs.createReadStream(filePath).pipe(res);
    }

    res.writeHead(404);
    res.end("Not found");
  } catch (err) {
    sendJson(res, 500, { error: err.message });
  }
});

server.requestTimeout = 600000;
server.listen(PORT, "0.0.0.0", () => {
  console.log(`[V.O.I.C.E.] Dashboard & API running at http://0.0.0.0:${PORT}`);
});
