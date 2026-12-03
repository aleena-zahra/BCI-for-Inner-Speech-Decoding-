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

async function proxyML(endpoint, options = {}, maxRetries = 12) {
  let lastErr;
  for (let attempt = 1; attempt <= maxRetries; attempt++) {
    try {
      const res = await fetch(`${ML_SERVICE_URL}${endpoint}`, {
        headers: { "Content-Type": "application/json" },
        ...options,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `ML service error (${res.status})`);
      }
      return data;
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

    if (pathname === "/api/dataset/upload-zip" && req.method === "POST") {
      const lang = url.searchParams.get("language") || "English";
      const buf = await readRawBuffer(req);
      const mlRes = await fetch(`${ML_SERVICE_URL}/ml/dataset/upload-zip?language=${encodeURIComponent(lang)}`, {
        method: "POST",
        headers: { "Content-Type": "application/zip" },
        body: buf,
      });
      const data = await mlRes.json();
      if (!mlRes.ok) throw new Error(data.detail || `Upload failed (${mlRes.status})`);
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

server.listen(PORT, "0.0.0.0", () => {
  console.log(`[V.O.I.C.E.] Dashboard & API running at http://0.0.0.0:${PORT}`);
});
