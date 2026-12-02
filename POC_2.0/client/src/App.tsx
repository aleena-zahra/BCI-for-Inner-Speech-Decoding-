import React, { useEffect, useState, useMemo } from "react";
import {
  Activity,
  Cpu,
  Database,
  Layers,
  Play,
  ShieldCheck,
  Trash2,
  Volume2,
  BarChart3,
  RefreshCw,
  ChevronRight,
  AlertCircle,
} from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  BarChart,
  Bar,
  ScatterChart,
  Scatter,
  Cell,
  CartesianGrid,
} from "recharts";
import {
  api,
  DatasetSummary,
  ExperimentRun,
  ModelInfo,
  AuditResult,
  SimulationResult,
} from "./api";

type TabId = "overview" | "dataset" | "train" | "latent" | "simulator";

const DEFAULT_BIDS = "";

const CLUSTER_COLORS = ["#22d3ee", "#818cf8", "#34d399", "#f59e0b", "#f472b6", "#a78bfa"];
const WAVE_COLORS = ["#22d3ee", "#818cf8", "#34d399", "#fbbf24", "#f472b6", "#60a5fa"];

export default function App() {
  const [tab, setTab] = useState<TabId>("overview");
  const [health, setHealth] = useState<{ db: string; mlOnline: boolean }>({
    db: "Connecting",
    mlOnline: false,
  });
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [runs, setRuns] = useState<ExperimentRun[]>([]);
  const [dataset, setDataset] = useState<DatasetSummary | null>(null);
  const [datasetPath, setDatasetPath] = useState(DEFAULT_BIDS);

  // Training state
  const [selectedModel, setSelectedModel] = useState("FBCNet");
  const [strategy, setStrategy] = useState<"trial" | "loso">("trial");
  const [epochs, setEpochs] = useState(8);
  const [batchSize, setBatchSize] = useState(16);
  const [useRevin, setUseRevin] = useState(false);
  const [activeRun, setActiveRun] = useState<ExperimentRun | null>(null);

  // Latent & Simulator state
  const [auditMethod, setAuditMethod] = useState<"UMAP" | "t-SNE" | "PCA">("UMAP");
  const [colorBy, setColorBy] = useState<"word" | "subject">("word");
  const [audit, setAudit] = useState<AuditResult | null>(null);

  const [tau, setTau] = useState(0.65);
  const [trialIndex, setTrialIndex] = useState(0);
  const [sim, setSim] = useState<SimulationResult | null>(null);
  const [voiceEnabled, setVoiceEnabled] = useState(true);

  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function refreshMeta() {
    try {
      const [h, m, r] = await Promise.all([api.health(), api.models(), api.runs()]);
      setHealth({ db: h.database, mlOnline: h.ml_service?.status === "ok" });
      setModels(m.models);
      setRuns(r.runs);
      if (r.runs.length > 0 && !activeRun) {
        setActiveRun(r.runs[0]);
      }
    } catch (e: any) {
      setHealth({ db: "Offline", mlOnline: false });
      setError(e.message);
    }
  }

  useEffect(() => {
    refreshMeta();
  }, []);

  async function handleLoadDataset(pathOverride?: string) {
    setError(null);
    setBusy("Loading EEG recordings...");
    try {
      const summary = await api.loadDataset(pathOverride ?? datasetPath);
      setDataset(summary);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(null);
    }
  }

  async function handleTrain() {
    setError(null);
    setBusy(`Training ${selectedModel}...`);
    try {
      const run = await api.train({
        model_name: selectedModel,
        strategy,
        epochs,
        batch_size: batchSize,
        target_sfreq: 250,
        l_freq: 0.5,
        h_freq: 40.0,
        use_revin: useRevin,
      });
      setActiveRun(run);
      const updated = await api.runs();
      setRuns(updated.runs);
      setAudit(null);
      setSim(null);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(null);
    }
  }

  async function handleAudit(methodOverride?: "UMAP" | "t-SNE" | "PCA") {
    if (!activeRun) return;
    setError(null);
    const m = methodOverride ?? auditMethod;
    setBusy(`Projecting ${m} manifold...`);
    try {
      const res = await api.audit(activeRun.run_id, m);
      setAudit(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(null);
    }
  }

  async function handleSimulate(idxOverride?: number, tauOverride?: number) {
    if (!activeRun) return;
    setError(null);
    const idx = idxOverride ?? trialIndex;
    const threshold = tauOverride ?? tau;
    try {
      const res = await api.simulate(activeRun.run_id, idx, threshold);
      setSim(res);
      if (voiceEnabled && res.accepted && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(new SpeechSynthesisUtterance(res.predicted_word));
      }
    } catch (e: any) {
      setError(e.message);
    }
  }

  async function handleDeleteRun(runId: string) {
    await api.deleteRun(runId);
    const updated = await api.runs();
    setRuns(updated.runs);
    if (activeRun?.run_id === runId) {
      setActiveRun(updated.runs[0] ?? null);
    }
  }

  const bestRun = useMemo(() => {
    if (!runs.length) return null;
    return [...runs].sort((a, b) => b.accuracy - a.accuracy)[0];
  }, [runs]);

  const scatterGroups = useMemo(() => {
    if (!audit) return [];
    const groups: Record<string, { x: number; y: number }[]> = {};
    for (const p of audit.points) {
      const key = colorBy === "word" ? p.word : p.subject;
      if (!groups[key]) groups[key] = [];
      groups[key].push({ x: p.x, y: p.y });
    }
    return Object.entries(groups);
  }, [audit, colorBy]);

  const navItems: { id: TabId; label: string; icon: React.ReactNode }[] = [
    { id: "overview", label: "Overview", icon: <BarChart3 className="w-4 h-4" /> },
    { id: "dataset", label: "Dataset", icon: <Database className="w-4 h-4" /> },
    { id: "train", label: "Training", icon: <Cpu className="w-4 h-4" /> },
    { id: "latent", label: "Latent Lab", icon: <Layers className="w-4 h-4" /> },
    { id: "simulator", label: "Safety Gate", icon: <ShieldCheck className="w-4 h-4" /> },
  ];

  return (
    <div className="min-h-screen flex bg-[#090B10] text-zinc-100">
      {/* Sidebar */}
      <aside className="w-60 shrink-0 border-r border-zinc-800/80 bg-[#0C0F16] flex flex-col justify-between p-5">
        <div>
          <div className="flex items-center gap-2.5 pb-6 border-b border-zinc-800/80">
            <div className="w-8 h-8 rounded-lg bg-cyan-500/15 border border-cyan-500/40 flex items-center justify-center">
              <Activity className="w-4 h-4 text-cyan-400" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-wider text-white">V.O.I.C.E.</div>
              <div className="text-[11px] font-mono text-zinc-500">NEURAL BCI SUITE</div>
            </div>
          </div>

          <nav className="mt-6 space-y-1">
            {navItems.map((item) => {
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-sm transition-colors ${
                    active
                      ? "bg-zinc-800/90 text-white font-medium border border-zinc-700/70"
                      : "text-zinc-400 hover:text-zinc-200 hover:bg-zinc-900/60"
                  }`}
                >
                  <span className="flex items-center gap-2.5">
                    <span className={active ? "text-cyan-400" : "text-zinc-500"}>{item.icon}</span>
                    {item.label}
                  </span>
                  {active && <ChevronRight className="w-3.5 h-3.5 text-zinc-500" />}
                </button>
              );
            })}
          </nav>
        </div>

        {/* System Status Footer */}
        <div className="pt-4 border-t border-zinc-800/80 space-y-2 text-xs font-mono">
          <div className="flex items-center justify-between text-zinc-400">
            <span>ML Engine</span>
            <span className="flex items-center gap-1.5">
              <span
                className={`w-2 h-2 rounded-full ${
                  health.mlOnline ? "bg-emerald-400" : "bg-rose-500"
                }`}
              />
              {health.mlOnline ? "ONLINE" : "OFFLINE"}
            </span>
          </div>
          <div className="flex items-center justify-between text-zinc-400">
            <span>Store</span>
            <span className="text-zinc-300 truncate max-w-[115px]">{health.db}</span>
          </div>
          <div className="flex items-center justify-between text-zinc-400">
            <span>Models</span>
            <span className="text-cyan-400">{models.length} Ready</span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto">
        {/* Top Bar */}
        <header className="sticky top-0 z-10 backdrop-blur-md bg-[#090B10]/85 border-b border-zinc-800/80 px-8 py-4 flex items-center justify-between">
          <div className="flex items-center gap-4">
            <h1 className="text-base font-semibold text-white tracking-tight uppercase">
              {navItems.find((n) => n.id === tab)?.label}
            </h1>
            {dataset && (
              <span className="text-xs font-mono px-2.5 py-1 rounded-md bg-zinc-900 border border-zinc-800 text-zinc-300">
                {dataset.n_trials} trials · {dataset.n_channels} ch · {dataset.sfreq} Hz
              </span>
            )}
          </div>
          <div className="flex items-center gap-3">
            {busy && (
              <span className="text-xs font-mono text-cyan-400 flex items-center gap-2">
                <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                {busy}
              </span>
            )}
            <button
              onClick={refreshMeta}
              className="p-2 rounded-lg bg-zinc-900 border border-zinc-800 text-zinc-400 hover:text-white transition-colors"
              title="Refresh"
            >
              <RefreshCw className="w-4 h-4" />
            </button>
          </div>
        </header>

        <div className="p-8 max-w-7xl mx-auto space-y-6">
          {error && (
            <div className="flex items-center gap-3 px-4 py-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {/* ===================== OVERVIEW TAB ===================== */}
          {tab === "overview" && (
            <div className="space-y-6">
              <div className="grid grid-cols-4 gap-4">
                <KpiCard label="Registered Models" value={String(models.length)} sub="Unified BaseEEGModel" />
                <KpiCard label="Saved Runs" value={String(runs.length)} sub={health.db} />
                <KpiCard
                  label="Top Accuracy"
                  value={bestRun ? `${(bestRun.accuracy * 100).toFixed(1)}%` : "--"}
                  sub={bestRun ? bestRun.model_name : "No runs yet"}
                  accent="text-cyan-400"
                />
                <KpiCard
                  label="Best Gated Acc"
                  value={
                    bestRun?.gated_accuracy != null
                      ? `${(bestRun.gated_accuracy * 100).toFixed(1)}%`
                      : "--"
                  }
                  sub="Safety Gate tau = 0.65"
                  accent="text-emerald-400"
                />
              </div>

              {/* Leaderboard Table */}
              <div className="rounded-xl border border-zinc-800/80 bg-[#0E1118] overflow-hidden">
                <div className="px-5 py-4 border-b border-zinc-800/80 flex items-center justify-between">
                  <span className="text-sm font-medium text-white">Benchmark Leaderboard</span>
                  <span className="text-xs font-mono text-zinc-500">PERSISTENT RUN HISTORY</span>
                </div>
                {runs.length === 0 ? (
                  <div className="p-10 text-center text-sm text-zinc-500">
                    No runs recorded. Load a dataset and run any model in Training.
                  </div>
                ) : (
                  <table className="w-full text-left text-sm">
                    <thead className="bg-zinc-900/60 text-xs font-mono text-zinc-400 uppercase">
                      <tr>
                        <th className="px-5 py-3">Model</th>
                        <th className="px-5 py-3">Split</th>
                        <th className="px-5 py-3">Accuracy</th>
                        <th className="px-5 py-3">F1</th>
                        <th className="px-5 py-3">ECE</th>
                        <th className="px-5 py-3">Gated Acc</th>
                        <th className="px-5 py-3">Time</th>
                        <th className="px-5 py-3 text-right">Action</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-800/60 font-mono text-xs">
                      {runs.map((r) => (
                        <tr
                          key={r.run_id}
                          onClick={() => setActiveRun(r)}
                          className={`cursor-pointer transition-colors ${
                            activeRun?.run_id === r.run_id
                              ? "bg-cyan-500/10"
                              : "hover:bg-zinc-900/50"
                          }`}
                        >
                          <td className="px-5 py-3.5 font-sans font-medium text-white">
                            {r.model_name}
                          </td>
                          <td className="px-5 py-3.5 text-zinc-400 uppercase">{r.strategy}</td>
                          <td className="px-5 py-3.5 text-cyan-400 font-semibold">
                            {(r.accuracy * 100).toFixed(1)}%
                          </td>
                          <td className="px-5 py-3.5 text-zinc-300">{r.f1.toFixed(3)}</td>
                          <td className="px-5 py-3.5 text-zinc-400">
                            {r.ece_after != null ? `${(r.ece_after * 100).toFixed(1)}%` : "--"}
                          </td>
                          <td className="px-5 py-3.5 text-emerald-400">
                            {r.gated_accuracy != null
                              ? `${(r.gated_accuracy * 100).toFixed(1)}%`
                              : "--"}
                          </td>
                          <td className="px-5 py-3.5 text-zinc-500">{r.duration_sec}s</td>
                          <td className="px-5 py-3.5 text-right">
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                handleDeleteRun(r.run_id);
                              }}
                              className="p-1.5 rounded text-zinc-500 hover:text-rose-400"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>

              {/* Architecture Catalog */}
              <div className="grid grid-cols-3 gap-4">
                {models.map((m) => (
                  <div
                    key={m.name}
                    className="p-4 rounded-xl border border-zinc-800/80 bg-[#0E1118] flex flex-col justify-between gap-2"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-semibold text-white">{m.name}</span>
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-cyan-400">
                        {m.category}
                      </span>
                    </div>
                    <p className="text-xs text-zinc-500 leading-relaxed">{m.description}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* ===================== DATASET TAB ===================== */}
          {tab === "dataset" && (
            <div className="space-y-6">
              <div className="p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118] space-y-4">
                <div className="text-xs font-mono text-zinc-400 uppercase">
                  BIDS EEG Dataset Path
                </div>
                <div className="flex gap-3">
                  <input
                    value={datasetPath}
                    onChange={(e) => setDatasetPath(e.target.value)}
                    className="flex-1 px-3.5 py-2.5 rounded-lg bg-[#090B10] border border-zinc-800 text-sm font-mono text-zinc-200 focus:outline-none focus:border-cyan-500/60"
                  />
                  <button
                    onClick={() => handleLoadDataset()}
                    disabled={!!busy}
                    className="px-5 py-2.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-zinc-950 font-semibold text-sm transition-colors disabled:opacity-50"
                  >
                    Load BIDS
                  </button>
                  <button
                    onClick={() => handleLoadDataset("__DEMO__")}
                    disabled={!!busy}
                    className="px-4 py-2.5 rounded-lg bg-zinc-900 hover:bg-zinc-800 border border-zinc-700 text-zinc-200 font-medium text-sm transition-colors"
                  >
                    Quick Demo
                  </button>
                </div>
              </div>

              {dataset && (
                <>
                  <div className="grid grid-cols-4 gap-4">
                    <KpiCard label="Trials" value={String(dataset.n_trials)} sub={dataset.classes.join(" · ")} />
                    <KpiCard label="Channels" value={String(dataset.n_channels)} sub={`${dataset.sfreq} Hz`} />
                    <KpiCard label="Subjects" value={String(dataset.n_subjects)} sub={dataset.subjects.join(", ")} />
                    <KpiCard
                      label="Signal Health"
                      value={dataset.health.status}
                      sub={`Flat: ${dataset.health.flat_channels} · Mean SD: ${dataset.health.mean_std_uv} uV`}
                      accent="text-emerald-400"
                    />
                  </div>

                  <div className="grid grid-cols-3 gap-6">
                    <div className="col-span-2 p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118]">
                      <div className="text-xs font-mono text-zinc-400 uppercase mb-4">
                        Multi-Channel EEG Preview (Trial 0)
                      </div>
                      <div className="h-72">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={dataset.waveforms}>
                            <CartesianGrid stroke="#18181b" strokeDasharray="3 3" />
                            <XAxis dataKey="t" stroke="#52525b" tick={{ fontSize: 11 }} />
                            <YAxis stroke="#52525b" tick={{ fontSize: 11 }} />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "#090B10",
                                border: "1px solid #27272a",
                                fontSize: 12,
                              }}
                            />
                            {dataset.preview_channels.map((ch, i) => (
                              <Line
                                key={ch}
                                type="monotone"
                                dataKey={ch}
                                stroke={WAVE_COLORS[i % WAVE_COLORS.length]}
                                dot={false}
                                strokeWidth={1.5}
                              />
                            ))}
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    <div className="p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118]">
                      <div className="text-xs font-mono text-zinc-400 uppercase mb-4">
                        Class Balance
                      </div>
                      <div className="h-72">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={dataset.class_counts}>
                            <CartesianGrid stroke="#18181b" strokeDasharray="3 3" />
                            <XAxis dataKey="name" stroke="#52525b" tick={{ fontSize: 11 }} />
                            <YAxis stroke="#52525b" tick={{ fontSize: 11 }} />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "#090B10",
                                border: "1px solid #27272a",
                                fontSize: 12,
                              }}
                            />
                            <Bar dataKey="count" fill="#22d3ee" radius={[6, 6, 0, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

          {/* ===================== TRAINING TAB ===================== */}
          {tab === "train" && (
            <div className="space-y-6">
              <div className="p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118] grid grid-cols-5 gap-4 items-end">
                <div className="col-span-2">
                  <label className="block text-xs font-mono text-zinc-400 uppercase mb-2">
                    Architecture
                  </label>
                  <select
                    value={selectedModel}
                    onChange={(e) => setSelectedModel(e.target.value)}
                    className="w-full px-3 py-2.5 rounded-lg bg-[#090B10] border border-zinc-800 text-sm text-white"
                  >
                    {models.map((m) => (
                      <option key={m.name} value={m.name}>
                        {m.name} ({m.category})
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-mono text-zinc-400 uppercase mb-2">
                    Split
                  </label>
                  <select
                    value={strategy}
                    onChange={(e) => setStrategy(e.target.value as "trial" | "loso")}
                    className="w-full px-3 py-2.5 rounded-lg bg-[#090B10] border border-zinc-800 text-sm text-white"
                  >
                    <option value="trial">Trial Holdout</option>
                    <option value="loso">LOSO (Cross-Subject)</option>
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-mono text-zinc-400 uppercase mb-2">
                    Epochs / Batch
                  </label>
                  <div className="flex gap-2">
                    <input
                      type="number"
                      min={1}
                      max={100}
                      value={epochs}
                      onChange={(e) => setEpochs(Number(e.target.value))}
                      className="w-1/2 px-2.5 py-2.5 rounded-lg bg-[#090B10] border border-zinc-800 text-sm font-mono text-white"
                    />
                    <select
                      value={batchSize}
                      onChange={(e) => setBatchSize(Number(e.target.value))}
                      className="w-1/2 px-2 py-2.5 rounded-lg bg-[#090B10] border border-zinc-800 text-sm font-mono text-white"
                    >
                      {[8, 16, 32, 64].map((b) => (
                        <option key={b} value={b}>
                          {b}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <button
                  onClick={handleTrain}
                  disabled={!!busy || !dataset}
                  className="flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-zinc-950 font-semibold text-sm transition-colors disabled:opacity-40"
                >
                  <Play className="w-4 h-4" />
                  Run Training
                </button>
              </div>

              {activeRun && (
                <div className="grid grid-cols-3 gap-6">
                  <div className="col-span-2 p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118]">
                    <div className="flex items-center justify-between mb-4">
                      <span className="text-xs font-mono text-zinc-400 uppercase">
                        Convergence · {activeRun.model_name}
                      </span>
                      <span className="text-xs font-mono text-cyan-400">
                        Acc {(activeRun.accuracy * 100).toFixed(1)}% · F1 {activeRun.f1.toFixed(3)}
                      </span>
                    </div>
                    <div className="h-72">
                      {activeRun.history?.length > 0 ? (
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={activeRun.history}>
                            <CartesianGrid stroke="#18181b" strokeDasharray="3 3" />
                            <XAxis dataKey="epoch" stroke="#52525b" tick={{ fontSize: 11 }} />
                            <YAxis stroke="#52525b" tick={{ fontSize: 11 }} />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "#090B10",
                                border: "1px solid #27272a",
                                fontSize: 12,
                              }}
                            />
                            <Line
                              type="monotone"
                              dataKey="train_loss"
                              name="Train Loss"
                              stroke="#818cf8"
                              strokeWidth={2}
                            />
                            <Line
                              type="monotone"
                              dataKey="validation_loss"
                              name="Val Loss"
                              stroke="#f472b6"
                              strokeWidth={2}
                            />
                            <Line
                              type="monotone"
                              dataKey="validation_accuracy"
                              name="Val Acc"
                              stroke="#22d3ee"
                              strokeWidth={2}
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      ) : (
                        <div className="h-full flex items-center justify-center text-xs font-mono text-zinc-500">
                          Classical SVM model — no epoch history.
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118]">
                    <div className="text-xs font-mono text-zinc-400 uppercase mb-4">
                      Confusion Matrix
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-center font-mono text-xs border-collapse">
                        <thead>
                          <tr>
                            <th className="p-2 text-zinc-500"></th>
                            {activeRun.classes.map((c) => (
                              <th key={c} className="p-2 text-zinc-400">
                                {c}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {activeRun.confusion_matrix.map((row, rIdx) => (
                            <tr key={rIdx}>
                              <td className="p-2 text-zinc-400 text-left">
                                {activeRun.classes[rIdx]}
                              </td>
                              {row.map((val, cIdx) => (
                                <td
                                  key={cIdx}
                                  className={`p-2.5 border border-zinc-800/80 ${
                                    rIdx === cIdx
                                      ? "bg-cyan-500/20 text-cyan-300 font-semibold"
                                      : "bg-zinc-900/50 text-zinc-400"
                                  }`}
                                >
                                  {val}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ===================== LATENT LAB TAB ===================== */}
          {tab === "latent" && (
            <div className="space-y-6">
              <div className="p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118] flex items-center justify-between gap-4">
                <div className="flex items-center gap-3">
                  {(["UMAP", "t-SNE", "PCA"] as const).map((m) => (
                    <button
                      key={m}
                      onClick={() => {
                        setAuditMethod(m);
                        handleAudit(m);
                      }}
                      className={`px-3.5 py-2 rounded-lg text-xs font-mono transition-colors ${
                        auditMethod === m
                          ? "bg-cyan-500 text-zinc-950 font-semibold"
                          : "bg-zinc-900 text-zinc-400 border border-zinc-800 hover:text-white"
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                  <div className="h-5 w-px bg-zinc-800 mx-1" />
                  <button
                    onClick={() => setColorBy("word")}
                    className={`px-3 py-2 rounded-lg text-xs font-mono ${
                      colorBy === "word"
                        ? "bg-zinc-800 text-white"
                        : "text-zinc-500 hover:text-zinc-300"
                    }`}
                  >
                    Word Class
                  </button>
                  <button
                    onClick={() => setColorBy("subject")}
                    className={`px-3 py-2 rounded-lg text-xs font-mono ${
                      colorBy === "subject"
                        ? "bg-zinc-800 text-white"
                        : "text-zinc-500 hover:text-zinc-300"
                    }`}
                  >
                    Subject ID
                  </button>
                </div>

                <button
                  onClick={() => handleAudit()}
                  disabled={!activeRun || !!busy}
                  className="px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-zinc-950 font-semibold text-xs uppercase tracking-wider disabled:opacity-40"
                >
                  Compute Audit
                </button>
              </div>

              {audit && (
                <>
                  <div className="grid grid-cols-3 gap-4">
                    <KpiCard
                      label="Word Silhouette"
                      value={audit.word_silhouette != null ? audit.word_silhouette.toFixed(3) : "N/A"}
                      sub="Semantic separation"
                      accent="text-cyan-400"
                    />
                    <KpiCard
                      label="Subject Silhouette"
                      value={
                        audit.subject_silhouette != null ? audit.subject_silhouette.toFixed(3) : "N/A"
                      }
                      sub="Speaker confound check"
                    />
                    <KpiCard
                      label="Intra / Inter Ratio"
                      value={audit.distance_ratio != null ? audit.distance_ratio.toFixed(3) : "N/A"}
                      sub="Lower is tighter"
                    />
                  </div>

                  <div className="grid grid-cols-3 gap-6">
                    <div className="col-span-2 p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118]">
                      <div className="text-xs font-mono text-zinc-400 uppercase mb-4">
                        {audit.method} Embedding Space · {activeRun?.model_name}
                      </div>
                      <div className="h-80">
                        <ResponsiveContainer width="100%" height="100%">
                          <ScatterChart>
                            <CartesianGrid stroke="#18181b" strokeDasharray="3 3" />
                            <XAxis type="number" dataKey="x" stroke="#52525b" tick={{ fontSize: 11 }} />
                            <YAxis type="number" dataKey="y" stroke="#52525b" tick={{ fontSize: 11 }} />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "#090B10",
                                border: "1px solid #27272a",
                                fontSize: 12,
                              }}
                            />
                            {scatterGroups.map(([name, pts], idx) => (
                              <Scatter
                                key={name}
                                name={name}
                                data={pts}
                                fill={CLUSTER_COLORS[idx % CLUSTER_COLORS.length]}
                              />
                            ))}
                          </ScatterChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    <div className="p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118]">
                      <div className="text-xs font-mono text-zinc-400 uppercase mb-4">
                        Top Channel Saliency
                      </div>
                      <div className="h-80">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={audit.saliency} layout="vertical">
                            <CartesianGrid stroke="#18181b" strokeDasharray="3 3" />
                            <XAxis type="number" stroke="#52525b" tick={{ fontSize: 10 }} />
                            <YAxis
                              type="category"
                              dataKey="channel"
                              stroke="#a1a1aa"
                              tick={{ fontSize: 11 }}
                              width={48}
                            />
                            <Bar dataKey="score" fill="#818cf8" radius={[0, 4, 4, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

          {/* ===================== SAFETY SIMULATOR TAB ===================== */}
          {tab === "simulator" && (
            <div className="space-y-6">
              <div className="p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118] flex items-center justify-between gap-6">
                <div className="flex-1">
                  <div className="flex justify-between text-xs font-mono mb-2">
                    <span className="text-zinc-400 uppercase">Safety Threshold (tau)</span>
                    <span className="text-cyan-400 font-semibold">{tau.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.25}
                    max={0.95}
                    step={0.05}
                    value={tau}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setTau(v);
                      handleSimulate(trialIndex, v);
                    }}
                    className="w-full accent-cyan-400"
                  />
                </div>

                <div className="flex items-center gap-3">
                  <button
                    onClick={() => setVoiceEnabled((v) => !v)}
                    className={`flex items-center gap-2 px-3.5 py-2.5 rounded-lg border text-xs font-mono ${
                      voiceEnabled
                        ? "bg-cyan-500/15 border-cyan-500/40 text-cyan-300"
                        : "bg-zinc-900 border-zinc-800 text-zinc-500"
                    }`}
                  >
                    <Volume2 className="w-4 h-4" />
                    TTS {voiceEnabled ? "ON" : "OFF"}
                  </button>
                  <button
                    onClick={() => {
                      const next = trialIndex + 1;
                      setTrialIndex(next);
                      handleSimulate(next, tau);
                    }}
                    disabled={!activeRun}
                    className="px-5 py-2.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-zinc-950 font-semibold text-sm disabled:opacity-40"
                  >
                    Decode Next Trial
                  </button>
                </div>
              </div>

              {sim && (
                <div className="grid grid-cols-3 gap-6">
                  <div className="p-6 rounded-xl border border-zinc-800/80 bg-[#0E1118] flex flex-col justify-between">
                    <div className="text-xs font-mono text-zinc-500 uppercase">
                      Decoded Clinical Output · Trial #{sim.trial_index + 1}
                    </div>
                    <div className="my-8">
                      <div
                        className={`text-3xl font-bold tracking-tight font-mono ${
                          sim.accepted ? "text-emerald-400" : "text-amber-400"
                        }`}
                      >
                        {sim.output_text}
                      </div>
                      <div className="mt-2 text-xs font-mono text-zinc-400">
                        Confidence: {(sim.confidence * 100).toFixed(1)}% · Ground Truth:{" "}
                        <span className="text-white">{sim.true_word}</span>
                      </div>
                    </div>
                    <div
                      className={`text-xs font-mono px-3 py-2 rounded-lg border ${
                        sim.accepted
                          ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                          : "bg-amber-500/10 border-amber-500/30 text-amber-300"
                      }`}
                    >
                      {sim.accepted ? "GATE PASSED — SPEECH EMITTED" : "BELOW THRESHOLD — ABSTAINED"}
                    </div>
                  </div>

                  <div className="col-span-2 p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118] space-y-5">
                    <div className="text-xs font-mono text-zinc-400 uppercase">
                      Class Confidence Distribution
                    </div>
                    <div className="h-44">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={sim.probabilities}>
                          <CartesianGrid stroke="#18181b" strokeDasharray="3 3" />
                          <XAxis dataKey="word" stroke="#a1a1aa" tick={{ fontSize: 12 }} />
                          <YAxis domain={[0, 1]} stroke="#52525b" tick={{ fontSize: 11 }} />
                          <Bar dataKey="prob" radius={[6, 6, 0, 0]}>
                            {sim.probabilities.map((entry, idx) => (
                              <Cell
                                key={entry.word}
                                fill={entry.prob >= sim.tau ? "#34d399" : "#3f3f46"}
                              />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

function KpiCard({
  label,
  value,
  sub,
  accent = "text-white",
}: {
  label: string;
  value: string;
  sub: string;
  accent?: string;
}) {
  return (
    <div className="p-5 rounded-xl border border-zinc-800/80 bg-[#0E1118]">
      <div className="text-xs font-mono text-zinc-500 uppercase">{label}</div>
      <div className={`mt-2 text-2xl font-semibold font-mono tracking-tight ${accent}`}>{value}</div>
      <div className="mt-1 text-xs text-zinc-500 truncate">{sub}</div>
    </div>
  );
}
