import React, { useMemo, useState } from "react";
import {
  Activity,
  CloudRain,
  Database,
  Droplets,
  Eye,
  Loader2,
  PlayCircle,
  Thermometer,
  Upload,
  Wind,
  Zap,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { REAL_SAMPLE_FILES } from "../constants/climate";
import { simulateForecast } from "../services/api";
import {
  buildRolloutTrendSeries,
  computeRainfallIndicators,
  extractLayerGrid2d,
  getClimateLayer,
} from "../utils/climateLayers";
import { getIndiaCellMask } from "../utils/indiaGeo";
import { SHOCK_SCENARIOS } from "../utils/shocks";
import { computeFieldStats, validateClimateInput } from "../utils/validation";
import ClimateInterpretationPanel from "../components/ClimateInterpretationPanel";
import ClimateLayerSelector from "../components/ClimateLayerSelector";
import ErrorState from "../components/ErrorState";
import ForecastTimeline from "../components/ForecastTimeline";
import GridCellInspector from "../components/GridCellInspector";
import IndiaClimateMap from "../components/IndiaClimateMap";

function computeIndiaTerritoryMean(grid2d, indiaMask) {
  if (!grid2d) return null;
  let sum = 0;
  let count = 0;
  for (let i = 0; i < grid2d.length; i += 1) {
    for (let j = 0; j < grid2d[i].length; j += 1) {
      if (!indiaMask[i]?.[j]) continue;
      const v = grid2d[i][j];
      if (Number.isFinite(v)) {
        sum += v;
        count += 1;
      }
    }
  }
  return count > 0 ? sum / count : null;
}

export default function OverviewPage({
  apiBaseUrl,
  health,
  climateInput,
  onSetClimateInput,
  steps,
  baselineResult,
  onSetBaselineResult,
  shockResults,
  activeScenarioId,
  selectedChannel,
  onSelectChannel,
  selectedDay,
  onSelectDay,
  onNavigate,
  onRefreshHealth,
}) {
  const [quickLoading, setQuickLoading] = useState(null);
  const [quickError, setQuickError] = useState(null);
  const [viewingObserved, setViewingObserved] = useState(false);
  const [selectedCell, setSelectedCell] = useState(null);

  const indiaMask = useMemo(() => getIndiaCellMask(), []);
  const layer = getClimateLayer(selectedChannel);
  const rollout = baselineResult?.rollout || null;
  const observedFrame = climateInput?.init_states?.[2] || null;
  const observedDate = climateInput?.metadata?.dates?.[2] || null;

  const dayIdx = rollout ? Math.max(0, Math.min(rollout.length - 1, selectedDay - 1)) : 0;
  const isShowingObserved = Boolean(observedFrame && (viewingObserved || !rollout));
  const activeFrame = isShowingObserved ? observedFrame : rollout ? rollout[dayIdx] : null;
  const timeLabel = isShowingObserved
    ? `Observed Input (init_states[-1]${observedDate ? ` · ${observedDate}` : ""})`
    : rollout
      ? `Day ${dayIdx + 1} (rollout[${dayIdx}])`
      : null;

  const grid2d = useMemo(
    () => (activeFrame ? extractLayerGrid2d(activeFrame, layer.key) : null),
    [activeFrame, layer.key]
  );
  const u2d = activeFrame ? activeFrame[2] : null;
  const v2d = activeFrame ? activeFrame[3] : null;

  const stats = useMemo(() => (grid2d ? computeFieldStats(grid2d) : null), [grid2d]);
  const indiaMean = useMemo(
    () => (grid2d ? computeIndiaTerritoryMean(grid2d, indiaMask) : null),
    [grid2d, indiaMask]
  );
  const rainIndicators = useMemo(
    () => (activeFrame ? computeRainfallIndicators(activeFrame, indiaMask) : null),
    [activeFrame, indiaMask]
  );

  const trendSeries = useMemo(() => buildRolloutTrendSeries(rollout), [rollout]);

  const completedShockIds = Object.keys(shockResults || {}).filter(
    (id) => shockResults[id]?.rollout?.length > 0
  );
  const activeShockTitle =
    completedShockIds.length > 0
      ? SHOCK_SCENARIOS.find((s) => s.id === activeScenarioId)?.title || completedShockIds[0]
      : null;

  const handleQuickRunSample = async (sample) => {
    setQuickLoading(sample.id);
    setQuickError(null);
    try {
      const res = await fetch(sample.path);
      if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${sample.path}`);
      const rawText = await res.text();
      const parsed = JSON.parse(rawText);
      const valid = validateClimateInput(parsed);
      if (!valid.ok) throw new Error(valid.error);

      const loadedInput = {
        ...valid.value,
        sourceName: sample.title,
        loadedAt: new Date().toLocaleTimeString(),
      };
      onSetClimateInput(loadedInput);

      const simResp = await simulateForecast({
        baseUrl: apiBaseUrl,
        initStates: loadedInput.init_states,
        doySincos: loadedInput.doy_sincos,
        steps,
        perturbation: null,
        useBase64: true,
      });

      onSetBaselineResult({
        rollout: simResp.rollout,
        inferenceMs: simResp.inference_ms,
        steps,
        doySincos: loadedInput.doy_sincos,
        sourceName: loadedInput.sourceName,
        initStatesRef: loadedInput.init_states,
        encoding: "base64 float32",
        ranAt: new Date().toLocaleTimeString(),
      });
      setViewingObserved(false);
      onSelectDay(1);
      onRefreshHealth?.();
    } catch (err) {
      setQuickError(err.message);
    } finally {
      setQuickLoading(null);
    }
  };

  const isHttpsToLocal =
    typeof window !== "undefined" &&
    window.location?.protocol === "https:" &&
    /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?/i.test(apiBaseUrl || "");

  const backendDiagnostic =
    health?.status === "error"
      ? `${health.error || `Cannot reach FastAPI backend at ${apiBaseUrl}.`} ${
          isHttpsToLocal
            ? "Hosted HTTPS UI targeting localhost:8000 — start the updated serve.py (with PNA + Vercel CORS headers) locally on port 8000, or configure a public backend URL in Topbar settings."
            : `Verify serve.py is running at ${apiBaseUrl} or update the backend URL in Topbar settings.`
        }`
      : null;

  const backendDiagnosticBanner = backendDiagnostic ? (
    <ErrorState
      title={`Backend Unreachable (${apiBaseUrl})`}
      message={backendDiagnostic}
      action={
        onRefreshHealth && (
          <button
            type="button"
            onClick={onRefreshHealth}
            className="rounded-lg border border-rose-400/40 bg-rose-900/50 px-3 py-1.5 text-xs font-medium text-rose-100 hover:bg-rose-800/60 transition-colors"
          >
            Retry /health
          </button>
        )
      }
    />
  ) : null;

  const emptyOverlay = !activeFrame ? (
    <div className="pointer-events-auto absolute bottom-10 left-3 right-3 sm:right-auto sm:max-w-lg z-[520] rounded-xl border border-cyan-500/35 bg-navy-950/92 p-3.5 shadow-2xl shadow-black/80 backdrop-blur-md space-y-2.5">
      <div>
        <div className="text-xs font-semibold text-cyan-200 flex items-center gap-1.5">
          <Database className="h-3.5 w-3.5 text-cyan-400" />
          Digital Twin Ready — Awaiting /simulate Rollout
        </div>
        <p className="mt-0.5 text-[11px] leading-relaxed text-slate-300">
          No weather values are fabricated before simulation. Load an authentic held-out ERA5 validation input or upload custom 3-day observations to populate the 32 × 36 India grid.
        </p>
      </div>

      {quickError && <ErrorState title="Quick Run Failed" message={quickError} />}

      <div className="flex flex-wrap gap-2">
        {REAL_SAMPLE_FILES.map((s) => (
          <button
            key={s.id}
            type="button"
            disabled={Boolean(quickLoading)}
            onClick={() => handleQuickRunSample(s)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-cyan-500 transition-colors disabled:opacity-50"
          >
            {quickLoading === s.id ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <PlayCircle className="h-3.5 w-3.5" />
            )}
            Run {s.id === "sw_monsoon" ? "Jul 2020 SW Monsoon" : "Oct 2020 Post-Monsoon"} ({steps}d)
          </button>
        ))}

        <button
          type="button"
          onClick={() => onNavigate("forecast")}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navy-900 px-3 py-1.5 text-[11px] font-medium text-slate-200 hover:border-cyan-400/50"
        >
          <Upload className="h-3.5 w-3.5 text-teal-300" />
          Upload Custom JSON
        </button>
      </div>
    </div>
  ) : null;

  return (
    <div className="space-y-4">
      {backendDiagnosticBanner}
      {/* MAIN COMMAND DECK: LEFT/CENTER HERO INDIA MAP (67%) + RIGHT TELEMETRY PANEL (33%) */}
      <div className="grid gap-4 xl:grid-cols-12 items-start">
        {/* LEFT / CENTER: Hero Interactive India Geospatial Map */}
        <section className="xl:col-span-8 rounded-2xl border border-slate-800/90 bg-navy-900/70 p-3.5 sm:p-4 space-y-3 shadow-lg shadow-black/30">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                India Geospatial Forecast Canvas · {layer.name}
              </h2>
              <p className="text-[11px] text-slate-400">{layer.description}</p>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => onNavigate("explorer")}
                className="rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1 text-[11px] font-medium text-slate-300 hover:border-cyan-400/50 hover:text-cyan-100"
              >
                Forecast Explorer
              </button>
              <button
                type="button"
                onClick={() => onNavigate("shocks")}
                className="inline-flex items-center gap-1 rounded-lg border border-amber-500/35 bg-amber-950/25 px-2.5 py-1 text-[11px] font-medium text-amber-200 hover:border-amber-400/60"
              >
                <Zap className="h-3 w-3" /> Scenario Lab
              </button>
            </div>
          </div>

          <ClimateLayerSelector selectedKey={selectedChannel} onChange={onSelectChannel} />

          <IndiaClimateMap
            mapId="overview-hero-map"
            grid2d={grid2d}
            u2d={u2d}
            v2d={v2d}
            layerMeta={layer}
            selectedDay={dayIdx + 1}
            timeLabel={timeLabel}
            scaleType={layer.scaleType}
            unit={layer.unit}
            digits={layer.digits}
            heightClass="h-[460px] sm:h-[520px] xl:h-[560px]"
            selectedCell={selectedCell}
            emptyOverlay={emptyOverlay}
            onSelectCell={(indices) =>
              setSelectedCell((prev) =>
                prev && prev.i === indices.i && prev.j === indices.j ? null : indices
              )
            }
          />
        </section>

        {/* RIGHT PANEL: Active Layer Metrics, Telemetry, Rainfall Thresholds & Interpretation */}
        <aside className="xl:col-span-4 space-y-3.5">
          {/* Selected Climate Variable Stats */}
          <div className="rounded-2xl border border-slate-800/90 bg-navy-900/75 p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  {isShowingObserved ? "Observed Input Field" : "Selected Climate Layer"}
                </div>
                <div className="text-base font-bold text-slate-50">{layer.name}</div>
              </div>
              <span className="rounded-md border border-cyan-500/30 bg-cyan-950/60 px-2 py-0.5 font-mono text-[11px] text-cyan-200">
                {layer.backendVar} ({layer.unit})
              </span>
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div className="rounded-xl border border-slate-800 bg-navy-950/75 p-2.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">Grid Min</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-sky-200">
                  {stats ? `${stats.min.toFixed(layer.digits)} ${layer.unit}` : "—"}
                </div>
              </div>
              <div className="rounded-xl border border-cyan-500/25 bg-navy-950/85 p-2.5">
                <div className="text-[10px] uppercase tracking-wider text-cyan-300/90">Grid Mean</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-cyan-100">
                  {stats ? `${stats.mean.toFixed(layer.digits)} ${layer.unit}` : "—"}
                </div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-navy-950/75 p-2.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">Grid Max</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-amber-200">
                  {stats ? `${stats.max.toFixed(layer.digits)} ${layer.unit}` : "—"}
                </div>
              </div>
            </div>

            {indiaMean !== null && (
              <div className="flex items-center justify-between rounded-lg border border-emerald-500/25 bg-emerald-950/20 px-3 py-1.5 text-xs">
                <span className="text-emerald-200/90">India Boundary Mean</span>
                <span className="font-mono font-semibold text-emerald-200">
                  {indiaMean.toFixed(layer.digits)} {layer.unit}
                </span>
              </div>
            )}
          </div>

          {/* Observed Input vs Forecast Rollout Status */}
          <div className="rounded-2xl border border-slate-800/90 bg-navy-900/75 p-4 space-y-2 text-xs">
            <div className="flex items-center justify-between text-slate-300 font-semibold pb-1 border-b border-slate-800/80">
              <span className="inline-flex items-center gap-1.5">
                <Activity className="h-3.5 w-3.5 text-cyan-400" />
                Input & Rollout Telemetry
              </span>
              <span className="font-mono text-[11px] text-cyan-300">Offline CPU</span>
            </div>

            <div className="flex items-start justify-between gap-3">
              <span className="text-slate-400 shrink-0">Latest Observed Input</span>
              <span
                className={`font-mono text-right leading-snug ${
                  climateInput ? "text-emerald-300" : "text-slate-500"
                }`}
              >
                {climateInput
                  ? `${climateInput.sourceName}${observedDate ? ` (${observedDate})` : ""}`
                  : "Awaiting JSON"}
              </span>
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-400">Active View State</span>
              <span className="font-mono text-slate-100">
                {isShowingObserved
                  ? "Obs T-0 (init_states[-1])"
                  : rollout
                    ? `Day ${dayIdx + 1}/${rollout.length} · rollout[${dayIdx}]`
                    : "Not simulated"}
              </span>
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-400">Model Inference Time</span>
              <span className="font-mono text-cyan-200">
                {typeof baselineResult?.inferenceMs === "number"
                  ? `${baselineResult.inferenceMs.toFixed(2)} ms`
                  : "—"}
              </span>
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-400">Scenario Status</span>
              <span className={`font-mono ${activeShockTitle ? "text-amber-200" : "text-slate-500"}`}>
                {activeShockTitle || "Prime (Baseline) Only"}
              </span>
            </div>

            {observedFrame && rollout && (
              <div className="pt-1 border-t border-slate-800/80 flex items-center justify-between gap-2">
                <span className="text-[11px] text-slate-400">Compare initial state:</span>
                <button
                  type="button"
                  onClick={() => setViewingObserved((v) => !v)}
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 font-mono text-[11px] transition-colors ${
                    isShowingObserved
                      ? "border-emerald-400 bg-emerald-500/20 text-emerald-100"
                      : "border-slate-700 bg-navy-950 text-slate-300 hover:border-emerald-400/50"
                  }`}
                >
                  <Eye className="h-3 w-3" />
                  {isShowingObserved ? `Return to Forecast D${dayIdx + 1}` : "Inspect Obs (T-0)"}
                </button>
              </div>
            )}
          </div>

          {/* Priority 5: Basic Quantitative Rainfall Threshold Indicators */}
          {rainIndicators && (
            <div className="rounded-2xl border border-slate-800/90 bg-navy-900/75 p-4 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  <Droplets className="h-3.5 w-3.5 text-cyan-400" />
                  Rainfall Threshold Indicators
                </span>
                <span className="font-mono text-[10px] text-slate-400">From tp (mm/day)</span>
              </div>
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-lg border border-slate-800 bg-navy-950/70 px-2.5 py-2">
                  <div className="text-[10px] text-slate-400">Heavy Rain (≥10 mm/d)</div>
                  <div className="font-mono font-semibold text-cyan-200">
                    {rainIndicators.heavyCells} grid cells{" "}
                    <span className="text-[10px] font-normal text-slate-400">
                      ({rainIndicators.indiaHeavyCells} India)
                    </span>
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-navy-950/70 px-2.5 py-2">
                  <div className="text-[10px] text-slate-400">Intense Rain (≥30 mm/d)</div>
                  <div className="font-mono font-semibold text-amber-200">
                    {rainIndicators.intenseCells} grid cells
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Grid Cell Inspector */}
          <GridCellInspector
            selectedCell={selectedCell}
            onClearCell={() => setSelectedCell(null)}
            stepFrame={activeFrame}
            observedFrame={observedFrame}
            rollout={rollout}
            selectedLayerKey={selectedChannel}
            selectedDay={dayIdx + 1}
            isShowingObserved={isShowingObserved}
            compact
          />

          {/* Quantitative Climate Interpretation Panel */}
          <ClimateInterpretationPanel
            stepFrame={activeFrame}
            selectedDay={isShowingObserved ? "Obs (T-0)" : dayIdx + 1}
          />
        </aside>
      </div>

      {/* BOTTOM SECTION: INTERACTIVE FORECAST TIMELINE + 3 TREND CHARTS */}
      <section className="space-y-4">
        {rollout ? (
          <ForecastTimeline
            steps={rollout.length}
            selectedDay={dayIdx + 1}
            onChange={onSelectDay}
            showObservedOption={Boolean(observedFrame)}
            viewingObserved={isShowingObserved}
            onSelectObserved={setViewingObserved}
            observedDate={observedDate}
          />
        ) : (
          <div className="rounded-xl border border-dashed border-slate-800 bg-navy-900/50 px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
            <span>Forecast Day 1–14 Timeline activates automatically after running /simulate.</span>
            <button
              type="button"
              onClick={() => onNavigate("forecast")}
              className="text-cyan-300 hover:text-cyan-200 font-medium"
            >
              Open Forecast Studio →
            </button>
          </div>
        )}

        <div className="grid gap-4 lg:grid-cols-3">
          {/* Temperature Trend Chart (°C) */}
          <div className="rounded-xl border border-slate-800/90 bg-navy-900/75 p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-100">
                <Thermometer className="h-3.5 w-3.5 text-amber-300" />
                Temperature Trend (°C)
              </span>
              <span className="font-mono text-[10px] text-slate-400">t2m − 273.15</span>
            </div>
            {trendSeries.length > 0 ? (
              <div className="h-44 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trendSeries} margin={{ top: 6, right: 8, left: -14, bottom: 0 }}>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                    <XAxis dataKey="day" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} domain={["auto", "auto"]} />
                    {!isShowingObserved && (
                      <ReferenceLine x={`D${dayIdx + 1}`} stroke="#22d3ee" strokeDasharray="3 3" />
                    )}
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#071020",
                        borderColor: "#1e3a5f",
                        borderRadius: "8px",
                        fontSize: "11px",
                      }}
                      formatter={(v, n) => [`${v} °C`, n]}
                    />
                    <Line type="monotone" dataKey="tempMax" name="Max" stroke="#fbbf24" strokeWidth={1.4} dot={false} />
                    <Line type="monotone" dataKey="tempMean" name="Mean" stroke="#f97316" strokeWidth={2.2} dot={{ r: 2 }} />
                    <Line type="monotone" dataKey="tempMin" name="Min" stroke="#38bdf8" strokeWidth={1.4} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="h-44 flex items-center justify-center rounded-lg border border-dashed border-slate-800 bg-navy-950/50 text-[11px] text-slate-500 text-center px-4">
                Awaiting forecast rollout to plot Day 1–N 2m temperature trajectory.
              </div>
            )}
          </div>

          {/* Rainfall Trend Chart (mm/day) */}
          <div className="rounded-xl border border-slate-800/90 bg-navy-900/75 p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-100">
                <CloudRain className="h-3.5 w-3.5 text-cyan-300" />
                Rainfall Trend (mm/day)
              </span>
              <span className="font-mono text-[10px] text-slate-400">tp</span>
            </div>
            {trendSeries.length > 0 ? (
              <div className="h-44 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trendSeries} margin={{ top: 6, right: 8, left: -14, bottom: 0 }}>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                    <XAxis dataKey="day" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} domain={[0, "auto"]} />
                    {!isShowingObserved && (
                      <ReferenceLine x={`D${dayIdx + 1}`} stroke="#22d3ee" strokeDasharray="3 3" />
                    )}
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#071020",
                        borderColor: "#1e3a5f",
                        borderRadius: "8px",
                        fontSize: "11px",
                      }}
                      formatter={(v, n) => [`${v} mm/day`, n]}
                    />
                    <Line type="monotone" dataKey="rainMax" name="Peak Cell" stroke="#a3e635" strokeWidth={1.6} dot={false} />
                    <Line type="monotone" dataKey="rainMean" name="Domain Mean" stroke="#22d3ee" strokeWidth={2.2} dot={{ r: 2 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="h-44 flex items-center justify-center rounded-lg border border-dashed border-slate-800 bg-navy-950/50 text-[11px] text-slate-500 text-center px-4">
                Awaiting forecast rollout to plot Day 1–N daily precipitation trajectory.
              </div>
            )}
          </div>

          {/* Wind Speed Trend Chart (m/s) */}
          <div className="rounded-xl border border-slate-800/90 bg-navy-900/75 p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-100">
                <Wind className="h-3.5 w-3.5 text-teal-300" />
                10m Wind Trend (m/s)
              </span>
              <span className="font-mono text-[10px] text-slate-400">√(u10²+v10²)</span>
            </div>
            {trendSeries.length > 0 ? (
              <div className="h-44 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trendSeries} margin={{ top: 6, right: 8, left: -14, bottom: 0 }}>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                    <XAxis dataKey="day" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} domain={[0, "auto"]} />
                    {!isShowingObserved && (
                      <ReferenceLine x={`D${dayIdx + 1}`} stroke="#22d3ee" strokeDasharray="3 3" />
                    )}
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#071020",
                        borderColor: "#1e3a5f",
                        borderRadius: "8px",
                        fontSize: "11px",
                      }}
                      formatter={(v, n) => [`${v} m/s`, n]}
                    />
                    <Line type="monotone" dataKey="windMax" name="Peak Wind" stroke="#fbbf24" strokeWidth={1.6} dot={false} />
                    <Line type="monotone" dataKey="windMean" name="Domain Mean" stroke="#2dd4bf" strokeWidth={2.2} dot={{ r: 2 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="h-44 flex items-center justify-center rounded-lg border border-dashed border-slate-800 bg-navy-950/50 text-[11px] text-slate-500 text-center px-4">
                Awaiting forecast rollout to plot Day 1–N 10m wind speed trajectory.
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
