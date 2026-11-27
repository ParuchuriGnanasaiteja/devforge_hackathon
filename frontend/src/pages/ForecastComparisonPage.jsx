import React, { useState } from "react";
import { GitCompare, Link2, Zap } from "lucide-react";
import { CHANNELS } from "../constants/climate";
import { extractLayerGrid2d } from "../utils/climateLayers";
import { SHOCK_SCENARIOS } from "../utils/shocks";
import { computeDiffStats, computeFieldStats } from "../utils/validation";
import ClimateLayerSelector from "../components/ClimateLayerSelector";
import ForecastTimeline from "../components/ForecastTimeline";
import GeospatialComparisonPanel from "../components/GeospatialComparisonPanel";
import EmptyState from "../components/EmptyState";

export default function ForecastComparisonPage({
  baselineResult,
  shockResults,
  activeScenarioId,
  onSelectScenarioId,
  selectedChannel,
  onSelectChannel,
  selectedDay,
  onSelectDay,
  onNavigate,
}) {
  const [showVectors, setShowVectors] = useState(true);
  const [syncMaps, setSyncMaps] = useState(true);

  const completedIds = Object.keys(shockResults || {}).filter(
    (id) => shockResults[id]?.rollout?.length === baselineResult?.rollout?.length
  );

  if (!baselineResult?.rollout || completedIds.length === 0) {
    return (
      <EmptyState
        icon={GitCompare}
        title="No Baseline-vs-Shock Comparison Available Yet"
        description="Run at least one perturbation scenario in Shock Simulator (Warm Bay of Bengal, Arabian Sea Monsoon Stall, or No Shock) alongside a baseline rollout to compare synchronized India climate maps."
        action={
          <button
            type="button"
            onClick={() => onNavigate("shocks")}
            className="inline-flex items-center gap-2 rounded-xl bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500"
          >
            <Zap className="h-4 w-4" />
            Open Shock Simulator
          </button>
        }
      />
    );
  }

  const chosenId = completedIds.includes(activeScenarioId) ? activeScenarioId : completedIds[0];
  const scenario = SHOCK_SCENARIOS.find((s) => s.id === chosenId) || SHOCK_SCENARIOS[0];
  const shock = shockResults[chosenId];
  const dayIdx = Math.max(0, Math.min(baselineResult.rollout.length - 1, selectedDay - 1));

  const tableRows = CHANNELS.map((c) => {
    const b2d = baselineResult.rollout[dayIdx][c.index];
    const s2d = shock.rollout[dayIdx][c.index];
    const bs = computeFieldStats(b2d);
    const ss = computeFieldStats(s2d);
    const ds = computeDiffStats(b2d, s2d);
    return { ch: c, bs, ss, ds };
  });

  const multiScenarioRows = completedIds.map((id) => {
    const sc = SHOCK_SCENARIOS.find((x) => x.id === id);
    const sRollout = shockResults[id].rollout;
    const tDelta = computeDiffStats(
      extractLayerGrid2d(baselineResult.rollout[dayIdx], "t2m"),
      extractLayerGrid2d(sRollout[dayIdx], "t2m")
    );
    const rDelta = computeDiffStats(
      extractLayerGrid2d(baselineResult.rollout[dayIdx], "tp"),
      extractLayerGrid2d(sRollout[dayIdx], "tp")
    );
    const wDelta = computeDiffStats(
      extractLayerGrid2d(baselineResult.rollout[dayIdx], "wind"),
      extractLayerGrid2d(sRollout[dayIdx], "wind")
    );
    return {
      id,
      title: sc?.title || id,
      inferenceMs: shockResults[id].inferenceMs,
      tDelta,
      rDelta,
      wDelta,
    };
  });

  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 px-4 py-2.5 text-xs text-amber-200 flex flex-wrap items-center justify-between gap-2">
        <span>
          <strong>Multiverse vs Prime Comparison:</strong> Synchronized Prime (Baseline) vs Multiverse (<code className="font-mono">{scenario.title}</code>) vs Spatial Difference (Multiverse − Prime) from <code className="font-mono">/simulate</code>.
        </span>
        <span className="font-mono text-[11px] text-cyan-200">
          Sync: {syncMaps ? "Zoom & Pan Locked" : "Independent"}
        </span>
      </div>

      <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-4 space-y-3.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Geospatial Comparison — Lead Day {dayIdx + 1} of {baselineResult.rollout.length}
            </h2>
            <p className="text-xs text-slate-400">
              Pan or zoom any map to inspect regional climate impacts simultaneously across all three panels.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {completedIds.map((id) => {
              const sc = SHOCK_SCENARIOS.find((x) => x.id === id);
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => onSelectScenarioId(id)}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-medium ${
                    id === chosenId
                      ? "border-cyan-400 bg-cyan-500/20 text-cyan-100"
                      : "border-slate-700 bg-navy-950 text-slate-300 hover:border-slate-500"
                  }`}
                >
                  {sc?.title || id}
                </button>
              );
            })}
            <button
              type="button"
              onClick={() => setSyncMaps((v) => !v)}
              className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs ${
                syncMaps
                  ? "border-teal-400/60 bg-teal-500/15 text-teal-100"
                  : "border-slate-700 text-slate-400"
              }`}
            >
              <Link2 className="h-3.5 w-3.5" /> Sync {syncMaps ? "ON" : "OFF"}
            </button>
            <button
              type="button"
              onClick={() => setShowVectors((v) => !v)}
              className={`rounded-lg border px-2.5 py-1.5 text-xs ${
                showVectors
                  ? "border-cyan-400/60 bg-cyan-500/15 text-cyan-100"
                  : "border-slate-700 text-slate-400"
              }`}
            >
              Vectors {showVectors ? "ON" : "OFF"}
            </button>
          </div>
        </div>

        <ClimateLayerSelector selectedKey={selectedChannel} onChange={onSelectChannel} />
        <ForecastTimeline
          steps={baselineResult.rollout.length}
          selectedDay={dayIdx + 1}
          onChange={onSelectDay}
        />
      </div>

      <GeospatialComparisonPanel
        baselineRollout={baselineResult.rollout}
        shockRollout={shock.rollout}
        scenarioTitle={scenario.title}
        scenarioId={chosenId}
        layerKey={selectedChannel}
        selectedDay={dayIdx + 1}
        showVectors={showVectors}
        syncMaps={syncMaps}
      />

      {/* Completed Scenarios Matrix (Baseline vs Warm Bay of Bengal vs Monsoon Stall) */}
      {multiScenarioRows.length > 1 && (
        <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-4">
          <h3 className="text-sm font-semibold text-slate-100 mb-3">
            Cross-Scenario Comparison Summary (Lead Day {dayIdx + 1} vs Prime Baseline)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-4">Scenario</th>
                  <th className="py-2 pr-4">Temp Mean Δ (°C)</th>
                  <th className="py-2 pr-4">Rainfall Mean Δ (mm/d)</th>
                  <th className="py-2 pr-4">Wind |V| Mean Δ (m/s)</th>
                  <th className="py-2 pr-4">Rainfall Peak |Δ|</th>
                  <th className="py-2">Inference</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                {multiScenarioRows.map((row) => (
                  <tr key={row.id} className={row.id === chosenId ? "bg-cyan-500/10" : ""}>
                    <td className="py-2 pr-4 font-sans font-medium text-slate-100">
                      <button
                        type="button"
                        onClick={() => onSelectScenarioId(row.id)}
                        className="hover:text-cyan-200 text-left"
                      >
                        {row.title}
                      </button>
                    </td>
                    <td className="py-2 pr-4 text-amber-200">
                      {row.tDelta.mean >= 0 ? "+" : ""}
                      {row.tDelta.mean.toFixed(3)} °C
                    </td>
                    <td className="py-2 pr-4 text-cyan-200">
                      {row.rDelta.mean >= 0 ? "+" : ""}
                      {row.rDelta.mean.toFixed(3)} mm/d
                    </td>
                    <td className="py-2 pr-4 text-teal-200">
                      {row.wDelta.mean >= 0 ? "+" : ""}
                      {row.wDelta.mean.toFixed(3)} m/s
                    </td>
                    <td className="py-2 pr-4">{row.rDelta.absMax.toFixed(3)} mm/d</td>
                    <td className="py-2 text-slate-300">{row.inferenceMs.toFixed(1)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* All 6 Backend Channels Summary Table */}
      <div className="rounded-xl border border-slate-800 bg-navy-900/70 p-4">
        <h3 className="text-sm font-semibold text-slate-100 mb-3">
          All-Channel Summary Comparison (Lead Day {dayIdx + 1} · {scenario.title})
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4">Backend Channel</th>
                <th className="py-2 pr-4">Unit</th>
                <th className="py-2 pr-4">Prime (Baseline) Mean</th>
                <th className="py-2 pr-4">Multiverse Mean</th>
                <th className="py-2 pr-4">Multiverse − Prime</th>
                <th className="py-2">Max |Delta|</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
              {tableRows.map(({ ch, bs, ss, ds }) => {
                const isTemp = ch.key === "t2m";
                const isPress = ch.key === "msl";
                return (
                  <tr key={ch.key}>
                    <td className="py-2 pr-4 font-sans font-medium text-slate-100">
                      {ch.shortName} <span className="font-mono text-cyan-300">({ch.key})</span>
                    </td>
                    <td className="py-2 pr-4 text-slate-400">
                      {isTemp ? "°C (K)" : isPress ? "hPa (Pa)" : ch.unit}
                    </td>
                    <td className="py-2 pr-4">
                      {isTemp
                        ? `${(bs.mean - 273.15).toFixed(2)} °C (${bs.mean.toFixed(2)} K)`
                        : isPress
                          ? `${(bs.mean / 100).toFixed(2)} hPa (${Math.round(bs.mean)} Pa)`
                          : bs.mean.toFixed(ch.digits)}
                    </td>
                    <td className="py-2 pr-4">
                      {isTemp
                        ? `${(ss.mean - 273.15).toFixed(2)} °C (${ss.mean.toFixed(2)} K)`
                        : isPress
                          ? `${(ss.mean / 100).toFixed(2)} hPa (${Math.round(ss.mean)} Pa)`
                          : ss.mean.toFixed(ch.digits)}
                    </td>
                    <td className="py-2 pr-4 text-cyan-200">
                      {isPress
                        ? `${ds.mean >= 0 ? "+" : ""}${(ds.mean / 100).toFixed(2)} hPa`
                        : `${ds.mean >= 0 ? "+" : ""}${ds.mean.toFixed(ch.digits + 2)} ${
                            isTemp ? "°C" : ch.unit
                          }`}
                    </td>
                    <td className="py-2 text-amber-200">
                      {isPress
                        ? `${(ds.absMax / 100).toFixed(2)} hPa`
                        : `${ds.absMax.toFixed(ch.digits + 2)} ${isTemp ? "°C" : ch.unit}`}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
