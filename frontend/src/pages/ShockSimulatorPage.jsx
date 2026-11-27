import React, { useState } from "react";
import { Zap, Play, PlayCircle, GitCompare, CheckCircle2, Link2 } from "lucide-react";
import { CHANNELS } from "../constants/climate";
import { SHOCK_SCENARIOS, buildShockPerturbation } from "../utils/shocks";
import { computeDiffStats } from "../utils/validation";
import { simulateForecast } from "../services/api";
import ShockScenarioCard from "../components/ShockScenarioCard";
import ClimateLayerSelector from "../components/ClimateLayerSelector";
import ForecastTimeline from "../components/ForecastTimeline";
import GeospatialComparisonPanel from "../components/GeospatialComparisonPanel";
import LoadingState from "../components/LoadingState";
import ErrorState from "../components/ErrorState";
import EmptyState from "../components/EmptyState";

export default function ShockSimulatorPage({
  apiBaseUrl,
  climateInput,
  steps,
  baselineResult,
  onSetBaselineResult,
  shockResults,
  onSetShockResult,
  activeScenarioId,
  onSelectScenarioId,
  selectedChannel,
  onSelectChannel,
  selectedDay,
  onSelectDay,
  onNavigate,
}) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [showVectors, setShowVectors] = useState(false);
  const [syncMaps, setSyncMaps] = useState(true);

  if (!climateInput) {
    return (
      <EmptyState
        icon={Zap}
        title="Supply Valid Climate Input Before Simulating Shocks"
        description="Perturbations such as Warm Bay of Bengal (+3.0 K t2m, +15% TCWV) and Arabian Sea Monsoon Stall (-40% U10/V10) are computed directly from your uploaded 3-day climate observations."
        action={
          <button
            type="button"
            onClick={() => onNavigate("forecast")}
            className="inline-flex items-center gap-2 rounded-xl bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500"
          >
            <PlayCircle className="h-4 w-4" />
            Upload Input in Forecast Studio
          </button>
        }
      />
    );
  }

  const ensureBaseline = async () => {
    let base = baselineResult;
    const needsFreshBaseline =
      !base || base.steps !== steps || base.initStatesRef !== climateInput.init_states;

    if (needsFreshBaseline) {
      const bResp = await simulateForecast({
        baseUrl: apiBaseUrl,
        initStates: climateInput.init_states,
        doySincos: climateInput.doy_sincos,
        steps,
        perturbation: null,
        useBase64: true,
      });
      base = {
        rollout: bResp.rollout,
        inferenceMs: bResp.inference_ms,
        steps,
        doySincos: climateInput.doy_sincos,
        sourceName: climateInput.sourceName,
        initStatesRef: climateInput.init_states,
        encoding: "base64 float32",
        ranAt: new Date().toLocaleTimeString(),
      };
      onSetBaselineResult(base);
    }
    return base;
  };

  const runScenarioById = async (scenarioId) => {
    const lastState = climateInput.init_states[2];
    const { perturbation, affectedCells } = buildShockPerturbation(scenarioId, lastState);
    const sResp = await simulateForecast({
      baseUrl: apiBaseUrl,
      initStates: climateInput.init_states,
      doySincos: climateInput.doy_sincos,
      steps,
      perturbation,
      useBase64: true,
    });
    onSetShockResult(scenarioId, {
      scenarioId,
      rollout: sResp.rollout,
      inferenceMs: sResp.inference_ms,
      steps,
      affectedCells,
      ranAt: new Date().toLocaleTimeString(),
    });
  };

  const handleRunShock = async () => {
    setLoading(true);
    setError(null);
    try {
      await ensureBaseline();
      await runScenarioById(activeScenarioId);
      onSelectDay(Math.min(selectedDay, steps));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleRunAllScenarios = async () => {
    setLoading(true);
    setError(null);
    try {
      await ensureBaseline();
      for (const sc of SHOCK_SCENARIOS) {
        await runScenarioById(sc.id);
      }
      onSelectDay(Math.min(selectedDay, steps));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const scenario = SHOCK_SCENARIOS.find((s) => s.id === activeScenarioId) || SHOCK_SCENARIOS[0];
  const currentShock = shockResults[activeScenarioId];
  const canCompare =
    baselineResult?.rollout &&
    currentShock?.rollout &&
    baselineResult.rollout.length === currentShock.rollout.length;

  const chSummaryDay = Math.max(0, Math.min(steps - 1, selectedDay - 1));
  const allChannelDeltas = canCompare
    ? CHANNELS.map((c) => {
        const ds = computeDiffStats(
          baselineResult.rollout[chSummaryDay][c.index],
          currentShock.rollout[chSummaryDay][c.index]
        );
        return { channel: c, ...ds };
      })
    : [];

  return (
    <div className="space-y-5">
      {/* Scenario Selection */}
      <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Select Perturbation Scenario (
              <code className="font-mono text-cyan-300">init_states[-1]</code> Only)
            </h2>
            <p className="text-xs text-slate-400">
              Perturbations are simulated what-if experiments computed using the exact backend contract; outcomes evolve dynamically from synoptic conditions.
            </p>
          </div>
          <span className="font-mono text-xs text-slate-400">Horizon: {steps} days</span>
        </div>

        <div className="grid gap-3 md:grid-cols-3">
          {SHOCK_SCENARIOS.map((sc) => (
            <ShockScenarioCard
              key={sc.id}
              scenario={sc}
              selected={sc.id === activeScenarioId}
              onSelect={onSelectScenarioId}
            />
          ))}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              disabled={loading}
              onClick={handleRunShock}
              className="inline-flex items-center gap-2 rounded-xl bg-cyan-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-cyan-500 transition-colors disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {loading ? "Simulating Prime & Multiverse..." : `Simulate "${scenario.title}" (${steps}d)`}
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={handleRunAllScenarios}
              className="inline-flex items-center gap-2 rounded-xl border border-teal-500/45 bg-teal-950/35 px-4 py-2.5 text-xs font-semibold text-teal-200 hover:border-teal-400 hover:bg-teal-950/60 transition-colors disabled:opacity-50"
            >
              <Zap className="h-3.5 w-3.5" />
              Run All 3 Scenarios ({steps}d)
            </button>
          </div>

          {canCompare && (
            <button
              type="button"
              onClick={() => onNavigate("compare")}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-navy-950 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-400"
            >
              <GitCompare className="h-3.5 w-3.5 text-cyan-300" /> Open Comparison Maps
            </button>
          )}
        </div>

        {error && <ErrorState title="Shock Simulation Failed" message={error} />}
        {loading && (
          <LoadingState
            title={`Executing "${scenario.title}" perturbation through /simulate...`}
            detail="Computing baseline + perturbed physical rollouts cleanly on CPU."
          />
        )}
      </div>

      {/* Results & Geospatial Comparison */}
      {canCompare && !loading && (
        <div className="space-y-4">
          <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 px-4 py-2.5 text-xs text-amber-200 flex flex-wrap items-center justify-between gap-2">
            <span>
              <strong>Multiverse Scenario Simulation:</strong> Maps compare unperturbed Prime (Baseline) vs <code className="font-mono">{scenario.title}</code> (Multiverse) and compute <code className="font-mono">Multiverse − Prime</code> directly from <code className="font-mono">/simulate</code>.
            </span>
            <span className="font-mono text-[11px] text-amber-300">
              Perturbed cells: {currentShock.affectedCells} · Inference {currentShock.inferenceMs.toFixed(1)} ms
            </span>
          </div>

          <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-emerald-200">
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                <span>
                  {scenario.title} Ready (Prime {baselineResult.inferenceMs.toFixed(1)} ms / Multiverse {currentShock.inferenceMs.toFixed(1)} ms)
                </span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setSyncMaps((v) => !v)}
                  className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs ${
                    syncMaps
                      ? "border-teal-400/60 bg-teal-500/15 text-teal-100"
                      : "border-slate-700 bg-navy-950 text-slate-400"
                  }`}
                >
                  <Link2 className="h-3 w-3" /> Sync Maps {syncMaps ? "ON" : "OFF"}
                </button>
                <button
                  type="button"
                  onClick={() => setShowVectors((v) => !v)}
                  className={`rounded-lg border px-2.5 py-1 text-xs ${
                    showVectors
                      ? "border-cyan-400/60 bg-cyan-500/15 text-cyan-100"
                      : "border-slate-700 bg-navy-950 text-slate-400"
                  }`}
                >
                  Vectors {showVectors ? "ON" : "OFF"}
                </button>
              </div>
            </div>

            {activeScenarioId === "null" && (
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/25 px-3 py-2 font-mono text-xs text-emerald-200">
                Zero-Shock Determinism Check: Max |Multiverse − Prime| across all 6 channels on Day{" "}
                {chSummaryDay + 1} ={" "}
                {Math.max(...allChannelDeltas.map((d) => d.absMax)).toExponential(3)}
              </div>
            )}

            <ClimateLayerSelector selectedKey={selectedChannel} onChange={onSelectChannel} />
            <ForecastTimeline
              steps={baselineResult.rollout.length}
              selectedDay={chSummaryDay + 1}
              onChange={onSelectDay}
            />
          </div>

          <GeospatialComparisonPanel
            baselineRollout={baselineResult.rollout}
            shockRollout={currentShock.rollout}
            scenarioTitle={scenario.title}
            scenarioId={activeScenarioId}
            layerKey={selectedChannel}
            selectedDay={chSummaryDay + 1}
            showVectors={showVectors}
            syncMaps={syncMaps}
          />
        </div>
      )}
    </div>
  );
}
