import React, { useMemo, useRef, useState } from "react";
import { Play, Square, CheckCircle2, Globe2, Zap } from "lucide-react";
import { FORECAST_PRESET_DAYS } from "../constants/climate";
import InputUploader from "../components/InputUploader";
import ClimateLayerSelector from "../components/ClimateLayerSelector";
import ForecastTimeline from "../components/ForecastTimeline";
import IndiaClimateMap from "../components/IndiaClimateMap";
import ForecastSummary from "../components/ForecastSummary";
import LoadingState from "../components/LoadingState";
import ErrorState from "../components/ErrorState";
import { simulateForecast } from "../services/api";
import { extractLayerGrid2d, getClimateLayer } from "../utils/climateLayers";

export default function ForecastStudioPage({
  apiBaseUrl,
  climateInput,
  onSetClimateInput,
  onClearInput,
  steps,
  onSetSteps,
  baselineResult,
  onSetBaselineResult,
  selectedChannel,
  onSelectChannel,
  selectedDay,
  onSelectDay,
  onNavigate,
  onRefreshHealth,
}) {
  const [useBase64, setUseBase64] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);

  const handleRunForecast = async () => {
    if (!climateInput) return;
    setLoading(true);
    setError(null);
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const resp = await simulateForecast({
        baseUrl: apiBaseUrl,
        initStates: climateInput.init_states,
        doySincos: climateInput.doy_sincos,
        steps,
        perturbation: null,
        useBase64,
        signal: controller.signal,
      });
      onSetBaselineResult({
        rollout: resp.rollout,
        inferenceMs: resp.inference_ms,
        steps,
        doySincos: climateInput.doy_sincos,
        sourceName: climateInput.sourceName,
        initStatesRef: climateInput.init_states,
        encoding: useBase64 ? "base64 float32" : "JSON nested lists",
        ranAt: new Date().toLocaleTimeString(),
      });
      onSelectDay(Math.min(selectedDay, steps));
      onRefreshHealth?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
      abortRef.current = null;
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
  };

  const layer = getClimateLayer(selectedChannel);
  const activeRollout = baselineResult?.rollout;
  const dayIdx = activeRollout
    ? Math.max(0, Math.min(activeRollout.length - 1, selectedDay - 1))
    : 0;
  const activeGrid2d = useMemo(
    () => (activeRollout ? extractLayerGrid2d(activeRollout[dayIdx], layer.key) : null),
    [activeRollout, dayIdx, layer.key]
  );

  return (
    <div className="space-y-5">
      <div className="grid gap-5 xl:grid-cols-12">
        {/* Left column: Input Upload */}
        <div className="xl:col-span-6 space-y-4">
          <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100">
                Step 1–2: Supply & Validate Climate Input
              </h2>
              <span className="font-mono text-[11px] text-cyan-300">(3, 6, 32, 36)</span>
            </div>
            <InputUploader
              climateInput={climateInput}
              onValidInput={onSetClimateInput}
              onClearInput={onClearInput}
            />
          </div>
        </div>

        {/* Right column: Horizon & Simulate Execution */}
        <div className="xl:col-span-6 space-y-4">
          <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-5 space-y-5">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Step 3–4: Configure Horizon & Execute{" "}
                <code className="font-mono text-cyan-300">/simulate</code>
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                Select between 1 and 14 autoregressive daily forecast steps using the offline FastAPI CPU inference endpoint.
              </p>
            </div>

            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">Forecast Duration</span>
                <span className="font-mono font-semibold text-cyan-300">
                  {steps} {steps === 1 ? "day" : "days"}
                </span>
              </div>
              <div className="flex flex-wrap gap-2">
                {FORECAST_PRESET_DAYS.map((d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => onSetSteps(d)}
                    className={`rounded-lg border px-3 py-1.5 font-mono text-xs transition-colors ${
                      steps === d
                        ? "border-cyan-400 bg-cyan-500/20 text-cyan-100 font-semibold"
                        : "border-slate-800 bg-navy-950 text-slate-400 hover:border-slate-600"
                    }`}
                  >
                    {d} {d === 1 ? "Day" : "Days"}
                  </button>
                ))}
              </div>
              <input
                type="range"
                min={1}
                max={14}
                step={1}
                value={steps}
                onChange={(e) => onSetSteps(Number(e.target.value))}
                className="w-full accent-cyan-400 cursor-pointer"
                aria-label="Forecast horizon slider (1-14 days)"
              />
              <div className="flex justify-between font-mono text-[10px] text-slate-500">
                <span>1 day</span>
                <span>7 days</span>
                <span>14 days</span>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-navy-950/70 px-3 py-2.5 text-xs">
              <span className="text-slate-300">Wire Payload Format</span>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => setUseBase64(true)}
                  className={`rounded-md px-2.5 py-1 font-mono text-[11px] ${
                    useBase64 ? "bg-cyan-600 text-white" : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Base64 float32
                </button>
                <button
                  type="button"
                  onClick={() => setUseBase64(false)}
                  className={`rounded-md px-2.5 py-1 font-mono text-[11px] ${
                    !useBase64 ? "bg-cyan-600 text-white" : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Nested JSON
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={!climateInput || loading}
                onClick={handleRunForecast}
                className="inline-flex items-center gap-2 rounded-xl bg-cyan-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-cyan-500 transition-colors disabled:opacity-45 disabled:cursor-not-allowed"
              >
                <Play className="h-4 w-4" />
                {loading ? "Running /simulate..." : `Run ${steps}-Day Baseline Forecast`}
              </button>
              {loading && (
                <button
                  type="button"
                  onClick={handleCancel}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-navy-950 px-3.5 py-2.5 text-xs font-medium text-slate-300 hover:border-rose-500/40"
                >
                  <Square className="h-3.5 w-3.5" /> Cancel
                </button>
              )}
            </div>

            {!climateInput && (
              <p className="text-xs text-amber-200/80">
                Upload or load a valid 3-day JSON climate input on the left to enable simulation.
              </p>
            )}

            {error && <ErrorState title="Backend Simulation Error" message={error} />}
            {loading && (
              <LoadingState
                title={`Simulating ${steps}-day forecast on MonsoonVerse-PhysicsUNet-v4...`}
                detail="Sending validated (3, 6, 32, 36) physical states to POST /simulate."
              />
            )}

            {baselineResult && !loading && (
              <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3.5 text-xs space-y-2">
                <div className="flex items-center justify-between gap-2 text-emerald-200 font-semibold">
                  <span className="inline-flex items-center gap-1.5">
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                    Forecast Complete ({baselineResult.steps} steps returned)
                  </span>
                  <span className="font-mono text-cyan-200">
                    {baselineResult.inferenceMs.toFixed(2)} ms
                  </span>
                </div>
                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => onNavigate("overview")}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-xs text-slate-200 hover:border-cyan-400"
                  >
                    <Globe2 className="h-3.5 w-3.5 text-cyan-300" /> View in Command Centre
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate("explorer")}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-xs text-slate-200 hover:border-cyan-400"
                  >
                    <Globe2 className="h-3.5 w-3.5 text-teal-300" /> Inspect in Climate Explorer
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate("shocks")}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-xs text-slate-200 hover:border-amber-400"
                  >
                    <Zap className="h-3.5 w-3.5 text-amber-300" /> Test Climate Shocks
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Step 5: Geospatial Map Preview & Rollout Trajectory */}
      {activeRollout && (
        <section className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-4 space-y-3">
            <h3 className="text-sm font-semibold text-slate-100">
              Step 5: Forecast Rollout Output ({activeRollout.length} Steps · Actual Backend Rollout)
            </h3>
            <ClimateLayerSelector selectedKey={selectedChannel} onChange={onSelectChannel} />
            <ForecastTimeline
              steps={activeRollout.length}
              selectedDay={dayIdx + 1}
              onChange={onSelectDay}
            />
          </div>

          <div className="grid gap-5 xl:grid-cols-12 items-start">
            <div className="xl:col-span-7 rounded-xl border border-slate-800 bg-navy-900/75 p-4">
              <IndiaClimateMap
                mapId="studio-preview-map"
                grid2d={activeGrid2d}
                u2d={activeRollout[dayIdx][2]}
                v2d={activeRollout[dayIdx][3]}
                layerMeta={layer}
                selectedDay={dayIdx + 1}
                scaleType={layer.scaleType}
                unit={layer.unit}
                digits={layer.digits}
                symmetricZero={Boolean(layer.symmetricZero)}
                heightClass="h-[460px]"
                title={`${layer.name} · Lead Day ${dayIdx + 1}`}
                badge={`${baselineResult.inferenceMs.toFixed(1)} ms`}
              />
            </div>
            <div className="xl:col-span-5">
              <ForecastSummary
                rollout={activeRollout}
                layerKey={selectedChannel}
                selectedDay={dayIdx + 1}
                inferenceMs={baselineResult.inferenceMs}
              />
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
