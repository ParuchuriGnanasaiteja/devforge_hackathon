import React, { useMemo, useState } from "react";
import { Compass, PlayCircle } from "lucide-react";
import { extractLayerGrid2d, getClimateLayer } from "../utils/climateLayers";
import { computeFieldStats } from "../utils/validation";
import ClimateInterpretationPanel from "../components/ClimateInterpretationPanel";
import ClimateLayerSelector from "../components/ClimateLayerSelector";
import EmptyState from "../components/EmptyState";
import ForecastSummary from "../components/ForecastSummary";
import ForecastTimeline from "../components/ForecastTimeline";
import GridCellInspector from "../components/GridCellInspector";
import IndiaClimateMap from "../components/IndiaClimateMap";

export default function ClimateExplorerPage({
  climateInput,
  baselineResult,
  selectedChannel,
  onSelectChannel,
  selectedDay,
  onSelectDay,
  onNavigate,
}) {
  const [selectedCell, setSelectedCell] = useState(null);
  const [viewingObserved, setViewingObserved] = useState(false);

  const rollout = baselineResult?.rollout;
  const observedFrame = climateInput?.init_states?.[2] || null;
  const observedDate = climateInput?.metadata?.dates?.[2] || null;

  const layer = getClimateLayer(selectedChannel);
  const dayIdx = rollout ? Math.max(0, Math.min(rollout.length - 1, selectedDay - 1)) : 0;
  const isShowingObserved = Boolean(observedFrame && (viewingObserved || !rollout));
  const stepFrame = isShowingObserved ? observedFrame : rollout ? rollout[dayIdx] : null;
  const timeLabel = isShowingObserved
    ? `Observed Input (init_states[-1]${observedDate ? ` · ${observedDate}` : ""})`
    : rollout
      ? `Forecast Day ${dayIdx + 1}`
      : "";

  const grid2d = useMemo(
    () => (stepFrame ? extractLayerGrid2d(stepFrame, layer.key) : null),
    [stepFrame, layer.key]
  );
  const stats = useMemo(() => (grid2d ? computeFieldStats(grid2d) : null), [grid2d]);

  if (!rollout && !observedFrame) {
    return (
      <EmptyState
        icon={Compass}
        title="No Forecast Rollout Available Yet"
        description="Run a simulation in Forecast Studio using real 3-day (3, 6, 32, 36) climate observations to unlock full-screen interactive exploration of India's 1° × 1° climate grid."
        action={
          <button
            type="button"
            onClick={() => onNavigate("forecast")}
            className="inline-flex items-center gap-2 rounded-xl bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500"
          >
            <PlayCircle className="h-4 w-4" />
            Go to Forecast Studio
          </button>
        }
      />
    );
  }

  return (
    <div className="space-y-4">
      {/* Unified Top Control Strip */}
      <div className="rounded-xl border border-slate-800/90 bg-navy-900/75 p-3.5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              {layer.name} ({layer.backendVar}) —{" "}
              {isShowingObserved
                ? `Latest Observed Input (init_states[-1]${observedDate ? ` · ${observedDate}` : ""})`
                : `Lead Day ${dayIdx + 1} of ${rollout.length} (rollout[${dayIdx}])`}
            </h2>
            <p className="text-[11px] text-slate-400">
              1° × 1° gridded forecast explorer ({layer.unit}). Hover any cell for coordinates & values, or click a cell to inspect all 6 channels.
            </p>
          </div>
          <span className="rounded-md border border-slate-700 bg-navy-950 px-2.5 py-1 font-mono text-[11px] text-slate-300">
            Source: {baselineResult?.sourceName || climateInput?.sourceName}
          </span>
        </div>

        <ClimateLayerSelector selectedKey={selectedChannel} onChange={onSelectChannel} />
        {rollout && (
          <ForecastTimeline
            steps={rollout.length}
            selectedDay={dayIdx + 1}
            onChange={onSelectDay}
            showObservedOption={Boolean(observedFrame)}
            viewingObserved={isShowingObserved}
            onSelectObserved={setViewingObserved}
            observedDate={observedDate}
          />
        )}
      </div>

      {/* Main Geospatial Explorer Workspace (~68% Map | ~32% Cell & Stats Inspector) */}
      <div className="grid gap-4 xl:grid-cols-12 items-start">
        <div className="xl:col-span-8 rounded-2xl border border-slate-800/90 bg-navy-900/75 p-3.5 sm:p-4">
          <IndiaClimateMap
            mapId="explorer-main-map"
            grid2d={grid2d}
            u2d={stepFrame[2]}
            v2d={stepFrame[3]}
            layerMeta={layer}
            selectedDay={dayIdx + 1}
            timeLabel={timeLabel}
            scaleType={layer.scaleType}
            unit={layer.unit}
            digits={layer.digits}
            selectedCell={selectedCell}
            onSelectCell={(indices) =>
              setSelectedCell((prev) =>
                prev && prev.i === indices.i && prev.j === indices.j ? null : indices
              )
            }
            heightClass="h-[520px] xl:h-[630px]"
            title={`Forecast Explorer · ${layer.shortName}`}
            badge={isShowingObserved ? "Observed T-0" : `Day ${dayIdx + 1} / ${rollout.length}`}
          />
        </div>

        {/* Right Inspector Column */}
        <div className="xl:col-span-4 space-y-4">
          <GridCellInspector
            selectedCell={selectedCell}
            onClearCell={() => setSelectedCell(null)}
            stepFrame={stepFrame}
            observedFrame={observedFrame}
            rollout={rollout}
            selectedLayerKey={selectedChannel}
            selectedDay={dayIdx + 1}
            isShowingObserved={isShowingObserved}
          />

          {/* Grid Domain Statistics */}
          {stats && (
            <div className="rounded-xl border border-slate-800/90 bg-navy-900/75 p-4 grid grid-cols-3 gap-2 text-center">
              <div>
                <div className="text-[10px] uppercase text-slate-400">Domain Min</div>
                <div className="font-mono text-sm font-semibold text-sky-200">
                  {stats.min.toFixed(layer.digits)} {layer.unit}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase text-slate-400">Domain Mean</div>
                <div className="font-mono text-sm font-semibold text-cyan-200">
                  {stats.mean.toFixed(layer.digits)} {layer.unit}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase text-slate-400">Domain Max</div>
                <div className="font-mono text-sm font-semibold text-amber-200">
                  {stats.max.toFixed(layer.digits)} {layer.unit}
                </div>
              </div>
            </div>
          )}

          <ClimateInterpretationPanel
            stepFrame={stepFrame}
            selectedDay={isShowingObserved ? "Obs (T-0)" : dayIdx + 1}
          />

          {rollout && (
            <ForecastSummary
              rollout={rollout}
              layerKey={selectedChannel}
              selectedDay={dayIdx + 1}
              inferenceMs={baselineResult.inferenceMs}
            />
          )}
        </div>
      </div>
    </div>
  );
}
