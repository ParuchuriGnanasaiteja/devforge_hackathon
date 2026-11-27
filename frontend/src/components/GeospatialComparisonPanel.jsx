import React, { useMemo, useState } from "react";
import { MapPin, X } from "lucide-react";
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
import {
  computeBoxMean,
  computeWindFromDegrees,
  extractLayerDiff2d,
  extractLayerGrid2d,
  formatCompassSector,
  getClimateLayer,
} from "../utils/climateLayers";
import { getCellGeography } from "../utils/indiaGeo";
import { computeDiffStats, computeFieldStats } from "../utils/validation";
import IndiaClimateMap from "./IndiaClimateMap";

export default function GeospatialComparisonPanel({
  baselineRollout,
  shockRollout,
  scenarioTitle,
  scenarioId,
  layerKey,
  selectedDay,
  showVectors = false,
  syncMaps = true,
  selectedCell: controlledCell,
  onSelectCell: controlledSelectCell,
}) {
  const layer = getClimateLayer(layerKey);
  const dayIdx = Math.max(0, Math.min(baselineRollout.length - 1, selectedDay - 1));
  const [syncViewport, setSyncViewport] = useState(null);
  const [internalCell, setInternalCell] = useState(null);

  const selectedCell = controlledCell !== undefined ? controlledCell : internalCell;
  const handleSelectCell = (indices) => {
    if (controlledSelectCell) {
      controlledSelectCell(indices);
    } else {
      setInternalCell((prev) =>
        prev && prev.i === indices.i && prev.j === indices.j ? null : indices
      );
    }
  };
  const handleClearCell = () => {
    if (controlledSelectCell) controlledSelectCell(null);
    else setInternalCell(null);
  };

  const baseFrame = baselineRollout[dayIdx];
  const shockFrame = shockRollout[dayIdx];

  const base2d = useMemo(() => extractLayerGrid2d(baseFrame, layer.key), [baseFrame, layer.key]);
  const shock2d = useMemo(() => extractLayerGrid2d(shockFrame, layer.key), [shockFrame, layer.key]);
  const diff2d = useMemo(
    () => extractLayerDiff2d(baseFrame, shockFrame, layer.key),
    [baseFrame, shockFrame, layer.key]
  );

  const baseStats = useMemo(() => computeFieldStats(base2d), [base2d]);
  const shockStats = useMemo(() => computeFieldStats(shock2d), [shock2d]);
  const diffStats = useMemo(() => computeDiffStats(base2d, shock2d), [base2d, shock2d]);
  const boxMeanDelta = useMemo(
    () => (scenarioId !== "null" ? computeBoxMean(diff2d, scenarioId) : null),
    [diff2d, scenarioId]
  );

  const corePhysicalDeltas = useMemo(() => {
    const tDiff = computeDiffStats(
      extractLayerGrid2d(baseFrame, "t2m"),
      extractLayerGrid2d(shockFrame, "t2m")
    );
    const rDiff = computeDiffStats(
      extractLayerGrid2d(baseFrame, "tp"),
      extractLayerGrid2d(shockFrame, "tp")
    );
    const wDiff = computeDiffStats(
      extractLayerGrid2d(baseFrame, "wind"),
      extractLayerGrid2d(shockFrame, "wind")
    );
    return { tDiff, rDiff, wDiff };
  }, [baseFrame, shockFrame]);

  const sharedMin = layer.symmetricZero
    ? -Math.max(Math.abs(baseStats.min), Math.abs(baseStats.max), Math.abs(shockStats.min), Math.abs(shockStats.max), 1e-5)
    : Math.min(baseStats.min, shockStats.min);
  const sharedMax = layer.symmetricZero
    ? -sharedMin
    : Math.max(baseStats.max, shockStats.max);

  const baseU = baseFrame[2];
  const baseV = baseFrame[3];
  const shockU = shockFrame[2];
  const shockV = shockFrame[3];
  const diffU = useMemo(() => computeDiffStats(baseU, shockU).diff2d, [baseU, shockU]);
  const diffV = useMemo(() => computeDiffStats(baseV, shockV).diff2d, [baseV, shockV]);

  const vectorsOn = showVectors || layer.key === "u10" || layer.key === "v10" || layer.key === "wind";

  const dayDeltaSeries = useMemo(() => {
    const n = Math.min(baselineRollout.length, shockRollout.length);
    return Array.from({ length: n }, (_, k) => {
      const b2 = extractLayerGrid2d(baselineRollout[k], layer.key);
      const s2 = extractLayerGrid2d(shockRollout[k], layer.key);
      const ds = computeDiffStats(b2, s2);
      return {
        day: `D${k + 1}`,
        meanDelta: Number(ds.mean.toFixed(layer.diffDigits + 1)),
        rmseDelta: Number(ds.rmseDiff.toFixed(layer.diffDigits + 1)),
        maxAbsDelta: Number(ds.absMax.toFixed(layer.diffDigits + 1)),
      };
    });
  }, [baselineRollout, shockRollout, layer]);

  const cellComparison = useMemo(() => {
    if (!selectedCell) return null;
    const { i, j } = selectedCell;
    const geo = getCellGeography(i, j);
    const rows = [
      {
        label: "Temperature (t2m)",
        unit: "°C",
        base: baseFrame[0][i][j] - 273.15,
        shock: shockFrame[0][i][j] - 273.15,
        digits: 2,
      },
      {
        label: "Precipitation (tp)",
        unit: "mm/d",
        base: baseFrame[1][i][j],
        shock: shockFrame[1][i][j],
        digits: 2,
      },
      {
        label: "Zonal Wind (u10)",
        unit: "m/s",
        base: baseFrame[2][i][j],
        shock: shockFrame[2][i][j],
        digits: 2,
      },
      {
        label: "Meridional Wind (v10)",
        unit: "m/s",
        base: baseFrame[3][i][j],
        shock: shockFrame[3][i][j],
        digits: 2,
      },
      {
        label: "Pressure (msl)",
        unit: "hPa",
        base: baseFrame[4][i][j] / 100.0,
        shock: shockFrame[4][i][j] / 100.0,
        digits: 2,
      },
      {
        label: "Water Vapour (tcwv)",
        unit: "kg/m²",
        base: baseFrame[5][i][j],
        shock: shockFrame[5][i][j],
        digits: 2,
      },
    ];
    const baseSpd = Math.hypot(baseFrame[2][i][j], baseFrame[3][i][j]);
    const shockSpd = Math.hypot(shockFrame[2][i][j], shockFrame[3][i][j]);
    const baseDir = computeWindFromDegrees(baseFrame[2][i][j], baseFrame[3][i][j]);
    const shockDir = computeWindFromDegrees(shockFrame[2][i][j], shockFrame[3][i][j]);

    const cellSeries = Array.from(
      { length: Math.min(baselineRollout.length, shockRollout.length) },
      (_, k) => {
        const bVal = extractLayerGrid2d(baselineRollout[k], layer.key)[i][j];
        const sVal = extractLayerGrid2d(shockRollout[k], layer.key)[i][j];
        return {
          day: `D${k + 1}`,
          prime: Number(bVal.toFixed(layer.digits + 1)),
          multiverse: Number(sVal.toFixed(layer.digits + 1)),
          delta: Number((sVal - bVal).toFixed(layer.diffDigits + 1)),
        };
      }
    );

    return {
      ...geo,
      rows,
      baseSpd,
      shockSpd,
      baseDir,
      shockDir,
      baseSector: formatCompassSector(baseDir),
      shockSector: formatCompassSector(shockDir),
      cellSeries,
    };
  }, [selectedCell, baseFrame, shockFrame, baselineRollout, shockRollout, layer]);

  const handleViewportChange = syncMaps ? setSyncViewport : null;

  return (
    <div className="space-y-5">
      {/* Simultaneous Temperature, Rainfall & Wind Changes Summary (Multiverse - Prime) */}
      <div className="grid gap-3 md:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-navy-900/80 px-4 py-3 flex items-center justify-between">
          <div>
            <div className="text-[11px] uppercase tracking-wider text-slate-400">
              Temperature Change (t2m)
            </div>
            <div className="font-mono text-sm font-semibold text-amber-200 mt-0.5">
              Mean {corePhysicalDeltas.tDiff.mean >= 0 ? "+" : ""}
              {corePhysicalDeltas.tDiff.mean.toFixed(3)} °C
            </div>
          </div>
          <div className="text-right font-mono text-[11px] text-slate-300">
            <div>Peak |Δ|</div>
            <div className="text-slate-100 font-semibold">
              {corePhysicalDeltas.tDiff.absMax.toFixed(3)} °C
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900/80 px-4 py-3 flex items-center justify-between">
          <div>
            <div className="text-[11px] uppercase tracking-wider text-slate-400">
              Rainfall Change (tp)
            </div>
            <div className="font-mono text-sm font-semibold text-cyan-200 mt-0.5">
              Mean {corePhysicalDeltas.rDiff.mean >= 0 ? "+" : ""}
              {corePhysicalDeltas.rDiff.mean.toFixed(3)} mm/d
            </div>
          </div>
          <div className="text-right font-mono text-[11px] text-slate-300">
            <div>Peak |Δ|</div>
            <div className="text-slate-100 font-semibold">
              {corePhysicalDeltas.rDiff.absMax.toFixed(3)} mm/d
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900/80 px-4 py-3 flex items-center justify-between">
          <div>
            <div className="text-[11px] uppercase tracking-wider text-slate-400">
              Wind Speed Change (|V|)
            </div>
            <div className="font-mono text-sm font-semibold text-teal-200 mt-0.5">
              Mean {corePhysicalDeltas.wDiff.mean >= 0 ? "+" : ""}
              {corePhysicalDeltas.wDiff.mean.toFixed(3)} m/s
            </div>
          </div>
          <div className="text-right font-mono text-[11px] text-slate-300">
            <div>Peak |Δ|</div>
            <div className="text-slate-100 font-semibold">
              {corePhysicalDeltas.wDiff.absMax.toFixed(3)} m/s
            </div>
          </div>
        </div>
      </div>

      {/* LEFT: Prime (Baseline) India Map | RIGHT: Multiverse (Shocked) India Map */}
      <div className="grid gap-4 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-3.5">
          <IndiaClimateMap
            mapId="compare-baseline"
            grid2d={base2d}
            u2d={baseU}
            v2d={baseV}
            layerMeta={layer}
            selectedDay={dayIdx + 1}
            scaleType={layer.scaleType}
            unit={layer.unit}
            digits={layer.digits}
            minOverride={sharedMin}
            maxOverride={sharedMax}
            showVectors={vectorsOn}
            selectedCell={selectedCell}
            onSelectCell={handleSelectCell}
            syncViewport={syncMaps ? syncViewport : null}
            onViewportChange={handleViewportChange}
            heightClass="h-[390px] sm:h-[430px]"
            title={`Prime (Baseline) · ${layer.shortName}`}
            badge={`Day ${dayIdx + 1}`}
            compact
          />
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-3.5">
          <IndiaClimateMap
            mapId="compare-shock"
            grid2d={shock2d}
            u2d={shockU}
            v2d={shockV}
            layerMeta={layer}
            selectedDay={dayIdx + 1}
            scaleType={layer.scaleType}
            unit={layer.unit}
            digits={layer.digits}
            minOverride={sharedMin}
            maxOverride={sharedMax}
            highlightBoxId={scenarioId !== "null" ? scenarioId : null}
            showVectors={vectorsOn}
            selectedCell={selectedCell}
            onSelectCell={handleSelectCell}
            syncViewport={syncMaps ? syncViewport : null}
            onViewportChange={handleViewportChange}
            heightClass="h-[390px] sm:h-[430px]"
            title={`Multiverse (${scenarioTitle}) · ${layer.shortName}`}
            badge={`Day ${dayIdx + 1}`}
            compact
          />
        </div>
      </div>

      {/* BOTTOM: Full-Width Difference Heatmap (Multiverse - Prime) */}
      <div className="rounded-xl border border-cyan-500/35 bg-navy-900/85 p-4">
        <IndiaClimateMap
          mapId="compare-diff"
          grid2d={diff2d}
          u2d={diffU}
          v2d={diffV}
          layerMeta={layer}
          selectedDay={dayIdx + 1}
          scaleType="diff"
          unit={layer.unit}
          digits={layer.diffDigits}
          symmetricZero
          isDiff
          highlightBoxId={scenarioId !== "null" ? scenarioId : null}
          showVectors={vectorsOn}
          selectedCell={selectedCell}
          onSelectCell={handleSelectCell}
          syncViewport={syncMaps ? syncViewport : null}
          onViewportChange={handleViewportChange}
          heightClass="h-[430px] sm:h-[480px]"
          title={`Spatial Difference (Multiverse − Prime) · ${layer.name}`}
          badge={`Scenario Delta · Day ${dayIdx + 1}`}
        />
      </div>

      {/* Selected Grid Cell Comparison (synced across all 3 maps) */}
      <div className="rounded-xl border border-slate-800 bg-navy-900/80 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-100">
            <MapPin className="h-4 w-4 text-cyan-400" />
            Selected Grid Cell Comparison
            {cellComparison && (
              <span className="font-mono text-cyan-200">
                ({cellComparison.lat.toFixed(1)}°N, {cellComparison.lon.toFixed(1)}°E · grid[{cellComparison.i}][{cellComparison.j}])
              </span>
            )}
          </div>
          {cellComparison && (
            <button
              type="button"
              onClick={handleClearCell}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-navy-950 px-2 py-0.5 text-[11px] text-slate-400 hover:text-slate-100"
            >
              <X className="h-3 w-3" /> Clear Cell
            </button>
          )}
        </div>

        {cellComparison ? (
          <div className="grid gap-4 lg:grid-cols-12 items-start">
            <div className="lg:col-span-7 overflow-x-auto">
              <div className="mb-2 flex flex-wrap gap-3 text-[11px] text-slate-400">
                <span className={cellComparison.isIndiaTerritory ? "text-emerald-300" : ""}>
                  {cellComparison.isIndiaTerritory
                    ? "Inside India Boundary"
                    : "Outside India (Model Domain)"}
                </span>
                <span>
                  {cellComparison.isLand
                    ? `Land · ${Math.round(cellComparison.orographyM)} m`
                    : "Ocean"}
                </span>
                <span className="font-mono text-teal-300">
                  |V| Prime {cellComparison.baseSpd.toFixed(2)} m/s ({cellComparison.baseSector}) → Multiverse {cellComparison.shockSpd.toFixed(2)} m/s ({cellComparison.shockSector})
                </span>
              </div>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-1.5 pr-3">Variable</th>
                    <th className="py-1.5 pr-3">Prime</th>
                    <th className="py-1.5 pr-3">Multiverse</th>
                    <th className="py-1.5">Delta</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                  {cellComparison.rows.map((r) => {
                    const delta = r.shock - r.base;
                    return (
                      <tr key={r.label}>
                        <td className="py-1.5 pr-3 font-sans text-slate-200">{r.label}</td>
                        <td className="py-1.5 pr-3">
                          {r.base.toFixed(r.digits)} {r.unit}
                        </td>
                        <td className="py-1.5 pr-3">
                          {r.shock.toFixed(r.digits)} {r.unit}
                        </td>
                        <td className="py-1.5 text-cyan-200">
                          {delta >= 0 ? "+" : ""}
                          {delta.toFixed(r.digits + 1)} {r.unit}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="lg:col-span-5 space-y-1.5">
              <div className="text-[11px] font-medium text-slate-300">
                Cell Trajectory — {layer.shortName} ({layer.unit})
              </div>
              <div className="h-44 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={cellComparison.cellSeries}
                    margin={{ top: 6, right: 8, left: -12, bottom: 0 }}
                  >
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                    <XAxis dataKey="day" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} domain={["auto", "auto"]} />
                    <ReferenceLine x={`D${dayIdx + 1}`} stroke="#22d3ee" strokeDasharray="3 3" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#071020",
                        borderColor: "#1e3a5f",
                        borderRadius: "8px",
                        fontSize: "11px",
                      }}
                      formatter={(val, name) => [`${val} ${layer.unit}`, name]}
                    />
                    <Line type="monotone" dataKey="prime" name="Prime" stroke="#60a5fa" strokeWidth={1.8} dot={false} />
                    <Line type="monotone" dataKey="multiverse" name={scenarioTitle} stroke="#fbbf24" strokeWidth={2} dot={{ r: 2 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        ) : (
          <p className="text-xs text-slate-400">
            Click any 1° × 1° grid cell on the Prime, Multiverse, or Difference map above to compare exact values across all 6 channels at that location.
          </p>
        )}
      </div>

      {/* Difference Statistics Computed from Returned Forecast Arrays */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Domain Mean Delta</div>
          <div className="mt-1 font-mono text-lg font-semibold text-cyan-200">
            {diffStats.mean >= 0 ? "+" : ""}
            {diffStats.mean.toFixed(layer.diffDigits + 1)} {layer.unit}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Max |Delta|</div>
          <div className="mt-1 font-mono text-lg font-semibold text-amber-200">
            {diffStats.absMax.toFixed(layer.diffDigits + 1)} {layer.unit}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Grid RMS Delta</div>
          <div className="mt-1 font-mono text-lg font-semibold text-slate-100">
            {diffStats.rmseDiff.toFixed(layer.diffDigits + 1)} {layer.unit}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Min / Max Delta</div>
          <div className="mt-1 font-mono text-sm font-semibold text-slate-200">
            [{diffStats.min.toFixed(layer.diffDigits)}, {diffStats.max.toFixed(layer.diffDigits)}]{" "}
            {layer.unit}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">
            {boxMeanDelta !== null ? "Shock Box Mean Delta" : "Zero-Shock Parity"}
          </div>
          <div className="mt-1 font-mono text-lg font-semibold text-teal-200">
            {boxMeanDelta !== null
              ? `${boxMeanDelta >= 0 ? "+" : ""}${boxMeanDelta.toFixed(layer.diffDigits + 1)} ${layer.unit}`
              : diffStats.absMax.toExponential(2)}
          </div>
        </div>
      </div>

      {/* Multi-Day Perturbation Evolution Chart */}
      <div className="rounded-xl border border-slate-800 bg-navy-900/70 p-4 space-y-2">
        <div className="text-sm font-semibold text-slate-100">
          Multiverse − Prime Perturbation Evolution Across Days — {layer.shortName} ({layer.unit})
        </div>
        <p className="text-xs text-slate-400">
          Scenario difference across all 32 × 36 grid cells computed strictly from <code className="font-mono text-cyan-300">/simulate</code> Prime and Multiverse rollouts.
        </p>
        <div className="h-56 w-full pt-2">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={dayDeltaSeries} margin={{ top: 8, right: 16, left: 4, bottom: 0 }}>
              <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
              <XAxis dataKey="day" stroke="#94a3b8" fontSize={11} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <ReferenceLine y={0} stroke="#475569" strokeDasharray="4 4" />
              <ReferenceLine x={`D${dayIdx + 1}`} stroke="#22d3ee" strokeDasharray="3 3" />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#071020",
                  borderColor: "#1e3a5f",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
                formatter={(value, name) => [`${value} ${layer.unit}`, name]}
              />
              <Line
                type="monotone"
                dataKey="meanDelta"
                name="Domain Mean Delta"
                stroke="#22d3ee"
                strokeWidth={2.2}
              />
              <Line
                type="monotone"
                dataKey="rmseDelta"
                name="Grid RMS Delta"
                stroke="#38bdf8"
                strokeWidth={2}
              />
              <Line
                type="monotone"
                dataKey="maxAbsDelta"
                name="Peak |Delta|"
                stroke="#fbbf24"
                strokeWidth={1.6}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
