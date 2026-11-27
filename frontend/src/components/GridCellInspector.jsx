import React, { useMemo } from "react";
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
  computeWindFromDegrees,
  extractLayerGrid2d,
  formatCompassSector,
  getClimateLayer,
} from "../utils/climateLayers";
import { getCellGeography } from "../utils/indiaGeo";

export default function GridCellInspector({
  selectedCell,
  onClearCell,
  stepFrame,
  observedFrame = null,
  rollout = null,
  selectedLayerKey = "t2m",
  selectedDay = 1,
  isShowingObserved = false,
  compact = false,
}) {
  const layer = getClimateLayer(selectedLayerKey);

  const cellData = useMemo(() => {
    if (!selectedCell || !stepFrame) return null;
    const { i, j } = selectedCell;
    const geo = getCellGeography(i, j);
    const t2mK = stepFrame[0][i][j];
    const tp = stepFrame[1][i][j];
    const u10 = stepFrame[2][i][j];
    const v10 = stepFrame[3][i][j];
    const mslPa = stepFrame[4][i][j];
    const mslHpa = mslPa / 100.0;
    const tcwv = stepFrame[5][i][j];
    const windSpd = Math.hypot(u10, v10);
    const windFromDeg = computeWindFromDegrees(u10, v10);
    const windSector = formatCompassSector(windFromDeg);

    const series = [];
    if (observedFrame) {
      const obsGrid = extractLayerGrid2d(observedFrame, layer.key);
      series.push({
        day: "Obs",
        val: Number(obsGrid[i][j].toFixed(layer.digits + 1)),
      });
    }
    if (rollout) {
      rollout.forEach((frame, k) => {
        const layerGrid = extractLayerGrid2d(frame, layer.key);
        series.push({
          day: `D${k + 1}`,
          val: Number(layerGrid[i][j].toFixed(layer.digits + 1)),
        });
      });
    }

    return {
      ...geo,
      t2mC: t2mK - 273.15,
      t2mK,
      tp,
      u10,
      v10,
      windSpd,
      windFromDeg,
      windSector,
      mslPa,
      mslHpa,
      tcwv,
      series,
    };
  }, [selectedCell, stepFrame, observedFrame, rollout, layer]);

  return (
    <div className="rounded-xl border border-slate-800/90 bg-navy-900/80 p-4 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-100">
          <MapPin className="h-3.5 w-3.5 text-cyan-400" />
          Grid Cell Inspector
        </div>
        {cellData && onClearCell && (
          <button
            type="button"
            onClick={onClearCell}
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-navy-950 px-2 py-0.5 text-[10px] text-slate-400 hover:text-slate-100"
          >
            <X className="h-3 w-3" /> Clear Pin
          </button>
        )}
      </div>

      {cellData ? (
        <div className="space-y-3">
          <div className="rounded-lg border border-cyan-500/30 bg-navy-950/80 px-3 py-2 text-xs">
            <div className="flex items-center justify-between font-mono font-semibold text-cyan-200">
              <span>
                {cellData.lat.toFixed(1)}°N, {cellData.lon.toFixed(1)}°E
              </span>
              <span className="text-[10px] text-slate-400">
                grid[{cellData.i}][{cellData.j}]
              </span>
            </div>
            <div className="mt-0.5 flex items-center justify-between text-[11px] text-slate-400">
              <span className={cellData.isIndiaTerritory ? "text-emerald-300" : ""}>
                {cellData.isIndiaTerritory
                  ? "Inside India Boundary"
                  : "Outside India (Model Domain)"}
              </span>
              <span>
                {cellData.isLand ? `Land · ${Math.round(cellData.orographyM)} m` : "Ocean"}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
            <div className="rounded-lg border border-slate-800 bg-navy-950/60 p-2">
              <div className="text-[10px] font-sans text-slate-400">t2m (Temp)</div>
              <div className="text-slate-100 font-semibold">{cellData.t2mC.toFixed(2)} °C</div>
              <div className="text-[10px] text-slate-500">{cellData.t2mK.toFixed(2)} K</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-navy-950/60 p-2">
              <div className="text-[10px] font-sans text-slate-400">tp (Rainfall)</div>
              <div className="text-cyan-200 font-semibold">{cellData.tp.toFixed(2)} mm/d</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-navy-950/60 p-2">
              <div className="text-[10px] font-sans text-slate-400">Wind (u10, v10)</div>
              <div className="text-teal-200 font-semibold">
                {cellData.windSpd.toFixed(2)} m/s ·{" "}
                {cellData.windFromDeg !== null
                  ? `${Math.round(cellData.windFromDeg)}° ${cellData.windSector}`
                  : "Calm"}
              </div>
              <div className="text-[10px] text-slate-500">
                u={cellData.u10.toFixed(1)}, v={cellData.v10.toFixed(1)}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-navy-950/60 p-2">
              <div className="text-[10px] font-sans text-slate-400">msl (Pressure)</div>
              <div className="text-slate-100 font-semibold">{cellData.mslHpa.toFixed(1)} hPa</div>
              <div className="text-[10px] text-slate-500">{Math.round(cellData.mslPa)} Pa</div>
            </div>
            <div className="col-span-2 rounded-lg border border-slate-800 bg-navy-950/60 p-2 flex items-center justify-between">
              <span className="text-[10px] font-sans text-slate-400">tcwv (Water Vapour)</span>
              <span className="text-sky-200 font-semibold">{cellData.tcwv.toFixed(2)} kg/m²</span>
            </div>
          </div>

          {!compact && cellData.series.length > 1 && (
            <div className="space-y-1">
              <div className="text-[11px] font-medium text-slate-300">
                Cell Trajectory (Obs → D{rollout?.length || 0}) · {layer.shortName} ({layer.unit})
              </div>
              <div className="h-32 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={cellData.series}
                    margin={{ top: 4, right: 8, left: -16, bottom: 0 }}
                  >
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                    <XAxis dataKey="day" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} domain={["auto", "auto"]} />
                    <ReferenceLine
                      x={isShowingObserved ? "Obs" : `D${selectedDay}`}
                      stroke="#22d3ee"
                      strokeDasharray="3 3"
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#071020",
                        borderColor: "#1e3a5f",
                        borderRadius: "8px",
                        fontSize: "11px",
                      }}
                      formatter={(val) => [`${val} ${layer.unit}`, layer.shortName]}
                    />
                    <Line
                      type="monotone"
                      dataKey="val"
                      stroke="#22d3ee"
                      strokeWidth={2}
                      dot={{ r: 2 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      ) : (
        <p className="text-xs text-slate-400 leading-relaxed">
          {stepFrame
            ? "Click any 1° × 1° grid cell on the India map to pin it and inspect its latitude, longitude, and all 6 backend channels."
            : "Run /simulate or load a valid 3-day observation file, then click any 1° × 1° cell on the India map to inspect its values."}
        </p>
      )}
    </div>
  );
}
