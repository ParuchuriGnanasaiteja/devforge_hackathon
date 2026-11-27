import React, { useMemo } from "react";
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
import { extractLayerGrid2d, getClimateLayer } from "../utils/climateLayers";
import { computeFieldStats } from "../utils/validation";

export default function ForecastSummary({
  rollout,
  layerKey,
  selectedDay = 1,
  inferenceMs,
  title,
}) {
  const layer = getClimateLayer(layerKey);

  const series = useMemo(() => {
    if (!Array.isArray(rollout)) return [];
    return rollout.map((stepFrame, idx) => {
      const grid2d = extractLayerGrid2d(stepFrame, layer.key);
      const s = computeFieldStats(grid2d);
      return {
        day: `D${idx + 1}`,
        lead: idx + 1,
        mean: Number(s.mean.toFixed(layer.digits)),
        min: Number(s.min.toFixed(layer.digits)),
        max: Number(s.max.toFixed(layer.digits)),
      };
    });
  }, [rollout, layer]);

  if (!rollout || rollout.length === 0) return null;

  return (
    <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            {title || `Domain Trajectory — ${layer.name} (${layer.unit})`}
          </h3>
          <p className="text-xs text-slate-400">
            Grid min / mean / max across all 32 × 36 cells ({rollout.length} predicted days)
          </p>
        </div>
        {typeof inferenceMs === "number" && (
          <span className="rounded-md border border-cyan-500/30 bg-cyan-950/50 px-2.5 py-1 font-mono text-xs text-cyan-200">
            Inference: {inferenceMs.toFixed(1)} ms
          </span>
        )}
      </div>

      <div className="h-52 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={series} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
            <XAxis dataKey="day" stroke="#94a3b8" fontSize={11} />
            <YAxis stroke="#94a3b8" fontSize={11} domain={["auto", "auto"]} />
            <ReferenceLine x={`D${selectedDay}`} stroke="#22d3ee" strokeDasharray="3 3" />
            <Tooltip
              contentStyle={{
                backgroundColor: "#071020",
                borderColor: "#1e3a5f",
                borderRadius: "8px",
                fontSize: "12px",
              }}
              formatter={(value, name) => [`${value} ${layer.unit}`, name]}
            />
            <Line type="monotone" dataKey="max" name="Grid Max" stroke="#fbbf24" strokeWidth={1.6} dot={false} />
            <Line type="monotone" dataKey="mean" name="Grid Mean" stroke="#22d3ee" strokeWidth={2.4} dot={{ r: 2.5 }} />
            <Line type="monotone" dataKey="min" name="Grid Min" stroke="#60a5fa" strokeWidth={1.6} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
