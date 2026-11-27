import React from "react";
import { buildCssGradient } from "../utils/colorScales";

export default function ClimateLegend({ minVal, maxVal, unit, scaleType = "thermal", digits = 2, title }) {
  const midVal = (minVal + maxVal) / 2;
  const fmt = (v) => (Number.isFinite(v) ? v.toFixed(digits) : "—");

  return (
    <div className="rounded-xl border border-slate-800/90 bg-navy-950/80 px-3.5 py-2.5">
      <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5">
        <span>{title || "Scale"}</span>
        <span className="font-mono text-cyan-300">{unit}</span>
      </div>
      <div
        className="h-2.5 w-full rounded-full border border-slate-700/80 shadow-inner"
        style={{ background: buildCssGradient(scaleType) }}
      />
      <div className="mt-1.5 flex items-center justify-between font-mono text-[11px] text-slate-300">
        <span>{fmt(minVal)}</span>
        <span className="text-slate-400">{fmt(midVal)}</span>
        <span>{fmt(maxVal)}</span>
      </div>
    </div>
  );
}
