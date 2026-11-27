import React from "react";
import { Flame, Wind, Equal, Check } from "lucide-react";

const ICONS = {
  warm_ocean: Flame,
  monsoon_stall: Wind,
  null: Equal,
};

export default function ShockScenarioCard({ scenario, selected, onSelect }) {
  const Icon = ICONS[scenario.id] || Wind;
  const accentRing =
    scenario.accent === "amber"
      ? selected
        ? "border-amber-400/70 bg-amber-950/20"
        : "border-slate-800 hover:border-amber-500/35"
      : scenario.accent === "emerald"
        ? selected
          ? "border-emerald-400/70 bg-emerald-950/20"
          : "border-slate-800 hover:border-emerald-500/35"
        : selected
          ? "border-cyan-400/70 bg-cyan-950/20"
          : "border-slate-800 hover:border-cyan-500/35";

  return (
    <button
      type="button"
      onClick={() => onSelect(scenario.id)}
      className={`w-full rounded-xl border p-4 text-left transition-all bg-navy-900/75 ${accentRing}`}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-700 bg-navy-950 text-cyan-300">
            <Icon className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-semibold text-slate-100">{scenario.title}</div>
            <div className="text-[11px] font-mono text-slate-400">{scenario.regionLabel}</div>
          </div>
        </div>
        {selected && (
          <span className="inline-flex items-center gap-1 rounded-full bg-cyan-500/20 px-2 py-0.5 text-[11px] font-medium text-cyan-200 border border-cyan-500/30">
            <Check className="h-3 w-3" /> Active
          </span>
        )}
      </div>
      <p className="mt-2.5 text-xs leading-relaxed text-slate-300">{scenario.summary}</p>
      <div className="mt-2.5 rounded-md border border-slate-800 bg-navy-950/80 px-2.5 py-1 font-mono text-[11px] text-cyan-300/90">
        {scenario.formula}
      </div>
    </button>
  );
}
