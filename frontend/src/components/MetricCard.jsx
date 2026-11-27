import React from "react";

export default function MetricCard({
  label,
  value,
  sublabel,
  badge,
  accent = "cyan",
  icon: Icon,
}) {
  const accentStyles = {
    cyan: "border-cyan-500/20 bg-navy-900/90 text-cyan-300",
    teal: "border-teal-500/20 bg-navy-900/90 text-teal-300",
    blue: "border-sky-500/20 bg-navy-900/90 text-sky-300",
    amber: "border-amber-500/20 bg-navy-900/90 text-amber-300",
    emerald: "border-emerald-500/20 bg-navy-900/90 text-emerald-300",
    slate: "border-slate-700/70 bg-navy-900/90 text-slate-200",
  };

  return (
    <div
      className={`rounded-xl border p-4 shadow-sm transition-colors ${accentStyles[accent] || accentStyles.cyan}`}
    >
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {label}
        </span>
        {Icon && <Icon className="h-4 w-4 text-slate-400 shrink-0" />}
      </div>
      <div className="mt-2 flex items-baseline gap-2">
        <span className="text-2xl font-semibold tracking-tight text-slate-50 font-mono">
          {value}
        </span>
        {badge && (
          <span className="rounded-md bg-slate-800/90 px-2 py-0.5 text-[11px] font-medium text-cyan-300 border border-slate-700/70">
            {badge}
          </span>
        )}
      </div>
      {sublabel && <p className="mt-1.5 text-xs text-slate-400">{sublabel}</p>}
    </div>
  );
}
