import React, { useMemo } from "react";
import { CloudRain, Droplets, Gauge, Thermometer, Wind } from "lucide-react";
import { buildClimateInterpretation } from "../utils/climateSummary";

const ICONS = {
  t2m: Thermometer,
  tp: CloudRain,
  wind: Wind,
  msl: Gauge,
  tcwv: Droplets,
};

export default function ClimateInterpretationPanel({ stepFrame, selectedDay }) {
  const items = useMemo(() => buildClimateInterpretation(stepFrame), [stepFrame]);

  if (!stepFrame) {
    return (
      <div className="rounded-xl border border-slate-800/90 bg-navy-900/70 p-4 text-xs text-slate-400">
        <div className="font-semibold text-slate-200 mb-1">Climate Interpretation</div>
        Run a forecast through <code className="font-mono text-cyan-300">/simulate</code> to inspect quantitative temperature, rainfall, wind, pressure, and moisture summaries derived from the actual model channels.
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-slate-800/90 bg-navy-900/75 p-4 space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Climate Interpretation · Day {selectedDay}
        </h3>
        <span className="font-mono text-[10px] text-cyan-300">Derived from 6 channels</span>
      </div>

      <div className="space-y-2">
        {items.map((item) => {
          const Icon = ICONS[item.key] || Thermometer;
          return (
            <div
              key={item.key}
              className="rounded-lg border border-slate-800/80 bg-navy-950/65 px-3 py-2 space-y-0.5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-200">
                  <Icon className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
                  {item.title}
                </span>
                <span className="font-mono text-[11px] font-semibold text-cyan-200">
                  {item.metric}
                </span>
              </div>
              <p className="text-[11px] leading-relaxed text-slate-400">{item.detail}</p>
            </div>
          );
        })}
      </div>
    </div>
  );
}
