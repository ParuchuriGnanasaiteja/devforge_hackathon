import React from "react";
import { ArrowDownUp, ArrowLeftRight, CloudRain, Droplets, Gauge, Thermometer } from "lucide-react";
import { CLIMATE_LAYERS } from "../utils/climateLayers";

const LAYER_ICONS = {
  t2m: Thermometer,
  tp: CloudRain,
  u10: ArrowLeftRight,
  v10: ArrowDownUp,
  msl: Gauge,
  tcwv: Droplets,
};

export default function ClimateLayerSelector({ selectedKey, onChange, compact = false }) {
  return (
    <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Climate layer selector">
      {CLIMATE_LAYERS.map((layer) => {
        const active = layer.key === selectedKey;
        const Icon = LAYER_ICONS[layer.key] || Thermometer;
        return (
          <button
            key={layer.key}
            type="button"
            onClick={() => onChange(layer.key)}
            className={`inline-flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left transition-all ${
              active
                ? "border-cyan-400/75 bg-cyan-500/18 text-cyan-50 shadow-sm shadow-cyan-950/60"
                : "border-slate-800 bg-navy-900/80 text-slate-400 hover:border-slate-600 hover:text-slate-200"
            }`}
          >
            <Icon className={`h-3.5 w-3.5 shrink-0 ${active ? "text-cyan-300" : "text-slate-500"}`} />
            <div className="leading-tight">
              <div className="text-xs font-semibold">{layer.shortName}</div>
              {!compact && (
                <div className="font-mono text-[10px] text-slate-400">
                  {layer.backendVar} · {layer.unit}
                </div>
              )}
            </div>
          </button>
        );
      })}
    </div>
  );
}
