import React from "react";
import { ShieldAlert, Server, Layers, BookOpen, Map, Zap } from "lucide-react";
import { CHANNELS } from "../constants/climate";
import { REPORTED_MODEL_META } from "../constants/validationMetrics";
import { MAP_DATA_ATTRIBUTION } from "../utils/indiaGeo";
import { SHOCK_SCENARIOS } from "../utils/shocks";

export default function AboutPage() {
  return (
    <div className="space-y-5 max-w-5xl">
      <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-5 space-y-3">
        <div className="flex items-center gap-2 text-cyan-300 font-semibold text-sm">
          <BookOpen className="h-4 w-4" />
          About MonsoonVerse — India Climate Digital Twin
        </div>
        <p className="text-sm leading-relaxed text-slate-300">
          MonsoonVerse is an interactive AI-powered regional climate digital twin for the India basin (
          <span className="font-mono text-cyan-200">6.5°N–37.5°N, 65.5°E–100.5°E</span>,{" "}
          <span className="font-mono text-cyan-200">32 × 36</span> <span className="font-mono">1° × 1°</span> grid). It enables researchers and analysts to supply 3-day physical atmospheric observations, run 1–14 day autoregressive simulations offline on CPU hardware, and evaluate idealized Bay of Bengal and Arabian Sea perturbation scenarios geographically.
        </p>
      </div>

      <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-5 space-y-2">
        <div className="flex items-center gap-2 text-amber-200 font-semibold text-sm">
          <ShieldAlert className="h-4 w-4 text-amber-400" />
          Scientific Scope & Data Integrity Principles
        </div>
        <ul className="list-disc pl-5 text-xs leading-relaxed text-slate-300 space-y-1.5">
          <li>MonsoonVerse is strictly an offline scientific simulation tool trained on historical climate reanalysis ({REPORTED_MODEL_META.trainSplit}), not a real-time meteorological warning service.</li>
          <li>The 32 × 36 (1° × 1°) grid cells represent coarse regional atmospheric state averages — the platform never fabricates city-level or district-level downscaled forecasts.</li>
          <li>The dashboard never fabricates inputs or outputs, never substitutes zeros or random numbers for missing data, and never connects to external weather APIs.</li>
          <li>Reported benchmarks reflect held-out chronological validation ({REPORTED_MODEL_META.valSplit}) rather than live operational telemetry or official competition scores.</li>
        </ul>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-navy-900/70 p-4 space-y-2 text-xs">
          <div className="flex items-center gap-2 font-semibold text-slate-100 text-sm">
            <Layers className="h-4 w-4 text-cyan-400" />
            PhysicsUNet-v4 Architecture & Training Split
          </div>
          <ul className="space-y-1.5 text-slate-300 leading-relaxed">
            <li>
              <span className="text-slate-400">Active Model:</span> {REPORTED_MODEL_META.modelName} (
              {REPORTED_MODEL_META.parameters.toLocaleString()} params, 4-harmonic Fourier seasonal anomaly + TemporalGatedFusion + local 3×3 physics + 2-level U-Net without global pooling)
            </li>
            <li>
              <span className="text-slate-400">Training Period:</span> {REPORTED_MODEL_META.trainSplit}
            </li>
            <li>
              <span className="text-slate-400">Validation Period:</span> {REPORTED_MODEL_META.valSplit}
            </li>
            <li>
              <span className="text-slate-400">Inference Engine:</span> PyTorch CPU-only (max 4 intra-op threads, 100% offline)
            </li>
            <li>
              <span className="text-slate-400">Backend & Frontend:</span> FastAPI + Uvicorn (<code className="font-mono text-cyan-300">serve.py</code>) · React, Vite, Tailwind CSS, React-Leaflet + Canvas, Recharts
            </li>
          </ul>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900/70 p-4 space-y-2 text-xs">
          <div className="flex items-center gap-2 font-semibold text-slate-100 text-sm">
            <Server className="h-4 w-4 text-teal-400" />
            API Endpoints & 6-Channel Physical Contract
          </div>
          <p className="text-slate-400">
            <code className="font-mono text-cyan-300">POST /health</code> checks single-init model readiness;{" "}
            <code className="font-mono text-cyan-300">POST /simulate</code> expects (3, 6, 32, 36) physical states and returns (steps, 6, 32, 36) rollouts:
          </p>
          <div className="font-mono text-[11px] text-cyan-200 space-y-0.5 pt-1">
            {CHANNELS.map((c) => (
              <div key={c.key}>
                [{c.index}] {c.key.padEnd(5, " ")} — {c.name} (
                {c.key === "t2m"
                  ? `${c.unit}; UI displays °C`
                  : c.key === "msl"
                    ? `${c.unit}; UI displays hPa`
                    : c.unit}
                )
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Perturbation Methodology */}
      <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-5 space-y-2.5 text-xs">
        <div className="flex items-center gap-2 font-semibold text-slate-100 text-sm">
          <Zap className="h-4 w-4 text-amber-300" />
          Perturbation Methodology (Multiverse − Prime)
        </div>
        <p className="text-slate-300 leading-relaxed">
          Scenario simulations construct an explicit <code className="font-mono text-cyan-300">(6, 32, 36)</code> physical delta array matching backend <code className="font-mono text-cyan-300">make_shock</code> semantics, applied solely to the final input state (<code className="font-mono text-cyan-300">init_states[-1]</code>) before executing real <code className="font-mono text-cyan-300">POST /simulate</code> inference:
        </p>
        <div className="grid gap-2.5 md:grid-cols-3 pt-1">
          {SHOCK_SCENARIOS.map((sc) => (
            <div key={sc.id} className="rounded-lg border border-slate-800 bg-navy-950/70 p-3 space-y-1">
              <div className="font-semibold text-slate-100">{sc.title}</div>
              <div className="font-mono text-[10px] text-cyan-300">{sc.regionLabel}</div>
              <div className="text-[11px] text-slate-400">{sc.formula}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-5 space-y-2.5 text-xs">
        <div className="flex items-center gap-2 font-semibold text-slate-100 text-sm">
          <Map className="h-4 w-4 text-cyan-400" />
          Dataset & Offline Map Boundaries Attribution
        </div>
        <p className="text-slate-300 leading-relaxed">
          All inference and map boundaries run <strong>100% offline</strong> with zero external tile or weather API dependencies:
        </p>
        <ul className="list-disc pl-5 text-slate-300 space-y-1.5 leading-relaxed">
          <li>
            <strong>Climate Reanalysis Data:</strong> Historical fields derived from <strong>ERA5 / WeatherBench 2</strong> (CC BY 4.0).
          </li>
          <li>
            <strong>India & State Boundaries (<code className="font-mono text-cyan-300">vardhan-maps</code>):</strong> Code licensed under MIT; boundary geometry derived from OpenStreetMap ({" "}
            <a
              href={MAP_DATA_ATTRIBUTION.osmUrl}
              target="_blank"
              rel="noreferrer"
              className="text-cyan-300 underline"
            >
              {MAP_DATA_ATTRIBUTION.osmText}
            </a>
            ) under <strong>ODbL 1.0</strong> with editorial GoI depiction overrides. {MAP_DATA_ATTRIBUTION.disclaimer}
          </li>
          <li>
            <strong>Surrounding Regional Landmasses (<code className="font-mono text-cyan-300">world-atlas</code>):</strong> Derived from <strong>Natural Earth</strong> (1:50m cultural vectors, ISC / Public Domain) for surrounding countries across the Arabian Sea, Bay of Bengal, and Himalayan domain.
          </li>
        </ul>
      </div>
    </div>
  );
}
