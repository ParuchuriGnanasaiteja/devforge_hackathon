import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Cpu, Layers, ShieldCheck, CheckCircle2, ArrowRight } from "lucide-react";
import MetricCard from "../components/MetricCard";
import BackendStatus from "../components/BackendStatus";
import {
  REPORTED_LEAD_SKILL,
  REPORTED_MODEL_META,
  REPORTED_SPRINT_EXPERIMENTS,
  REPORTED_VALIDATION_SCORES,
} from "../constants/validationMetrics";

const SCORE_BREAKDOWN = [
  {
    component: "Forecast RMSE",
    achieved: REPORTED_VALIDATION_SCORES.rmseScore,
    max: REPORTED_VALIDATION_SCORES.rmseMax,
    pct: Number(
      ((REPORTED_VALIDATION_SCORES.rmseScore / REPORTED_VALIDATION_SCORES.rmseMax) * 100).toFixed(1)
    ),
    color: "#38bdf8",
  },
  {
    component: "Heavy Rain CSI",
    achieved: REPORTED_VALIDATION_SCORES.csiScore,
    max: REPORTED_VALIDATION_SCORES.csiMax,
    pct: Number(
      ((REPORTED_VALIDATION_SCORES.csiScore / REPORTED_VALIDATION_SCORES.csiMax) * 100).toFixed(1)
    ),
    color: "#2dd4bf",
  },
  {
    component: "Anti-Blur (D8)",
    achieved: REPORTED_VALIDATION_SCORES.antiBlurScore,
    max: REPORTED_VALIDATION_SCORES.antiBlurMax,
    pct: Number(
      (
        (REPORTED_VALIDATION_SCORES.antiBlurScore / REPORTED_VALIDATION_SCORES.antiBlurMax) *
        100
      ).toFixed(1)
    ),
    color: "#34d399",
  },
  {
    component: "Shock Causality",
    achieved: REPORTED_VALIDATION_SCORES.causalityScore,
    max: REPORTED_VALIDATION_SCORES.causalityMax,
    pct: Number(
      (
        (REPORTED_VALIDATION_SCORES.causalityScore / REPORTED_VALIDATION_SCORES.causalityMax) *
        100
      ).toFixed(1)
    ),
    color: "#fbbf24",
  },
];

export default function ModelInsightsPage({ health, onRefreshHealth }) {
  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-amber-500/25 bg-amber-950/20 px-4 py-3 text-xs text-amber-200">
        Offline Validation & Benchmark Notice: All figures below come from offline validation on held-out 2020–2021 ERA5 windows (52 windows) and CPU profiling — not live weather readings or official competition scores.
      </div>

      {/* Key Architecture & Validation Metrics */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Model Architecture"
          value="PhysicsUNet-v4"
          badge={`${REPORTED_MODEL_META.parameters.toLocaleString()} params`}
          sublabel="4-harmonic seasonal anomaly + local U-Net"
          accent="cyan"
          icon={Layers}
        />
        <MetricCard
          label="Offline Validation Score"
          value={`${REPORTED_VALIDATION_SCORES.totalScore} / 70`}
          badge="Retained V4"
          sublabel={`RMSE ${REPORTED_VALIDATION_SCORES.rmseScore}/30 · CSI ${REPORTED_VALIDATION_SCORES.csiScore}/15 · Blur 10/10`}
          accent="teal"
          icon={ShieldCheck}
        />
        <MetricCard
          label="Shock Causality Score"
          value={`${REPORTED_VALIDATION_SCORES.causalityScore} / 15`}
          badge={`Null ${REPORTED_VALIDATION_SCORES.nullConsistencyPct}%`}
          sublabel={`Warm BoB ${REPORTED_VALIDATION_SCORES.warmOcean52wPct}% (52w) · Stall ${REPORTED_VALIDATION_SCORES.monsoonStall52wPct}%`}
          accent="amber"
        />
        <MetricCard
          label="CPU Footprint (4 Threads)"
          value={`${REPORTED_VALIDATION_SCORES.cpuMeanMs10d} ms`}
          badge={`p95 ${REPORTED_VALIDATION_SCORES.cpuP95Ms10d} ms`}
          sublabel={`Peak RSS ${REPORTED_VALIDATION_SCORES.peakRssMb} MB · Ckpt ${REPORTED_MODEL_META.checkpointSizeKb}`}
          accent="emerald"
          icon={Cpu}
        />
      </div>

      {/* PhysicsUNet-v4 Architecture Pipeline Visual */}
      <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              PhysicsUNet-v4 Inference Pipeline
            </h3>
            <p className="text-xs text-slate-400">
              {REPORTED_MODEL_META.modelName} · {REPORTED_MODEL_META.parameters.toLocaleString()}{" "}
              parameters · Train {REPORTED_MODEL_META.trainSplit} · Val {REPORTED_MODEL_META.valSplit}
            </p>
          </div>
          <BackendStatus health={health} onRefresh={onRefreshHealth} compact />
        </div>

        <div className="grid gap-3 md:grid-cols-4">
          <div className="rounded-xl border border-cyan-500/25 bg-navy-950/75 p-3.5 space-y-1.5">
            <div className="flex items-center justify-between text-[11px] font-mono text-cyan-300">
              <span>STAGE 1</span>
              <ArrowRight className="h-3.5 w-3.5 hidden md:block text-slate-500" />
            </div>
            <div className="text-xs font-semibold text-slate-100">
              Fourier Seasonal Anomaly
            </div>
            <p className="text-[11px] leading-relaxed text-slate-400">
              4 periodic harmonics (9 basis terms) fitted on 2005–2019 remove climatological seasonal bias before rollout.
            </p>
          </div>

          <div className="rounded-xl border border-cyan-500/25 bg-navy-950/75 p-3.5 space-y-1.5">
            <div className="flex items-center justify-between text-[11px] font-mono text-cyan-300">
              <span>STAGE 2</span>
              <ArrowRight className="h-3.5 w-3.5 hidden md:block text-slate-500" />
            </div>
            <div className="text-xs font-semibold text-slate-100">TemporalGatedFusion</div>
            <p className="text-[11px] leading-relaxed text-slate-400">
              Fuses 3-day histories (t-2, t-1, t) and day-to-day differences (dx1, dx2) via gated 1×1 GLU projections.
            </p>
          </div>

          <div className="rounded-xl border border-cyan-500/25 bg-navy-950/75 p-3.5 space-y-1.5">
            <div className="flex items-center justify-between text-[11px] font-mono text-cyan-300">
              <span>STAGE 3</span>
              <ArrowRight className="h-3.5 w-3.5 hidden md:block text-slate-500" />
            </div>
            <div className="text-xs font-semibold text-slate-100">3×3 Physics Operators</div>
            <p className="text-[11px] leading-relaxed text-slate-400">
              Finite-difference divergence, vorticity, moisture/thermal advection, and sea-level pressure gradients on 32 × 36.
            </p>
          </div>

          <div className="rounded-xl border border-cyan-500/25 bg-navy-950/75 p-3.5 space-y-1.5">
            <div className="text-[11px] font-mono text-cyan-300">STAGE 4</div>
            <div className="text-xs font-semibold text-slate-100">
              Local U-Net (32×36 ↔ 16×18)
            </div>
            <p className="text-[11px] leading-relaxed text-slate-400">
              Replicate-padded 3×3 residual blocks (mid_dilation=2), zero global pooling, preventing non-physical shock teleportation.
            </p>
          </div>
        </div>

        <div className="pt-2 border-t border-slate-800 flex flex-wrap gap-4 text-[11px] font-mono text-slate-400">
          <span>SHA256: {REPORTED_MODEL_META.checkpointSha256.slice(0, 20)}...</span>
          <span>ML Tests: {REPORTED_VALIDATION_SCORES.mlTestsPassed} passed</span>
          <span>
            Schema Validator: {REPORTED_VALIDATION_SCORES.schemaValidatorChecksPassed}/6 passed
          </span>
        </div>
      </div>

      {/* Charts: Component Score Breakdown + Lead-Day Skill Trajectory */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Component Score Breakdown */}
        <div className="lg:col-span-5 rounded-xl border border-slate-800 bg-navy-900/75 p-5 space-y-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Offline Benchmark Breakdown (Total 67.15 / 70)
            </h3>
            <p className="text-xs text-slate-400">
              Percentage of maximum component points achieved on held-out 2020–2021 windows.
            </p>
          </div>

          <div className="h-52 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={SCORE_BREAKDOWN}
                layout="vertical"
                margin={{ top: 4, right: 18, left: 10, bottom: 0 }}
              >
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis type="number" domain={[0, 100]} stroke="#94a3b8" fontSize={11} unit="%" />
                <YAxis type="category" dataKey="component" stroke="#cbd5e1" fontSize={11} width={110} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#071020",
                    borderColor: "#1e3a5f",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                  formatter={(_, __, item) => [
                    `${item.payload.achieved} / ${item.payload.max} (${item.payload.pct}%)`,
                    item.payload.component,
                  ]}
                />
                <Bar dataKey="pct" radius={[0, 6, 6, 0]}>
                  {SCORE_BREAKDOWN.map((entry) => (
                    <Cell key={entry.component} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs font-mono">
            {SCORE_BREAKDOWN.map((item) => (
              <div
                key={item.component}
                className="rounded-lg border border-slate-800 bg-navy-950/65 px-2.5 py-2 flex items-center justify-between"
              >
                <span className="font-sans text-[11px] text-slate-300">{item.component}</span>
                <span className="text-cyan-200 font-semibold">
                  {item.achieved}/{item.max}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Reported Lead-Day Skill Trajectory Chart */}
        <div className="lg:col-span-7 rounded-xl border border-slate-800 bg-navy-900/75 p-5 space-y-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Reported Forecast Skill & Heavy-Rain CSI Across Horizons (52 Windows)
            </h3>
            <p className="text-xs text-slate-400">
              Mean skill score vs best reference baseline (SS_best) and &gt;10 mm/day heavy rainfall CSI at Days 1, 4, 8, 10, and 14.
            </p>
          </div>
          <div className="h-52 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={REPORTED_LEAD_SKILL} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="day" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} domain={[-0.06, 0.58]} />
                <ReferenceLine y={0} stroke="#475569" strokeDasharray="4 4" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#071020",
                    borderColor: "#1e3a5f",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Legend />
                <Line
                  type="monotone"
                  dataKey="v4Skill"
                  name="PhysicsUNet-v4 SS_best"
                  stroke="#22d3ee"
                  strokeWidth={2.5}
                  dot={{ r: 3.5 }}
                />
                <Line
                  type="monotone"
                  dataKey="v3Skill"
                  name="LocalResNet-v3 SS_best"
                  stroke="#94a3b8"
                  strokeWidth={1.8}
                  strokeDasharray="4 4"
                  dot={{ r: 2.5 }}
                />
                <Line
                  type="monotone"
                  dataKey="csi"
                  name="V4 Heavy-Rain CSI (>10mm/d)"
                  stroke="#34d399"
                  strokeWidth={2}
                  dot={{ r: 3 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-cols-5 gap-2 text-center font-mono text-[11px]">
            {REPORTED_LEAD_SKILL.map((d) => (
              <div key={d.day} className="rounded-lg border border-slate-800 bg-navy-950/70 p-2">
                <div className="text-slate-400">{d.day}</div>
                <div className="text-cyan-200 font-semibold">
                  {d.v4Skill >= 0 ? "+" : ""}
                  {d.v4Skill.toFixed(4)}
                </div>
                <div className="text-[10px] text-emerald-300">CSI {d.csi.toFixed(3)}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Final Optimization Sprint Comparison Table */}
      <div className="rounded-xl border border-slate-800 bg-navy-900/75 p-5 space-y-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            Final V4 Optimization Sprint — 7 Controlled Experiments
          </h3>
          <p className="text-xs text-slate-400">
            V4 was conservatively retained because no candidate improved total score by the preferred &gt;=0.50 pt margin without reducing Day 8–14 skill or warm_ocean causality.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Experiment</th>
                <th className="py-2 pr-3">Score (13w/70)</th>
                <th className="py-2 pr-3">RMSE (/30)</th>
                <th className="py-2 pr-3">Causality (/15)</th>
                <th className="py-2 pr-3">Day 8 SS</th>
                <th className="py-2 pr-3">Day 14 SS</th>
                <th className="py-2 pr-3">Warm 13w</th>
                <th className="py-2">10d Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
              {REPORTED_SPRINT_EXPERIMENTS.map((row) => (
                <tr key={row.id} className={row.retained ? "bg-cyan-500/10" : ""}>
                  <td className="py-2 pr-3 font-sans font-medium text-slate-100 flex items-center gap-1.5">
                    {row.retained && <CheckCircle2 className="h-3.5 w-3.5 text-cyan-400 shrink-0" />}
                    {row.label}
                  </td>
                  <td className="py-2 pr-3">{row.score13w.toFixed(2)}</td>
                  <td className="py-2 pr-3">{row.rmse.toFixed(2)}</td>
                  <td className="py-2 pr-3">{row.causality.toFixed(2)}</td>
                  <td className="py-2 pr-3">
                    {row.d8Skill >= 0 ? "+" : ""}
                    {row.d8Skill.toFixed(4)}
                  </td>
                  <td className="py-2 pr-3">
                    {row.d14Skill >= 0 ? "+" : ""}
                    {row.d14Skill.toFixed(4)}
                  </td>
                  <td className="py-2 pr-3">{row.warm13w.toFixed(1)}%</td>
                  <td className="py-2">{row.latencyMs.toFixed(2)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
