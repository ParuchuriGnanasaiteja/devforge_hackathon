import React, { useRef, useState } from "react";
import { Upload, CheckCircle2, FileJson, Database, Loader2 } from "lucide-react";
import { CHANNELS, REAL_SAMPLE_FILES } from "../constants/climate";
import { validateClimateInput } from "../utils/validation";
import ErrorState from "./ErrorState";

export default function InputUploader({ climateInput, onValidInput, onClearInput }) {
  const fileRef = useRef(null);
  const [dragActive, setDragActive] = useState(false);
  const [validationError, setValidationError] = useState(null);
  const [loadingSample, setLoadingSample] = useState(null);

  const handleParsedJson = (rawText, sourceName) => {
    let parsed;
    try {
      parsed = JSON.parse(rawText);
    } catch (err) {
      setValidationError(`Invalid JSON syntax in ${sourceName}: ${err.message}`);
      return;
    }
    const res = validateClimateInput(parsed);
    if (!res.ok) {
      setValidationError(res.error);
      return;
    }
    setValidationError(null);
    onValidInput({
      ...res.value,
      sourceName,
      loadedAt: new Date().toLocaleTimeString(),
    });
  };

  const handleFile = (file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => handleParsedJson(String(reader.result || ""), file.name);
    reader.onerror = () => setValidationError(`Could not read file ${file.name}.`);
    reader.readAsText(file);
  };

  const handleLoadRealSample = async (sample) => {
    setLoadingSample(sample.id);
    setValidationError(null);
    try {
      const res = await fetch(sample.path);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} fetching ${sample.path}`);
      }
      const txt = await res.text();
      handleParsedJson(txt, sample.title);
    } catch (err) {
      setValidationError(`Unable to load validation sample: ${err.message}`);
    } finally {
      setLoadingSample(null);
    }
  };

  return (
    <div className="space-y-4">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragActive(false);
          const f = e.dataTransfer?.files?.[0];
          if (f) handleFile(f);
        }}
        className={`rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
          dragActive
            ? "border-cyan-400 bg-cyan-950/25"
            : "border-slate-700/80 bg-navy-900/60 hover:border-slate-600"
        }`}
      >
        <Upload className="mx-auto h-8 w-8 text-cyan-400" />
        <h3 className="mt-3 text-sm font-semibold text-slate-100">
          Upload 3-Day Climate Input JSON (shape 3, 6, 32, 36)
        </h3>
        <p className="mt-1 text-xs text-slate-400">
          Drag and drop a <code className="font-mono text-slate-300">.json</code> file or browse local files. Inputs are strictly validated in physical units before calling the backend.
        </p>
        <input
          ref={fileRef}
          type="file"
          accept=".json,application/json"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) handleFile(f);
            e.target.value = "";
          }}
        />
        <div className="mt-4 flex flex-wrap justify-center gap-2.5">
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500 transition-colors"
          >
            <FileJson className="h-4 w-4" />
            Choose Climate JSON File
          </button>
          {climateInput && (
            <button
              type="button"
              onClick={onClearInput}
              className="rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs font-medium text-slate-300 hover:border-slate-500"
            >
              Clear Loaded Input
            </button>
          )}
        </div>
      </div>

      {/* Explicit Authentic Held-Out ERA5 Validation Samples */}
      <div className="rounded-xl border border-slate-800/90 bg-navy-900/50 p-4">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
          <Database className="h-3.5 w-3.5 text-teal-400" />
          Authentic Validation Samples (Exported from Held-Out 2020 Split)
        </div>
        <p className="mt-1 text-xs text-slate-400">
          No simulated or random inputs are ever generated. For quick demonstration, you may explicitly load one of the exported real 3-day ERA5 validation JSON fixtures:
        </p>
        <div className="mt-3 grid gap-2.5 sm:grid-cols-2">
          {REAL_SAMPLE_FILES.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={Boolean(loadingSample)}
              onClick={() => handleLoadRealSample(s)}
              className="flex items-center justify-between gap-2 rounded-lg border border-slate-800 bg-navy-950/70 px-3 py-2.5 text-left hover:border-cyan-500/40 transition-colors disabled:opacity-50"
            >
              <div>
                <div className="text-xs font-semibold text-slate-100">{s.title}</div>
                <div className="text-[11px] text-slate-400">{s.subtitle}</div>
              </div>
              {loadingSample === s.id && (
                <Loader2 className="h-4 w-4 animate-spin text-cyan-400 shrink-0" />
              )}
            </button>
          ))}
        </div>
      </div>

      {validationError && <ErrorState title="Input Validation Failed" message={validationError} />}

      {climateInput && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-4 text-xs space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 font-semibold text-emerald-200">
              <CheckCircle2 className="h-4 w-4 text-emerald-400" />
              Valid Input Loaded: {climateInput.sourceName}
            </div>
            <span className="font-mono text-emerald-300/90">Shape: (3, 6, 32, 36) • Loaded {climateInput.loadedAt}</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 font-mono text-[11px] text-slate-300">
            <div>doy_sincos: [{climateInput.doy_sincos[0].toFixed(3)}, {climateInput.doy_sincos[1].toFixed(3)}]</div>
            <div>t2m: {climateInput.diagnostics.t2mMin.toFixed(1)}–{climateInput.diagnostics.t2mMax.toFixed(1)} K</div>
            <div>tp min: {climateInput.diagnostics.tpMin.toFixed(2)} mm/d</div>
            <div>tcwv min: {climateInput.diagnostics.tcwvMin.toFixed(2)} kg/m²</div>
          </div>
          {climateInput.metadata?.dates && (
            <div className="text-[11px] text-slate-400">
              Historical window dates: {climateInput.metadata.dates.join(" -> ")} ({climateInput.metadata.source})
            </div>
          )}
        </div>
      )}

      {/* Required JSON Schema & Channel Order Specification */}
      <div className="rounded-xl border border-slate-800/80 bg-navy-900/40 p-4">
        <div className="text-xs font-semibold text-slate-200 mb-2">
          Required Input Schema & Channel Order (<code className="font-mono text-cyan-300">init_states: (3, 6, 32, 36)</code>, <code className="font-mono text-cyan-300">doy_sincos: (2)</code>)
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-1.5 pr-3">Index</th>
                <th className="py-1.5 pr-3">Channel</th>
                <th className="py-1.5 pr-3">Description</th>
                <th className="py-1.5">Physical Unit</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 text-slate-300">
              {CHANNELS.map((ch) => (
                <tr key={ch.key}>
                  <td className="py-1.5 pr-3 font-mono text-cyan-300">{ch.index}</td>
                  <td className="py-1.5 pr-3 font-mono font-semibold">{ch.key}</td>
                  <td className="py-1.5 pr-3">{ch.name}</td>
                  <td className="py-1.5 font-mono text-slate-400">{ch.unit}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
