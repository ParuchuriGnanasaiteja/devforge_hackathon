import React from "react";
import { RefreshCw, CheckCircle2, AlertTriangle, Loader2 } from "lucide-react";

export default function BackendStatus({ health, onRefresh, compact = false }) {
  const { status, modelName, error, checkedAt } = health;

  const isReady = status === "ready";
  const isChecking = status === "checking";

  const pillClass = isReady
    ? "border-emerald-500/30 bg-emerald-950/50 text-emerald-300"
    : isChecking
      ? "border-cyan-500/30 bg-cyan-950/50 text-cyan-300"
      : "border-rose-500/30 bg-rose-950/50 text-rose-300";

  const tooltipText = error
    ? `Last error: ${error}`
    : checkedAt
      ? `Last checked at ${checkedAt}`
      : "Refresh /health";

  return (
    <div className="flex items-center gap-2">
      <div
        title={tooltipText}
        className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium ${pillClass}`}
      >
        {isReady && <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />}
        {isChecking && <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-cyan-400" />}
        {!isReady && !isChecking && <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-rose-400" />}
        <span>
          {isReady
            ? compact
              ? "API Ready"
              : `Backend Ready • ${modelName}`
            : isChecking
              ? "Checking API..."
              : compact
                ? "API Offline"
                : `Backend Unreachable`}
        </span>
      </div>
      {onRefresh && (
        <button
          type="button"
          onClick={onRefresh}
          title={tooltipText}
          className="inline-flex items-center justify-center rounded-lg border border-slate-700/80 bg-navy-900 p-1.5 text-slate-300 hover:border-cyan-500/40 hover:text-cyan-200 transition-colors"
          aria-label="Refresh backend health"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isChecking ? "animate-spin" : ""}`} />
        </button>
      )}
    </div>
  );
}
