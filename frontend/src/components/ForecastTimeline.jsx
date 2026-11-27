import React, { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Eye, Pause, Play } from "lucide-react";

export default function ForecastTimeline({
  steps,
  selectedDay,
  onChange,
  showObservedOption = false,
  viewingObserved = false,
  onSelectObserved = null,
  observedDate = null,
  compact = false,
}) {
  const [playing, setPlaying] = useState(false);
  const selectedDayRef = useRef(selectedDay);
  selectedDayRef.current = selectedDay;

  useEffect(() => {
    if (!playing || !steps || steps <= 1 || viewingObserved) return undefined;
    const timer = setInterval(() => {
      const next = selectedDayRef.current >= steps ? 1 : selectedDayRef.current + 1;
      onChange(next);
    }, 750);
    return () => clearInterval(timer);
  }, [playing, steps, viewingObserved, onChange]);

  useEffect(() => {
    if (!steps || selectedDay > steps || viewingObserved) {
      setPlaying(false);
    }
  }, [steps, selectedDay, viewingObserved]);

  if (!steps || steps < 1) return null;

  return (
    <div className="rounded-xl border border-slate-800/90 bg-navy-900/75 px-3.5 py-3 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Timeline
          </span>

          {viewingObserved ? (
            <span className="rounded-md border border-emerald-500/40 bg-emerald-950/60 px-2 py-0.5 font-mono text-xs font-semibold text-emerald-200">
              Latest Observed Input (init_states[-1]{observedDate ? ` · ${observedDate}` : ""})
            </span>
          ) : (
            <>
              <span className="rounded-md border border-cyan-500/35 bg-cyan-950/60 px-2 py-0.5 font-mono text-xs font-semibold text-cyan-200">
                Forecast Day {selectedDay} / {steps}
              </span>
              <span className="hidden sm:inline font-mono text-[11px] text-slate-500">
                rollout[{selectedDay - 1}]
              </span>
            </>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              onSelectObserved?.(false);
              onChange(selectedDay <= 1 ? steps : selectedDay - 1);
            }}
            className="rounded-md border border-slate-700 bg-navy-950 p-1 text-slate-300 hover:border-cyan-400/50 hover:text-cyan-200"
            aria-label="Previous forecast day"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>

          {steps > 1 && (
            <button
              type="button"
              onClick={() => {
                onSelectObserved?.(false);
                setPlaying((p) => !p);
              }}
              className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                playing && !viewingObserved
                  ? "border-amber-400/60 bg-amber-500/15 text-amber-200"
                  : "border-cyan-500/40 bg-cyan-500/15 text-cyan-200 hover:bg-cyan-500/25"
              }`}
            >
              {playing && !viewingObserved ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
              {playing && !viewingObserved ? "Pause" : "Animate"}
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              onSelectObserved?.(false);
              onChange(selectedDay >= steps ? 1 : selectedDay + 1);
            }}
            className="rounded-md border border-slate-700 bg-navy-950 p-1 text-slate-300 hover:border-cyan-400/50 hover:text-cyan-200"
            aria-label="Next forecast day"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {!compact && steps > 1 && (
        <input
          type="range"
          min={1}
          max={steps}
          step={1}
          value={selectedDay}
          onChange={(e) => {
            setPlaying(false);
            onSelectObserved?.(false);
            onChange(Number(e.target.value));
          }}
          className="w-full accent-cyan-400 cursor-pointer"
          aria-label="Forecast day timeline slider"
        />
      )}

      <div className="flex flex-wrap items-center gap-1.5">
        {showObservedOption && onSelectObserved && (
          <>
            <button
              type="button"
              onClick={() => {
                setPlaying(false);
                onSelectObserved(true);
              }}
              className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 font-mono text-[11px] transition-colors ${
                viewingObserved
                  ? "border-emerald-400 bg-emerald-500/25 font-semibold text-emerald-50 shadow-sm shadow-emerald-950"
                  : "border-emerald-500/30 bg-emerald-950/30 text-emerald-300 hover:border-emerald-400/60"
              }`}
              title="Inspect latest observed input (init_states[-1]), separate from forecast rollout days"
            >
              <Eye className="h-3 w-3" />
              Obs (T-0)
            </button>
            <span className="h-4 w-px bg-slate-700/80 mx-0.5" aria-hidden="true" />
          </>
        )}

        <div className="flex flex-wrap gap-1 flex-1">
          {Array.from({ length: steps }, (_, i) => i + 1).map((day) => {
            const active = !viewingObserved && day === selectedDay;
            return (
              <button
                key={day}
                type="button"
                onClick={() => {
                  setPlaying(false);
                  onSelectObserved?.(false);
                  onChange(day);
                }}
                className={`min-w-[34px] flex-1 sm:flex-none rounded-md border px-2 py-1 font-mono text-[11px] transition-colors ${
                  active
                    ? "border-cyan-400 bg-cyan-500/25 font-semibold text-cyan-50 shadow-sm shadow-cyan-950"
                    : "border-slate-800 bg-navy-950 text-slate-400 hover:border-slate-600 hover:text-slate-200"
                }`}
                title={`Forecast Day ${day} = rollout[${day - 1}]`}
              >
                D{day}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
