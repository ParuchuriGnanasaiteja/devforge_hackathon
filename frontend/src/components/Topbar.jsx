import React, { useState } from "react";
import { CalendarClock, CloudRainWind, Menu, Server, Settings2 } from "lucide-react";
import BackendStatus from "./BackendStatus";

export default function Topbar({
  pageTitle,
  pageSubtitle,
  health,
  onRefreshHealth,
  apiBaseUrl,
  onChangeApiBaseUrl,
  onOpenMobileNav,
  steps,
  selectedDay,
  hasRollout,
}) {
  const [showUrlEdit, setShowUrlEdit] = useState(false);
  const [draftUrl, setDraftUrl] = useState(apiBaseUrl);

  const handleSave = (e) => {
    e.preventDefault();
    onChangeApiBaseUrl(draftUrl);
    setShowUrlEdit(false);
  };

  return (
    <header className="sticky top-0 z-[1000] border-b border-slate-800/85 bg-[#040a16]/92 backdrop-blur-md px-4 sm:px-5 py-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex items-center gap-2.5 min-w-0">
          <button
            type="button"
            onClick={onOpenMobileNav}
            className="lg:hidden rounded-lg border border-slate-800 bg-navy-900 p-1.5 text-slate-300 hover:border-cyan-500/40"
            aria-label="Open navigation menu"
          >
            <Menu className="h-4 w-4" />
          </button>

          <div className="flex lg:hidden h-7 w-7 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/15 text-cyan-300 shrink-0">
            <CloudRainWind className="h-4 w-4" />
          </div>

          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="text-sm sm:text-base font-bold tracking-tight text-slate-50 truncate">
                {pageTitle}
              </h1>
              <span className="hidden sm:inline-flex items-center rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] font-medium text-cyan-300">
                PhysicsUNet-v4
              </span>
            </div>
            {pageSubtitle && (
              <p className="text-[11px] text-slate-400 truncate hidden sm:block">{pageSubtitle}</p>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Active Forecast Horizon & Lead Day Indicator */}
          <div className="hidden md:inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-navy-900/90 px-2.5 py-1.5 text-xs">
            <CalendarClock className="h-3.5 w-3.5 text-cyan-400" />
            <span className="text-slate-400">Horizon:</span>
            <span className="font-mono font-semibold text-cyan-200">
              {hasRollout ? `Day ${selectedDay} / ${steps}d` : `${steps}d configured`}
            </span>
          </div>

          <BackendStatus health={health} onRefresh={onRefreshHealth} compact={false} />

          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setDraftUrl(apiBaseUrl);
                setShowUrlEdit((v) => !v);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-navy-900 px-2.5 py-1.5 text-xs text-slate-300 hover:border-cyan-500/40 hover:text-cyan-200 transition-colors"
              title={`Backend URL: ${apiBaseUrl}`}
            >
              <Settings2 className="h-3.5 w-3.5" />
              <span className="hidden xl:inline font-mono">{apiBaseUrl}</span>
            </button>
            {showUrlEdit && (
              <form
                onSubmit={handleSave}
                className="absolute right-0 mt-2 w-72 rounded-xl border border-slate-700 bg-navy-900 p-3 shadow-xl shadow-black/60 space-y-2.5 z-50"
              >
                <label className="flex items-center gap-1.5 text-xs font-medium text-slate-300">
                  <Server className="h-3.5 w-3.5 text-cyan-400" />
                  FastAPI Backend URL
                </label>
                <input
                  type="url"
                  value={draftUrl}
                  onChange={(e) => setDraftUrl(e.target.value)}
                  placeholder="http://localhost:8000"
                  className="w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                />
                <div className="flex justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setShowUrlEdit(false)}
                    className="rounded-md px-2.5 py-1 text-xs text-slate-400 hover:text-slate-200"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    className="rounded-md bg-cyan-600 px-3 py-1 text-xs font-medium text-white hover:bg-cyan-500"
                  >
                    Apply & Check
                  </button>
                </div>
              </form>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
