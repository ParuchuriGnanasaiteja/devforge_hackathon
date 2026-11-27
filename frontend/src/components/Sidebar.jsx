import React from "react";
import {
  BarChart3,
  CloudRainWind,
  GitCompare,
  Globe2,
  Info,
  Map,
  PlayCircle,
  Zap,
  X,
} from "lucide-react";

export const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: Map, desc: "India digital twin & trends" },
  { id: "explorer", label: "Forecast Explorer", icon: Globe2, desc: "Day 1–14 & cell inspector" },
  { id: "forecast", label: "Forecast Studio", icon: PlayCircle, desc: "Upload JSON & /simulate" },
  { id: "shocks", label: "Scenario Lab", icon: Zap, desc: "Multiverse shock runs" },
  { id: "compare", label: "Comparison Maps", icon: GitCompare, desc: "Prime vs Multiverse diff" },
  { id: "insights", label: "Scientific Validation", icon: BarChart3, desc: "PhysicsUNet-v4 metrics" },
  { id: "about", label: "About", icon: Info, desc: "Contract & attributions" },
];

export default function Sidebar({
  activePage,
  onSelectPage,
  mobileOpen,
  onCloseMobile,
  hasRollout,
  hasInput,
  shockCount = 0,
}) {
  const content = (
    <div className="flex h-full flex-col justify-between bg-[#040a15] border-r border-slate-800/80 px-3 py-4">
      <div>
        <div className="flex items-center justify-between px-2 pb-4 border-b border-slate-800/80">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-500/45 bg-gradient-to-br from-cyan-500/25 to-teal-500/10 text-cyan-300 shadow-sm shadow-cyan-950/60">
              <CloudRainWind className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-slate-50">MonsoonVerse</div>
              <div className="text-[11px] font-medium text-cyan-400">India Climate Twin</div>
            </div>
          </div>
          {onCloseMobile && (
            <button
              type="button"
              onClick={onCloseMobile}
              className="lg:hidden rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
              aria-label="Close navigation"
            >
              <X className="h-5 w-5" />
            </button>
          )}
        </div>

        <nav className="mt-3.5 space-y-1" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectPage(item.id);
                  if (onCloseMobile) onCloseMobile();
                }}
                className={`w-full flex items-center gap-2.5 rounded-xl px-2.5 py-2 text-left transition-all border ${
                  active
                    ? "border-cyan-500/40 bg-cyan-500/14 text-cyan-50 shadow-sm shadow-cyan-950/50"
                    : "border-transparent text-slate-400 hover:bg-navy-900/90 hover:text-slate-200"
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? "text-cyan-300" : "text-slate-500"}`} />
                <div className="min-w-0 flex-1">
                  <div className="text-xs sm:text-[13px] font-semibold truncate">{item.label}</div>
                  <div className="text-[10px] text-slate-500 truncate">{item.desc}</div>
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="rounded-xl border border-slate-800/80 bg-navy-900/65 p-3 text-[11px] space-y-1.5">
        <div className="flex items-center justify-between text-slate-400">
          <span>Input State</span>
          <span className={`font-mono ${hasInput ? "text-emerald-300" : "text-slate-500"}`}>
            {hasInput ? "Validated" : "Awaiting"}
          </span>
        </div>
        <div className="flex items-center justify-between text-slate-400">
          <span>Forecast</span>
          <span className={`font-mono ${hasRollout ? "text-cyan-300" : "text-slate-500"}`}>
            {hasRollout ? "Active" : "None"}
          </span>
        </div>
        <div className="flex items-center justify-between text-slate-400">
          <span>Shock Runs</span>
          <span className={`font-mono ${shockCount > 0 ? "text-amber-300" : "text-slate-500"}`}>
            {shockCount}
          </span>
        </div>
        <div className="pt-1.5 border-t border-slate-800/80 text-[10px] leading-relaxed text-slate-500">
          Offline CPU simulation · 32 × 36 (1° × 1°) ERA5-grid domain.
        </div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:block lg:w-60 shrink-0 h-screen sticky top-0">{content}</aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-[1200] flex lg:hidden">
          <div className="fixed inset-0 bg-black/75 backdrop-blur-xs" onClick={onCloseMobile} />
          <aside className="relative z-10 w-64 max-w-[85vw] h-full">{content}</aside>
        </div>
      )}
    </>
  );
}
