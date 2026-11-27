import React from "react";
import { Loader2 } from "lucide-react";

export default function LoadingState({ title = "Running model inference...", detail }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-cyan-500/20 bg-navy-900/70 px-6 py-10 text-center">
      <Loader2 className="h-7 w-7 animate-spin text-cyan-400" />
      <p className="mt-3 text-sm font-medium text-slate-100">{title}</p>
      {detail && <p className="mt-1 max-w-md text-xs text-slate-400">{detail}</p>}
    </div>
  );
}
