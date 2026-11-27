import React from "react";
import { AlertCircle } from "lucide-react";

export default function ErrorState({ title = "Action Failed", message, action }) {
  return (
    <div
      role="alert"
      className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 rounded-xl border border-rose-500/35 bg-rose-950/25 px-4 py-3.5 text-rose-200"
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="h-5 w-5 shrink-0 text-rose-400 mt-0.5" />
        <div>
          <h4 className="text-sm font-semibold text-rose-100">{title}</h4>
          <p className="mt-0.5 text-xs text-rose-200/85 break-words">{message}</p>
        </div>
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}
