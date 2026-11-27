import React, { useState } from "react";
import Sidebar from "../components/Sidebar";
import Topbar from "../components/Topbar";

export default function DashboardLayout({
  activePage,
  onSelectPage,
  pageTitle,
  pageSubtitle,
  health,
  onRefreshHealth,
  apiBaseUrl,
  onChangeApiBaseUrl,
  hasRollout,
  hasInput,
  shockCount,
  steps,
  selectedDay,
  children,
}) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="min-h-screen flex bg-navy-950 text-slate-100">
      <Sidebar
        activePage={activePage}
        onSelectPage={onSelectPage}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
        hasRollout={hasRollout}
        hasInput={hasInput}
        shockCount={shockCount}
      />
      <div className="flex-1 flex flex-col min-w-0">
        <Topbar
          pageTitle={pageTitle}
          pageSubtitle={pageSubtitle}
          health={health}
          onRefreshHealth={onRefreshHealth}
          apiBaseUrl={apiBaseUrl}
          onChangeApiBaseUrl={onChangeApiBaseUrl}
          onOpenMobileNav={() => setMobileOpen(true)}
          steps={steps}
          selectedDay={selectedDay}
          hasRollout={hasRollout}
        />
        <main className="flex-1 px-3.5 sm:px-5 py-4 max-w-[1620px] w-full mx-auto space-y-4">
          {children}
        </main>
      </div>
    </div>
  );
}
