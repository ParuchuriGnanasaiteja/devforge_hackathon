import React, { useCallback, useEffect, useState } from "react";
import DashboardLayout from "./layouts/DashboardLayout";
import OverviewPage from "./pages/OverviewPage";
import ClimateExplorerPage from "./pages/ClimateExplorerPage";
import ForecastStudioPage from "./pages/ForecastStudioPage";
import ShockSimulatorPage from "./pages/ShockSimulatorPage";
import ForecastComparisonPage from "./pages/ForecastComparisonPage";
import ModelInsightsPage from "./pages/ModelInsightsPage";
import AboutPage from "./pages/AboutPage";
import { NAV_ITEMS } from "./components/Sidebar";
import { checkBackendHealth, DEFAULT_API_BASE_URL, normalizeBaseUrl } from "./services/api";

export default function App() {
  const [activePage, setActivePage] = useState("overview");
  const [apiBaseUrl, setApiBaseUrl] = useState(() => {
    try {
      return localStorage.getItem("monsoonverse_api_url") || DEFAULT_API_BASE_URL;
    } catch {
      return DEFAULT_API_BASE_URL;
    }
  });

  const [health, setHealth] = useState({
    status: "checking",
    modelName: null,
    error: null,
    checkedAt: null,
  });

  const [climateInput, setClimateInput] = useState(null);
  const [steps, setSteps] = useState(10);
  const [baselineResult, setBaselineResult] = useState(null);
  const [shockResults, setShockResults] = useState({});
  const [activeScenarioId, setActiveScenarioId] = useState("warm_ocean");
  const [selectedChannel, setSelectedChannel] = useState("t2m");
  const [selectedDay, setSelectedDay] = useState(1);

  const refreshHealth = useCallback(
    async (targetUrl = apiBaseUrl) => {
      setHealth((prev) => ({ ...prev, status: "checking", error: null }));
      try {
        const res = await checkBackendHealth(targetUrl);
        setHealth({
          status: res.status === "ready" ? "ready" : "error",
          modelName: res.model_name || "MonsoonVerse-PhysicsUNet-v4",
          error: null,
          checkedAt: new Date().toLocaleTimeString(),
        });
      } catch (err) {
        setHealth({
          status: "error",
          modelName: null,
          error: err.message,
          checkedAt: new Date().toLocaleTimeString(),
        });
      }
    },
    [apiBaseUrl]
  );

  useEffect(() => {
    refreshHealth(apiBaseUrl);
  }, [apiBaseUrl, refreshHealth]);

  const handleChangeApiBaseUrl = (nextUrl) => {
    const clean = normalizeBaseUrl(nextUrl);
    try {
      localStorage.setItem("monsoonverse_api_url", clean);
    } catch {
      // Ignore storage quota / private mode failures
    }
    setApiBaseUrl(clean);
  };

  const handleSetClimateInput = (validInput) => {
    setClimateInput(validInput);
    setBaselineResult(null);
    setShockResults({});
    setSelectedDay(1);
  };

  const handleClearInput = () => {
    setClimateInput(null);
    setBaselineResult(null);
    setShockResults({});
    setSelectedDay(1);
  };

  const handleSetShockResult = (scenarioId, result) => {
    setShockResults((prev) => ({ ...prev, [scenarioId]: result }));
  };

  const activeMeta = NAV_ITEMS.find((n) => n.id === activePage) || NAV_ITEMS[0];
  const shockCount = Object.keys(shockResults).length;

  return (
    <DashboardLayout
      activePage={activePage}
      onSelectPage={setActivePage}
      pageTitle={activeMeta.label}
      pageSubtitle={activeMeta.desc}
      health={health}
      onRefreshHealth={() => refreshHealth(apiBaseUrl)}
      apiBaseUrl={apiBaseUrl}
      onChangeApiBaseUrl={handleChangeApiBaseUrl}
      hasRollout={Boolean(baselineResult?.rollout)}
      hasInput={Boolean(climateInput)}
      shockCount={shockCount}
      steps={baselineResult?.rollout?.length || steps}
      selectedDay={selectedDay}
    >
      {activePage === "overview" && (
        <OverviewPage
          apiBaseUrl={apiBaseUrl}
          health={health}
          climateInput={climateInput}
          onSetClimateInput={handleSetClimateInput}
          steps={steps}
          baselineResult={baselineResult}
          onSetBaselineResult={setBaselineResult}
          shockResults={shockResults}
          activeScenarioId={activeScenarioId}
          selectedChannel={selectedChannel}
          onSelectChannel={setSelectedChannel}
          selectedDay={selectedDay}
          onSelectDay={setSelectedDay}
          onNavigate={setActivePage}
          onRefreshHealth={() => refreshHealth(apiBaseUrl)}
        />
      )}

      {activePage === "explorer" && (
        <ClimateExplorerPage
          climateInput={climateInput}
          baselineResult={baselineResult}
          selectedChannel={selectedChannel}
          onSelectChannel={setSelectedChannel}
          selectedDay={selectedDay}
          onSelectDay={setSelectedDay}
          onNavigate={setActivePage}
        />
      )}

      {activePage === "forecast" && (
        <ForecastStudioPage
          apiBaseUrl={apiBaseUrl}
          climateInput={climateInput}
          onSetClimateInput={handleSetClimateInput}
          onClearInput={handleClearInput}
          steps={steps}
          onSetSteps={setSteps}
          baselineResult={baselineResult}
          onSetBaselineResult={setBaselineResult}
          selectedChannel={selectedChannel}
          onSelectChannel={setSelectedChannel}
          selectedDay={selectedDay}
          onSelectDay={setSelectedDay}
          onNavigate={setActivePage}
          onRefreshHealth={() => refreshHealth(apiBaseUrl)}
        />
      )}

      {activePage === "shocks" && (
        <ShockSimulatorPage
          apiBaseUrl={apiBaseUrl}
          climateInput={climateInput}
          steps={steps}
          baselineResult={baselineResult}
          onSetBaselineResult={setBaselineResult}
          shockResults={shockResults}
          onSetShockResult={handleSetShockResult}
          activeScenarioId={activeScenarioId}
          onSelectScenarioId={setActiveScenarioId}
          selectedChannel={selectedChannel}
          onSelectChannel={setSelectedChannel}
          selectedDay={selectedDay}
          onSelectDay={setSelectedDay}
          onNavigate={setActivePage}
        />
      )}

      {activePage === "compare" && (
        <ForecastComparisonPage
          baselineResult={baselineResult}
          shockResults={shockResults}
          activeScenarioId={activeScenarioId}
          onSelectScenarioId={setActiveScenarioId}
          selectedChannel={selectedChannel}
          onSelectChannel={setSelectedChannel}
          selectedDay={selectedDay}
          onSelectDay={setSelectedDay}
          onNavigate={setActivePage}
        />
      )}

      {activePage === "insights" && (
        <ModelInsightsPage health={health} onRefreshHealth={() => refreshHealth(apiBaseUrl)} />
      )}

      {activePage === "about" && <AboutPage />}
    </DashboardLayout>
  );
}
