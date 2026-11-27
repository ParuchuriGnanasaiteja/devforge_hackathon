import { GRID, LAT_COORDS, LON_COORDS, SHOCK_BOXES } from "../constants/climate.js";

export const SHOCK_SCENARIOS = [
  {
    id: "warm_ocean",
    title: "Warm Bay of Bengal",
    badge: "Thermal + Moisture Shock",
    regionLabel: "8°N–20°N, 82°E–94°E",
    summary:
      "Applies +3.0 K lower-tropospheric temperature anomaly and +15% of initial column water vapour (TCWV) across the Bay of Bengal domain on the final input day (init_states[-1]).",
    formula: "delta[t2m] = +3.0 K; delta[tcwv] = +0.15 × initial TCWV",
    accent: "amber",
  },
  {
    id: "monsoon_stall",
    title: "Arabian Sea Monsoon Stall",
    badge: "Wind Momentum Shock",
    regionLabel: "8°N–20°N, 65°E–75°E",
    summary:
      "Weakens incoming zonal and meridional 10m winds by 40% across the Arabian Sea low-level jet box on the final input day (init_states[-1]) without modifying pressure or humidity.",
    formula: "delta[u10] = -0.40 × initial U10; delta[v10] = -0.40 × initial V10",
    accent: "cyan",
  },
  {
    id: "null",
    title: "No Shock (Zero Perturbation)",
    badge: "Determinism Baseline",
    regionLabel: "Entire 32 × 36 Grid",
    summary:
      "Sends an explicit all-zero (6, 32, 36) perturbation array to /simulate to verify deterministic equality with the unperturbed baseline rollout.",
    formula: "delta[all channels] = 0.0 everywhere",
    accent: "emerald",
  },
];

function createZeroPerturbation() {
  return Array.from({ length: GRID.NC }, () =>
    Array.from({ length: GRID.NLAT }, () => new Array(GRID.NLON).fill(0.0))
  );
}

/**
 * Construct a [6, 32, 36] physical perturbation matching monsoon_r1.scoring.make_shock semantics.
 * @param {"warm_ocean" | "monsoon_stall" | "null"} scenarioId
 * @param {number[][][]} lastState init_states[-1] shape [6, 32, 36]
 */
export function buildShockPerturbation(scenarioId, lastState) {
  const pert = createZeroPerturbation();
  if (scenarioId === "null") {
    return { perturbation: pert, affectedCells: 0, box: null };
  }

  const box = SHOCK_BOXES[scenarioId];
  if (!box) {
    throw new Error(`Unknown shock scenario: ${scenarioId}`);
  }

  let affectedCells = 0;
  for (let i = 0; i < GRID.NLAT; i += 1) {
    const lat = LAT_COORDS[i];
    if (lat < box.latMin || lat > box.latMax) continue;
    for (let j = 0; j < GRID.NLON; j += 1) {
      const lon = LON_COORDS[j];
      if (lon < box.lonMin || lon > box.lonMax) continue;
      affectedCells += 1;
      if (scenarioId === "warm_ocean") {
        pert[0][i][j] = 3.0;
        pert[5][i][j] = 0.15 * lastState[5][i][j];
      } else if (scenarioId === "monsoon_stall") {
        pert[2][i][j] = -0.4 * lastState[2][i][j];
        pert[3][i][j] = -0.4 * lastState[3][i][j];
      }
    }
  }
  return { perturbation: pert, affectedCells, box };
}
