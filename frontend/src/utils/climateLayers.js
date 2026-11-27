import { GRID, LAT_COORDS, LON_COORDS, SHOCK_BOXES } from "../constants/climate.js";
import { computeFieldStats } from "./validation.js";

export function kelvinToCelsius(k) {
  return k - 273.15;
}

export function pascalsToHpa(pa) {
  return pa / 100.0;
}

/**
 * Meteorological wind direction (degrees clockwise from North from which wind blows).
 * Returns null if calm (< 0.1 m/s).
 */
export function computeWindFromDegrees(u, v) {
  if (!Number.isFinite(u) || !Number.isFinite(v)) return null;
  if (Math.hypot(u, v) < 0.1) return null;
  return ((Math.atan2(-u, -v) * 180) / Math.PI + 360) % 360;
}

export function formatCompassSector(deg) {
  if (!Number.isFinite(deg)) return "Calm";
  const sectors = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
  const idx = Math.round(deg / 22.5) % 16;
  return sectors[idx];
}

export const CLIMATE_LAYERS = [
  {
    key: "t2m",
    channelIndex: 0,
    name: "2m Air Temperature",
    shortName: "Temperature",
    unit: "°C",
    backendVar: "t2m",
    backendUnit: "K",
    scaleType: "thermal",
    symmetricZero: false,
    digits: 1,
    diffDigits: 2,
    description: "Near-surface 2m air temperature converted from backend Kelvin (t2m − 273.15).",
  },
  {
    key: "tp",
    channelIndex: 1,
    name: "Total Precipitation",
    shortName: "Rainfall",
    unit: "mm/day",
    backendVar: "tp",
    backendUnit: "mm/day",
    scaleType: "precip",
    symmetricZero: false,
    digits: 1,
    diffDigits: 2,
    description: "Accumulated 24-hour surface precipitation across each 1° × 1° grid cell.",
  },
  {
    key: "u10",
    channelIndex: 2,
    name: "Zonal Wind (U)",
    shortName: "Zonal Wind",
    unit: "m/s",
    backendVar: "u10",
    backendUnit: "m/s",
    scaleType: "wind",
    symmetricZero: true,
    digits: 1,
    diffDigits: 2,
    description: "10m eastward wind component (+ Eastward / − Westward) with directional flow vectors.",
  },
  {
    key: "v10",
    channelIndex: 3,
    name: "Meridional Wind (V)",
    shortName: "Meridional Wind",
    unit: "m/s",
    backendVar: "v10",
    backendUnit: "m/s",
    scaleType: "wind",
    symmetricZero: true,
    digits: 1,
    diffDigits: 2,
    description: "10m northward wind component (+ Northward / − Southward) with directional flow vectors.",
  },
  {
    key: "msl",
    channelIndex: 4,
    name: "Mean Sea-Level Pressure",
    shortName: "Pressure",
    unit: "hPa",
    backendVar: "msl",
    backendUnit: "Pa",
    scaleType: "pressure",
    symmetricZero: false,
    digits: 1,
    diffDigits: 2,
    description: "Atmospheric sea-level pressure converted from backend Pascals (msl / 100) with isobar contours.",
  },
  {
    key: "tcwv",
    channelIndex: 5,
    name: "Total Column Water Vapour",
    shortName: "Water Vapour",
    unit: "kg/m²",
    backendVar: "tcwv",
    backendUnit: "kg/m²",
    scaleType: "moisture",
    symmetricZero: false,
    digits: 1,
    diffDigits: 2,
    description: "Vertically integrated atmospheric precipitable water column.",
  },
];

export function getClimateLayer(key) {
  return CLIMATE_LAYERS.find((l) => l.key === key) || CLIMATE_LAYERS[0];
}

/**
 * Extract a 2D [32, 36] scalar display grid from a single [6, 32, 36] frame
 * in user-facing scientific units (°C, mm/day, m/s, hPa, kg/m²).
 */
export function extractLayerGrid2d(stepFrame, layerKey) {
  if (!stepFrame) return null;
  if (layerKey === "t2m") {
    return stepFrame[0].map((row) => row.map((v) => v - 273.15));
  }
  if (layerKey === "tp") {
    return stepFrame[1];
  }
  if (layerKey === "u10") {
    return stepFrame[2];
  }
  if (layerKey === "v10") {
    return stepFrame[3];
  }
  if (layerKey === "wind") {
    const u = stepFrame[2];
    const v = stepFrame[3];
    return u.map((uRow, i) => uRow.map((uVal, j) => Math.hypot(uVal, v[i][j])));
  }
  if (layerKey === "msl") {
    return stepFrame[4].map((row) => row.map((v) => v / 100.0));
  }
  if (layerKey === "tcwv") {
    return stepFrame[5];
  }
  return stepFrame[0].map((row) => row.map((v) => v - 273.15));
}

/**
 * Extract a 2D [32, 36] difference grid (Multiverse - Prime) for a given climate layer.
 */
export function extractLayerDiff2d(primeFrame, multiverseFrame, layerKey) {
  const prime2d = extractLayerGrid2d(primeFrame, layerKey);
  const multi2d = extractLayerGrid2d(multiverseFrame, layerKey);
  if (!prime2d || !multi2d) return null;
  return multi2d.map((row, i) => row.map((val, j) => val - prime2d[i][j]));
}

/**
 * Compute mean inside a named shock domain box (warm_ocean or monsoon_stall) on a 2D grid.
 */
export function computeBoxMean(grid2d, boxId) {
  const box = SHOCK_BOXES[boxId];
  if (!grid2d || !box) return null;
  let sum = 0;
  let count = 0;
  for (let i = 0; i < GRID.NLAT; i += 1) {
    const lat = LAT_COORDS[i];
    if (lat < box.latMin || lat > box.latMax) continue;
    for (let j = 0; j < GRID.NLON; j += 1) {
      const lon = LON_COORDS[j];
      if (lon < box.lonMin || lon > box.lonMax) continue;
      const v = grid2d[i][j];
      if (Number.isFinite(v)) {
        sum += v;
        count += 1;
      }
    }
  }
  return count > 0 ? sum / count : null;
}

/**
 * Compute strictly quantitative rainfall threshold indicators directly from stepFrame[1] (tp).
 */
export function computeRainfallIndicators(stepFrame, indiaMask) {
  if (!stepFrame) return null;
  const tp = stepFrame[1];
  let wetCells = 0;
  let heavyCells = 0;
  let intenseCells = 0;
  let indiaHeavyCells = 0;
  let indiaSum = 0;
  let indiaCount = 0;
  let maxVal = -Infinity;
  let maxLat = LAT_COORDS[0];
  let maxLon = LON_COORDS[0];

  for (let i = 0; i < GRID.NLAT; i += 1) {
    for (let j = 0; j < GRID.NLON; j += 1) {
      const v = tp[i][j];
      if (!Number.isFinite(v)) continue;
      if (v >= 1.0) wetCells += 1;
      if (v >= 10.0) heavyCells += 1;
      if (v >= 30.0) intenseCells += 1;
      if (indiaMask?.[i]?.[j]) {
        indiaSum += v;
        indiaCount += 1;
        if (v >= 10.0) indiaHeavyCells += 1;
      }
      if (v > maxVal) {
        maxVal = v;
        maxLat = LAT_COORDS[i];
        maxLon = LON_COORDS[j];
      }
    }
  }

  return {
    wetCells,
    heavyCells,
    intenseCells,
    indiaHeavyCells,
    indiaMean: indiaCount > 0 ? indiaSum / indiaCount : 0,
    maxVal,
    maxLat,
    maxLon,
  };
}

/**
 * Build day-by-day summary series across a rollout for Temperature (°C), Rainfall (mm/day), and Wind (m/s).
 */
export function buildRolloutTrendSeries(rollout) {
  if (!Array.isArray(rollout) || rollout.length === 0) return [];
  return rollout.map((stepFrame, idx) => {
    const t2mC = extractLayerGrid2d(stepFrame, "t2m");
    const tp = extractLayerGrid2d(stepFrame, "tp");
    const wind = extractLayerGrid2d(stepFrame, "wind");
    const tStats = computeFieldStats(t2mC);
    const rStats = computeFieldStats(tp);
    const wStats = computeFieldStats(wind);
    return {
      day: `D${idx + 1}`,
      lead: idx + 1,
      tempMean: Number(tStats.mean.toFixed(2)),
      tempMin: Number(tStats.min.toFixed(2)),
      tempMax: Number(tStats.max.toFixed(2)),
      rainMean: Number(rStats.mean.toFixed(2)),
      rainMax: Number(rStats.max.toFixed(2)),
      windMean: Number(wStats.mean.toFixed(2)),
      windMax: Number(wStats.max.toFixed(2)),
    };
  });
}
