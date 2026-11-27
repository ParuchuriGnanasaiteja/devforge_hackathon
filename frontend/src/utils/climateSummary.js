import { GRID, LAT_COORDS, LON_COORDS } from "../constants/climate";
import {
  computeWindFromDegrees,
  extractLayerGrid2d,
  formatCompassSector,
} from "./climateLayers";
import { getIndiaCellMask } from "./indiaGeo";
import { computeFieldStats } from "./validation";

function findGridPeak(grid2d) {
  let maxVal = -Infinity;
  let maxI = 0;
  let maxJ = 0;
  let minVal = Infinity;
  let minI = 0;
  let minJ = 0;
  for (let i = 0; i < GRID.NLAT; i += 1) {
    for (let j = 0; j < GRID.NLON; j += 1) {
      const v = grid2d[i][j];
      if (!Number.isFinite(v)) continue;
      if (v > maxVal) {
        maxVal = v;
        maxI = i;
        maxJ = j;
      }
      if (v < minVal) {
        minVal = v;
        minI = i;
        minJ = j;
      }
    }
  }
  return {
    maxVal,
    maxLat: LAT_COORDS[maxI],
    maxLon: LON_COORDS[maxJ],
    minVal,
    minLat: LAT_COORDS[minI],
    minLon: LON_COORDS[minJ],
  };
}

function computeIndiaMean(grid2d, indiaMask) {
  let sum = 0;
  let count = 0;
  for (let i = 0; i < GRID.NLAT; i += 1) {
    for (let j = 0; j < GRID.NLON; j += 1) {
      if (!indiaMask[i][j]) continue;
      const v = grid2d[i][j];
      if (Number.isFinite(v)) {
        sum += v;
        count += 1;
      }
    }
  }
  return count > 0 ? sum / count : 0;
}

/**
 * Derive quantitative, strictly data-backed meteorological interpretation bullets
 * directly from a single [6, 32, 36] model frame.
 */
export function buildClimateInterpretation(stepFrame) {
  if (!stepFrame) return [];
  const indiaMask = getIndiaCellMask();

  const tempC = extractLayerGrid2d(stepFrame, "t2m");
  const rain = extractLayerGrid2d(stepFrame, "tp");
  const windSpd = extractLayerGrid2d(stepFrame, "wind");
  const u10 = stepFrame[2];
  const v10 = stepFrame[3];
  const mslHpa = extractLayerGrid2d(stepFrame, "msl");
  const tcwv = stepFrame[5];

  const tStats = computeFieldStats(tempC);
  const tIndia = computeIndiaMean(tempC, indiaMask);
  const tPeak = findGridPeak(tempC);

  const rStats = computeFieldStats(rain);
  const rIndia = computeIndiaMean(rain, indiaMask);
  const rPeak = findGridPeak(rain);
  let activeRainCells = 0;
  let heavyRainCells = 0;
  for (let i = 0; i < GRID.NLAT; i += 1) {
    for (let j = 0; j < GRID.NLON; j += 1) {
      const v = rain[i][j];
      if (v >= 1.0) activeRainCells += 1;
      if (v >= 10.0) heavyRainCells += 1;
    }
  }

  const wStats = computeFieldStats(windSpd);
  const wPeak = findGridPeak(windSpd);
  const uMean = computeFieldStats(u10).mean;
  const vMean = computeFieldStats(v10).mean;
  const fromDeg = computeWindFromDegrees(uMean, vMean);
  const sector = formatCompassSector(fromDeg);

  const pStats = computeFieldStats(mslHpa);
  const pPeak = findGridPeak(mslHpa);

  const qStats = computeFieldStats(tcwv);
  const qIndia = computeIndiaMean(tcwv, indiaMask);
  const qPeak = findGridPeak(tcwv);

  return [
    {
      key: "t2m",
      title: "Temperature Distribution",
      metric: `${tStats.mean.toFixed(1)} °C mean`,
      detail: `India avg ${tIndia.toFixed(1)} °C; full grid spans ${tStats.min.toFixed(1)} °C (${tPeak.minLat.toFixed(1)}°N, ${tPeak.minLon.toFixed(1)}°E) to ${tStats.max.toFixed(1)} °C (${tPeak.maxLat.toFixed(1)}°N, ${tPeak.maxLon.toFixed(1)}°E).`,
    },
    {
      key: "tp",
      title: "Rainfall Distribution",
      metric: `${rStats.max.toFixed(1)} mm/day peak`,
      detail: `India avg ${rIndia.toFixed(2)} mm/day (domain ${rStats.mean.toFixed(2)} mm/day). ${activeRainCells} cells ≥ 1 mm/day and ${heavyRainCells} cells ≥ 10 mm/day; max at ${rPeak.maxLat.toFixed(1)}°N, ${rPeak.maxLon.toFixed(1)}°E.`,
    },
    {
      key: "wind",
      title: "Wind Patterns (10m)",
      metric: `${wStats.mean.toFixed(1)} m/s mean`,
      detail: `Mean flow from ${
        fromDeg !== null ? `${Math.round(fromDeg)}° (${sector})` : "Calm"
      } (u10=${uMean.toFixed(2)}, v10=${vMean.toFixed(2)} m/s). Peak ${wStats.max.toFixed(1)} m/s at ${wPeak.maxLat.toFixed(1)}°N, ${wPeak.maxLon.toFixed(1)}°E.`,
    },
    {
      key: "msl",
      title: "Atmospheric Pressure",
      metric: `${pStats.mean.toFixed(1)} hPa mean`,
      detail: `Surface pressure spans ${pStats.min.toFixed(1)}–${pStats.max.toFixed(1)} hPa (${Math.round(pStats.min * 100)}–${Math.round(pStats.max * 100)} Pa); lowest trough at ${pPeak.minLat.toFixed(1)}°N, ${pPeak.minLon.toFixed(1)}°E.`,
    },
    {
      key: "tcwv",
      title: "Atmospheric Moisture",
      metric: `${qStats.mean.toFixed(1)} kg/m² mean`,
      detail: `India avg ${qIndia.toFixed(1)} kg/m²; range ${qStats.min.toFixed(1)}–${qStats.max.toFixed(1)} kg/m² with max at ${qPeak.maxLat.toFixed(1)}°N, ${qPeak.maxLon.toFixed(1)}°E.`,
    },
  ];
}
