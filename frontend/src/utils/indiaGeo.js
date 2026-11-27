import { indiaOutline, meta as indiaBoundaryMeta, states as indiaStatesGeo } from "vardhan-maps/data";
import { GRID, LAT_COORDS, LON_COORDS } from "../constants/climate";
import gridLandMask from "../data/gridLandMask.json";
import surroundingCountriesGeo from "../data/surroundingCountries.json";

export const MODEL_DOMAIN_BOUNDS = [
  [GRID.LAT_MIN - 0.5, GRID.LON_MIN - 0.5], // [6.0°N, 65.0°E]
  [GRID.LAT_MAX + 0.5, GRID.LON_MAX + 0.5], // [38.0°N, 101.0°E]
];

export const INDIA_FOCUS_BOUNDS = [
  [6.5, 67.5],
  [37.2, 97.5],
];

export const INDIA_CENTER = [22.0, 82.5];

export const MAP_DATA_ATTRIBUTION = {
  osmText: "© OpenStreetMap contributors",
  osmUrl: "https://www.openstreetmap.org/copyright",
  naturalEarthText: "Natural Earth",
  meta: indiaBoundaryMeta,
  disclaimer:
    "State and national boundaries use locally bundled vardhan-maps (OpenStreetMap ODbL 1.0, GoI depiction overrides) and Natural Earth country outlines for offline geographic context. Not a survey-grade boundary.",
};

export { indiaOutline, indiaStatesGeo, surroundingCountriesGeo };

function pointInRing(lon, lat, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];
    const intersects =
      (yi > lat) !== (yj > lat) &&
      lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi;
    if (intersects) inside = !inside;
  }
  return inside;
}

function pointInGeometry(lon, lat, geometry) {
  if (!geometry) return false;
  const polys = geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates;
  for (let p = 0; p < polys.length; p += 1) {
    const poly = polys[p];
    if (pointInRing(lon, lat, poly[0])) {
      let inHole = false;
      for (let h = 1; h < poly.length; h += 1) {
        if (pointInRing(lon, lat, poly[h])) {
          inHole = true;
          break;
        }
      }
      if (!inHole) return true;
    }
  }
  return false;
}

let cachedIndiaMask = null;

/**
 * Returns a [32][36] boolean mask indicating whether each grid cell center
 * (LAT_COORDS[i], LON_COORDS[j]) lies within India's national outline.
 */
export function getIndiaCellMask() {
  if (cachedIndiaMask) return cachedIndiaMask;
  cachedIndiaMask = LAT_COORDS.map((lat) =>
    LON_COORDS.map((lon) => pointInGeometry(lon, lat, indiaOutline.geometry))
  );
  return cachedIndiaMask;
}

/**
 * Convert geographic coordinates (lat, lon) into exact backend model indices (i, j),
 * or null if outside [6.0°N..38.0°N, 65.0°E..101.0°E].
 */
export function latLonToGridIndices(lat, lon) {
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  if (
    lat < GRID.LAT_MIN - 0.5 ||
    lat > GRID.LAT_MAX + 0.5 ||
    lon < GRID.LON_MIN - 0.5 ||
    lon > GRID.LON_MAX + 0.5
  ) {
    return null;
  }
  const i = Math.max(0, Math.min(GRID.NLAT - 1, Math.floor(lat - (GRID.LAT_MIN - 0.5))));
  const j = Math.max(0, Math.min(GRID.NLON - 1, Math.floor(lon - (GRID.LON_MIN - 0.5))));
  return { i, j };
}

/**
 * Return geographic metadata for grid cell [i, j].
 */
export function getCellGeography(i, j) {
  const lat = LAT_COORDS[i];
  const lon = LON_COORDS[j];
  const mask = getIndiaCellMask();
  const isIndiaTerritory = Boolean(mask[i]?.[j]);
  const landFraction = gridLandMask.land_sea_mask[i]?.[j] ?? 0;
  const orographyM = gridLandMask.orography_m[i]?.[j] ?? 0;
  return {
    i,
    j,
    lat,
    lon,
    bounds: [
      [lat - 0.5, lon - 0.5],
      [lat + 0.5, lon + 0.5],
    ],
    isIndiaTerritory,
    isLand: landFraction >= 0.5,
    landFraction,
    orographyM,
  };
}
