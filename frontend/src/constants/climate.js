export const GRID = {
  T_IN: 3,
  NC: 6,
  NLAT: 32,
  NLON: 36,
  LAT_MIN: 6.5,
  LAT_MAX: 37.5,
  LON_MIN: 65.5,
  LON_MAX: 100.5,
};

export const LAT_COORDS = Array.from({ length: GRID.NLAT }, (_, i) => GRID.LAT_MIN + i);
export const LON_COORDS = Array.from({ length: GRID.NLON }, (_, j) => GRID.LON_MIN + j);

export const CHANNELS = [
  {
    index: 0,
    key: "t2m",
    name: "2m Temperature",
    shortName: "Temperature",
    unit: "K",
    altUnitNote: "298.15 K = 25°C",
    scaleType: "thermal",
    digits: 2,
    description: "Near-surface 2-metre air temperature in Kelvin.",
  },
  {
    index: 1,
    key: "tp",
    name: "Total Precipitation",
    shortName: "Rainfall",
    unit: "mm/day",
    altUnitNote: ">= 0.0 mm/day",
    scaleType: "precip",
    digits: 2,
    description: "Accumulated 24-hour surface rainfall across each 1° grid cell.",
  },
  {
    index: 2,
    key: "u10",
    name: "10m Zonal Wind (U)",
    shortName: "U-Wind (Eastward)",
    unit: "m/s",
    altUnitNote: "+ Eastward / - Westward",
    scaleType: "wind",
    digits: 2,
    description: "10-metre eastward wind component; positive values represent westerly flow.",
  },
  {
    index: 3,
    key: "v10",
    name: "10m Meridional Wind (V)",
    shortName: "V-Wind (Northward)",
    unit: "m/s",
    altUnitNote: "+ Northward / - Southward",
    scaleType: "wind",
    digits: 2,
    description: "10-metre northward wind component across the monsoon basin.",
  },
  {
    index: 4,
    key: "msl",
    name: "Mean Sea-Level Pressure",
    shortName: "Pressure (MSL)",
    unit: "Pa",
    altUnitNote: "101,325 Pa = 1013.25 hPa",
    scaleType: "pressure",
    digits: 1,
    description: "Atmospheric pressure reduced to mean sea level in Pascals.",
  },
  {
    index: 5,
    key: "tcwv",
    name: "Total Column Water Vapour",
    shortName: "Water Vapour",
    unit: "kg/m²",
    altUnitNote: ">= 0.0 kg/m²",
    scaleType: "moisture",
    digits: 2,
    description: "Vertically integrated atmospheric precipitable water column.",
  },
];

export const FORECAST_PRESET_DAYS = [1, 3, 5, 7, 10, 14];

export const SHOCK_BOXES = {
  warm_ocean: {
    id: "warm_ocean",
    label: "Bay of Bengal Shock Domain",
    latMin: 8.0,
    latMax: 20.0,
    lonMin: 82.0,
    lonMax: 94.0,
  },
  monsoon_stall: {
    id: "monsoon_stall",
    label: "Arabian Sea Shock Domain",
    latMin: 8.0,
    latMax: 20.0,
    lonMin: 65.0,
    lonMax: 75.0,
  },
};

export const REAL_SAMPLE_FILES = [
  {
    id: "sw_monsoon",
    title: "SW Monsoon Active Day (Jul 13–15, 2020)",
    subtitle: "Authentic 3-day ERA5 held-out validation sample (2020-07-15)",
    path: "/samples/era5_val_sw_monsoon.json",
  },
  {
    id: "post_monsoon",
    title: "Post-Monsoon Transition (Oct 13–15, 2020)",
    subtitle: "Authentic 3-day ERA5 held-out validation sample (2020-10-15)",
    path: "/samples/era5_val_post_monsoon.json",
  },
];
