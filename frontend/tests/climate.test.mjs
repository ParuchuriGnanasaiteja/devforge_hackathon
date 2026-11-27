import assert from "node:assert/strict";
import test from "node:test";
import { GRID, LAT_COORDS, LON_COORDS } from "../src/constants/climate.js";
import {
  CLIMATE_LAYERS,
  computeWindFromDegrees,
  extractLayerDiff2d,
  extractLayerGrid2d,
  kelvinToCelsius,
  pascalsToHpa,
} from "../src/utils/climateLayers.js";
import { buildShockPerturbation } from "../src/utils/shocks.js";
import { doyToSinCos, validateClimateInput } from "../src/utils/validation.js";

function makeSyntheticPhysicalFrame() {
  return Array.from({ length: GRID.NC }, (_, c) =>
    Array.from({ length: GRID.NLAT }, (__, i) =>
      Array.from({ length: GRID.NLON }, (___, j) => {
        if (c === 0) return 298.15 + i * 0.1; // t2m K
        if (c === 1) return 2.5 + j * 0.05; // tp mm/day
        if (c === 2) return 4.0; // u10 m/s
        if (c === 3) return 4.0; // v10 m/s
        if (c === 4) return 101325.0; // msl Pa
        return 42.0; // tcwv kg/m^2
      })
    )
  );
}

test("climate layers include all six backend variables with correct unit conversions", () => {
  assert.deepEqual(
    CLIMATE_LAYERS.map((l) => l.key),
    ["t2m", "tp", "u10", "v10", "msl", "tcwv"]
  );
  assert.ok(Math.abs(kelvinToCelsius(298.15) - 25.0) < 1e-6);
  assert.ok(Math.abs(pascalsToHpa(101325.0) - 1013.25) < 1e-6);

  const frame = makeSyntheticPhysicalFrame();
  const tC = extractLayerGrid2d(frame, "t2m");
  const mslHpa = extractLayerGrid2d(frame, "msl");
  const u10 = extractLayerGrid2d(frame, "u10");
  const v10 = extractLayerGrid2d(frame, "v10");

  assert.ok(Math.abs(tC[0][0] - 25.0) < 1e-5);
  assert.ok(Math.abs(mslHpa[0][0] - 1013.25) < 1e-5);
  assert.equal(u10[0][0], 4.0);
  assert.equal(v10[0][0], 4.0);

  // SW wind (blowing toward NE: u>0, v>0) comes FROM 225 deg
  const deg = computeWindFromDegrees(4.0, 4.0);
  assert.ok(Math.abs(deg - 225.0) < 1e-5);
});

test("coordinate ordering covers 6.5..37.5N south-to-north and 65.5..100.5E west-to-east", () => {
  assert.equal(LAT_COORDS.length, 32);
  assert.equal(LON_COORDS.length, 36);
  assert.equal(LAT_COORDS[0], 6.5);
  assert.equal(LAT_COORDS[31], 37.5);
  assert.equal(LON_COORDS[0], 65.5);
  assert.equal(LON_COORDS[35], 100.5);
});

test("validateClimateInput enforces shape (3, 6, 32, 36), finiteness, and physical units", () => {
  const frame = makeSyntheticPhysicalFrame();
  const validPayload = {
    init_states: [frame, frame, frame],
    doy_sincos: doyToSinCos(196),
  };
  assert.equal(validateClimateInput(validPayload).ok, true);

  // Reject wrong day count
  assert.equal(
    validateClimateInput({ init_states: [frame, frame], doy_sincos: doyToSinCos(196) }).ok,
    false
  );

  // Reject Celsius instead of Kelvin
  const celsiusFrame = makeSyntheticPhysicalFrame();
  celsiusFrame[0][0][0] = 28.0;
  assert.equal(
    validateClimateInput({
      init_states: [celsiusFrame, frame, frame],
      doy_sincos: doyToSinCos(196),
    }).ok,
    false
  );

  // Reject negative precipitation
  const negTpFrame = makeSyntheticPhysicalFrame();
  negTpFrame[1][0][0] = -1.5;
  assert.equal(
    validateClimateInput({
      init_states: [negTpFrame, frame, frame],
      doy_sincos: doyToSinCos(196),
    }).ok,
    false
  );
});

test("shock perturbation builders match exact backend make_shock bounds and zero-shock parity", () => {
  const lastState = makeSyntheticPhysicalFrame();

  const warm = buildShockPerturbation("warm_ocean", lastState);
  assert.equal(warm.perturbation.length, 6);
  assert.equal(warm.perturbation[0].length, 32);
  assert.equal(warm.perturbation[0][0].length, 36);
  assert.ok(warm.affectedCells > 0);
  // Check Bay of Bengal cell (14.5N => i=8, 88.5E => j=23)
  assert.equal(warm.perturbation[0][8][23], 3.0);
  assert.ok(Math.abs(warm.perturbation[5][8][23] - 0.15 * 42.0) < 1e-6);

  const stall = buildShockPerturbation("monsoon_stall", lastState);
  assert.ok(stall.affectedCells > 0);
  // Check Arabian Sea cell (14.5N => i=8, 70.5E => j=5)
  assert.ok(Math.abs(stall.perturbation[2][8][5] - -0.4 * 4.0) < 1e-6);
  assert.ok(Math.abs(stall.perturbation[3][8][5] - -0.4 * 4.0) < 1e-6);

  const zero = buildShockPerturbation("null", lastState);
  assert.equal(zero.affectedCells, 0);
  assert.equal(zero.perturbation[0][8][23], 0.0);

  // Difference helper Multiverse - Prime
  const diff = extractLayerDiff2d(lastState, lastState, "t2m");
  assert.equal(diff[0][0], 0);
});
