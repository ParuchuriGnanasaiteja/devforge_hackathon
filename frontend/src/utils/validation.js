import { GRID } from "../constants/climate.js";

function isStrictNumber(val) {
  return typeof val === "number" && Number.isFinite(val);
}

export function doyToSinCos(doy) {
  const angle = (2 * Math.PI * Number(doy)) / 365.0;
  return [Math.sin(angle), Math.cos(angle)];
}

export function validateClimateInput(parsed) {
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return {
      ok: false,
      error:
        "JSON must be an object containing `init_states` with shape (3, 6, 32, 36) and `doy_sincos` with shape (2).",
    };
  }

  const states = parsed.init_states;
  if (!Array.isArray(states) || states.length !== GRID.T_IN) {
    return {
      ok: false,
      error: `Invalid init_states rank/time length: expected ${GRID.T_IN} consecutive days, got ${
        Array.isArray(states) ? states.length : typeof states
      }.`,
    };
  }

  let tpMin = Infinity;
  let t2mMin = Infinity;
  let t2mMax = -Infinity;
  let tcwvMin = Infinity;

  for (let t = 0; t < GRID.T_IN; t += 1) {
    const dayArr = states[t];
    if (!Array.isArray(dayArr) || dayArr.length !== GRID.NC) {
      return {
        ok: false,
        error: `Day index ${t} must contain ${GRID.NC} channels [t2m, tp, u10, v10, msl, tcwv], got ${
          Array.isArray(dayArr) ? dayArr.length : typeof dayArr
        }.`,
      };
    }
    for (let c = 0; c < GRID.NC; c += 1) {
      const chArr = dayArr[c];
      if (!Array.isArray(chArr) || chArr.length !== GRID.NLAT) {
        return {
          ok: false,
          error: `Day ${t}, channel ${c} must have ${GRID.NLAT} latitude rows, got ${
            Array.isArray(chArr) ? chArr.length : typeof chArr
          }.`,
        };
      }
      for (let i = 0; i < GRID.NLAT; i += 1) {
        const row = chArr[i];
        if (!Array.isArray(row) || row.length !== GRID.NLON) {
          return {
            ok: false,
            error: `Day ${t}, channel ${c}, row ${i} must have ${GRID.NLON} longitude columns, got ${
              Array.isArray(row) ? row.length : typeof row
            }.`,
          };
        }
        for (let j = 0; j < GRID.NLON; j += 1) {
          const v = row[j];
          if (!isStrictNumber(v)) {
            return {
              ok: false,
              error: `Non-numeric or non-finite value at [day=${t}, ch=${c}, lat=${i}, lon=${j}]. Booleans, strings, NaN and Inf are rejected.`,
            };
          }
          if (c === 0) {
            if (v < t2mMin) t2mMin = v;
            if (v > t2mMax) t2mMax = v;
          } else if (c === 1 && v < tpMin) {
            tpMin = v;
          } else if (c === 5 && v < tcwvMin) {
            tcwvMin = v;
          }
        }
      }
    }
  }

  const doy = parsed.doy_sincos;
  if (!Array.isArray(doy) || doy.length !== 2 || !isStrictNumber(doy[0]) || !isStrictNumber(doy[1])) {
    return {
      ok: false,
      error: "Field `doy_sincos` must contain exactly 2 finite numbers [sin(2*pi*doy/365), cos(2*pi*doy/365)].",
    };
  }

  const normMag = Math.hypot(doy[0], doy[1]);
  if (normMag < 0.9 || normMag > 1.1) {
    return {
      ok: false,
      error: `Field \`doy_sincos\` vector norm (${normMag.toFixed(3)}) must be approximately unit length (~1.0).`,
    };
  }

  if (tpMin < -1e-6) {
    return {
      ok: false,
      error: `Physical constraint error: total precipitation (tp) contains negative value ${tpMin.toFixed(4)} mm/day.`,
    };
  }
  if (tcwvMin < -1e-6) {
    return {
      ok: false,
      error: `Physical constraint error: total column water vapour (tcwv) contains negative value ${tcwvMin.toFixed(4)} kg/m².`,
    };
  }
  if (t2mMin < 200 || t2mMax > 350) {
    return {
      ok: false,
      error: `Physical unit warning: 2m temperature (t2m) values [${t2mMin.toFixed(1)}, ${t2mMax.toFixed(1)}] look outside expected Kelvin bounds (ensure units are Kelvin, not Celsius).`,
    };
  }

  return {
    ok: true,
    value: {
      init_states: states,
      doy_sincos: [doy[0], doy[1]],
      metadata: parsed.metadata && typeof parsed.metadata === "object" ? parsed.metadata : null,
      diagnostics: { t2mMin, t2mMax, tpMin, tcwvMin },
    },
  };
}

export function encodeInitStatesB64(initStates) {
  const total = GRID.T_IN * GRID.NC * GRID.NLAT * GRID.NLON;
  const f32 = new Float32Array(total);
  let k = 0;
  for (let t = 0; t < GRID.T_IN; t += 1) {
    for (let c = 0; c < GRID.NC; c += 1) {
      for (let i = 0; i < GRID.NLAT; i += 1) {
        for (let j = 0; j < GRID.NLON; j += 1) {
          f32[k++] = initStates[t][c][i][j];
        }
      }
    }
  }
  const bytes = new Uint8Array(f32.buffer);
  let bin = "";
  const chunk = 0x8000;
  for (let off = 0; off < bytes.length; off += chunk) {
    bin += String.fromCharCode(...bytes.subarray(off, off + chunk));
  }
  return { b64: btoa(bin), shape: [GRID.T_IN, GRID.NC, GRID.NLAT, GRID.NLON] };
}

export function encodePerturbationB64(perturbation) {
  const total = GRID.NC * GRID.NLAT * GRID.NLON;
  const f32 = new Float32Array(total);
  let k = 0;
  for (let c = 0; c < GRID.NC; c += 1) {
    for (let i = 0; i < GRID.NLAT; i += 1) {
      for (let j = 0; j < GRID.NLON; j += 1) {
        f32[k++] = perturbation[c][i][j];
      }
    }
  }
  const bytes = new Uint8Array(f32.buffer);
  let bin = "";
  const chunk = 0x8000;
  for (let off = 0; off < bytes.length; off += chunk) {
    bin += String.fromCharCode(...bytes.subarray(off, off + chunk));
  }
  return { b64: btoa(bin), shape: [GRID.NC, GRID.NLAT, GRID.NLON] };
}

export function computeFieldStats(grid2d) {
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let count = 0;
  for (let i = 0; i < grid2d.length; i += 1) {
    const row = grid2d[i];
    for (let j = 0; j < row.length; j += 1) {
      const v = row[j];
      if (!Number.isFinite(v)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
      sum += v;
      count += 1;
    }
  }
  const mean = count > 0 ? sum / count : 0;
  return { min, max, mean, count };
}

export function computeDiffStats(base2d, shock2d) {
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let absMax = 0;
  let sqSum = 0;
  let count = 0;
  const diff2d = [];

  for (let i = 0; i < base2d.length; i += 1) {
    const rDiff = [];
    for (let j = 0; j < base2d[i].length; j += 1) {
      const d = shock2d[i][j] - base2d[i][j];
      rDiff.push(d);
      if (d < min) min = d;
      if (d > max) max = d;
      const ad = Math.abs(d);
      if (ad > absMax) absMax = ad;
      sum += d;
      sqSum += d * d;
      count += 1;
    }
    diff2d.push(rDiff);
  }
  const mean = count > 0 ? sum / count : 0;
  const rmseDiff = count > 0 ? Math.sqrt(sqSum / count) : 0;
  return { diff2d, min, max, mean, absMax, rmseDiff };
}
