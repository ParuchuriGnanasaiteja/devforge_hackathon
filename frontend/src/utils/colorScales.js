function lerp(a, b, t) {
  return a + (b - a) * t;
}

function interpolateStops(stops, t) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0.5));
  const scaled = clamped * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - idx;
  const c0 = stops[idx];
  const c1 = stops[idx + 1];
  return [
    Math.round(lerp(c0[0], c1[0], f)),
    Math.round(lerp(c0[1], c1[1], f)),
    Math.round(lerp(c0[2], c1[2], f)),
  ];
}

const SCALES = {
  // Cool-to-warm meteorological thermal gradient (blue -> cyan -> teal -> gold -> crimson)
  thermal: [
    [18, 42, 108],
    [29, 98, 184],
    [20, 168, 186],
    [234, 179, 8],
    [249, 115, 22],
    [220, 38, 38],
  ],
  // Dry dark slate -> marine blue -> cyan -> emerald -> heavy rain gold/amber
  precip: [
    [10, 21, 42],
    [13, 66, 110],
    [6, 142, 178],
    [20, 184, 166],
    [163, 230, 53],
    [250, 204, 21],
  ],
  // Wind speed magnitude (calm navy -> cyan -> emerald -> warm gold -> coral)
  windSpeed: [
    [12, 26, 54],
    [14, 116, 144],
    [34, 211, 238],
    [52, 211, 153],
    [251, 191, 36],
  ],
  wind: [
    [59, 130, 246],
    [14, 116, 144],
    [15, 23, 42],
    [20, 184, 166],
    [251, 191, 36],
  ],
  // Pressure scale (deep low indigo -> mid slate -> bright cyan -> high pale ice)
  pressure: [
    [30, 41, 92],
    [17, 94, 138],
    [14, 165, 233],
    [125, 211, 252],
    [224, 242, 254],
  ],
  // Water vapour (dry dark charcoal-navy -> deep teal -> cyan -> vibrant aqua)
  moisture: [
    [13, 24, 45],
    [19, 78, 104],
    [8, 145, 178],
    [45, 212, 191],
    [167, 243, 208],
  ],
  // Diverging zero-centered difference scale (negative blue -> dark neutral -> positive warm red)
  diff: [
    [37, 99, 235],
    [56, 189, 248],
    [15, 23, 42],
    [251, 146, 60],
    [239, 68, 68],
  ],
};

export function valueToRgb(value, minVal, maxVal, scaleType = "thermal") {
  const stops = SCALES[scaleType] || SCALES.thermal;
  const span = maxVal - minVal;
  const t = span <= 1e-12 ? 0.5 : (value - minVal) / span;
  return interpolateStops(stops, t);
}

export function buildCssGradient(scaleType = "thermal") {
  const stops = SCALES[scaleType] || SCALES.thermal;
  const cssStops = stops.map((rgb, i) => {
    const pct = Math.round((i / (stops.length - 1)) * 100);
    return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]}) ${pct}%`;
  });
  return `linear-gradient(90deg, ${cssStops.join(", ")})`;
}

/**
 * Compute marching-squares contour line segments in geographic (lat, lon) coordinates
 * directly from a 2D [nLat, nLon] grid for atmospheric pressure isobars.
 */
export function computeContourSegments(grid2d, latCoords, lonCoords, numLevels = 6) {
  if (!grid2d || grid2d.length < 2 || grid2d[0].length < 2) return [];
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < grid2d.length; i += 1) {
    for (let j = 0; j < grid2d[i].length; j += 1) {
      const v = grid2d[i][j];
      if (!Number.isFinite(v)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  if (!Number.isFinite(min) || !Number.isFinite(max) || max - min < 1e-6) return [];

  const levels = [];
  for (let k = 1; k <= numLevels; k += 1) {
    levels.push(min + ((max - min) * k) / (numLevels + 1));
  }

  const interp = (a, b, va, vb, lvl) => {
    const denom = vb - va;
    if (Math.abs(denom) < 1e-12) return (a + b) * 0.5;
    const t = Math.max(0, Math.min(1, (lvl - va) / denom));
    return a + t * (b - a);
  };

  const results = [];
  for (let lIdx = 0; lIdx < levels.length; lIdx += 1) {
    const lvl = levels[lIdx];
    const segments = [];
    for (let i = 0; i < grid2d.length - 1; i += 1) {
      const lat0 = latCoords[i];
      const lat1 = latCoords[i + 1];
      for (let j = 0; j < grid2d[i].length - 1; j += 1) {
        const lon0 = lonCoords[j];
        const lon1 = lonCoords[j + 1];

        const vBL = grid2d[i][j];
        const vBR = grid2d[i][j + 1];
        const vTR = grid2d[i + 1][j + 1];
        const vTL = grid2d[i + 1][j];

        const pts = [];
        // Bottom edge (BL -> BR)
        if ((vBL >= lvl) !== (vBR >= lvl)) {
          pts.push([lat0, interp(lon0, lon1, vBL, vBR, lvl)]);
        }
        // Right edge (BR -> TR)
        if ((vBR >= lvl) !== (vTR >= lvl)) {
          pts.push([interp(lat0, lat1, vBR, vTR, lvl), lon1]);
        }
        // Top edge (TL -> TR)
        if ((vTL >= lvl) !== (vTR >= lvl)) {
          pts.push([lat1, interp(lon0, lon1, vTL, vTR, lvl)]);
        }
        // Left edge (BL -> TL)
        if ((vBL >= lvl) !== (vTL >= lvl)) {
          pts.push([interp(lat0, lat1, vBL, vTL, lvl), lon0]);
        }

        if (pts.length === 2) {
          segments.push([pts[0], pts[1]]);
        } else if (pts.length === 4) {
          segments.push([pts[0], pts[1]], [pts[2], pts[3]]);
        }
      }
    }
    results.push({ level: lvl, segments });
  }
  return results;
}
