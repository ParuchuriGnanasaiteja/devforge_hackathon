import React, { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import { AttributionControl, GeoJSON, MapContainer, Pane, useMap } from "react-leaflet";
import { Compass, Eye, Grid, Layers, Maximize2, Minus, Plus, Wind } from "lucide-react";
import { GRID, LAT_COORDS, LON_COORDS, SHOCK_BOXES } from "../constants/climate";
import {
  computeWindFromDegrees,
  formatCompassSector,
} from "../utils/climateLayers";
import { computeContourSegments, valueToRgb } from "../utils/colorScales";
import {
  INDIA_CENTER,
  INDIA_FOCUS_BOUNDS,
  MAP_DATA_ATTRIBUTION,
  MODEL_DOMAIN_BOUNDS,
  getCellGeography,
  getIndiaCellMask,
  indiaOutline,
  indiaStatesGeo,
  latLonToGridIndices,
  surroundingCountriesGeo,
} from "../utils/indiaGeo";
import { computeFieldStats } from "../utils/validation";
import ClimateLegend from "./ClimateLegend";

const DOMAIN_EDGE_LATS = Array.from({ length: GRID.NLAT + 1 }, (_, i) => GRID.LAT_MIN - 0.5 + i);
const DOMAIN_EDGE_LONS = Array.from({ length: GRID.NLON + 1 }, (_, j) => GRID.LON_MIN - 0.5 + j);

/**
 * Custom high-performance Leaflet Canvas layer drawing the 32 x 36 climate grid,
 * optional isobar contours, wind vector glyphs, shock domain frames, and cell highlight.
 */
function ClimateCanvasLayer({
  grid2d,
  u2d,
  v2d,
  scaleType,
  minVal,
  maxVal,
  opacity,
  showGridLines,
  showVectors,
  showContours,
  indiaOnlyFocus,
  highlightBoxId,
  hoverIndices,
  selectedCell,
}) {
  const map = useMap();
  const layerRef = useRef(null);
  const drawPropsRef = useRef({});
  const indiaMask = useMemo(() => getIndiaCellMask(), []);
  const contours = useMemo(() => {
    if (!showContours || !grid2d) return [];
    return computeContourSegments(grid2d, LAT_COORDS, LON_COORDS, 6);
  }, [showContours, grid2d]);

  drawPropsRef.current = {
    grid2d,
    u2d,
    v2d,
    scaleType,
    minVal,
    maxVal,
    opacity,
    showGridLines,
    showVectors,
    showContours,
    contours,
    indiaOnlyFocus,
    highlightBoxId,
    hoverIndices,
    selectedCell,
    indiaMask,
  };

  useEffect(() => {
    if (!map) return undefined;

    const CustomCanvasLayer = L.Layer.extend({
      onAdd(targetMap) {
        this._map = targetMap;
        const pane = targetMap.getPane("climate-canvas-pane") || targetMap.getPanes().overlayPane;
        this._canvas = L.DomUtil.create("canvas", "leaflet-layer monsoon-grid-canvas");
        this._canvas.style.pointerEvents = "none";
        pane.appendChild(this._canvas);
        targetMap.on("move zoomend viewreset resize", this._resetAndDraw, this);
        this._resetAndDraw();
      },
      onRemove(targetMap) {
        targetMap.off("move zoomend viewreset resize", this._resetAndDraw, this);
        if (this._canvas && this._canvas.parentNode) {
          this._canvas.parentNode.removeChild(this._canvas);
        }
        this._canvas = null;
        this._map = null;
      },
      _resetAndDraw() {
        if (!this._map || !this._canvas) return;
        const size = this._map.getSize();
        if (size.x <= 0 || size.y <= 0) return;

        const dpr = window.devicePixelRatio || 1;
        const targetW = Math.round(size.x * dpr);
        const targetH = Math.round(size.y * dpr);
        if (this._canvas.width !== targetW || this._canvas.height !== targetH) {
          this._canvas.width = targetW;
          this._canvas.height = targetH;
        }
        this._canvas.style.width = `${size.x}px`;
        this._canvas.style.height = `${size.y}px`;

        const topLeftLayerPt = this._map.containerPointToLayerPoint([0, 0]);
        L.DomUtil.setPosition(this._canvas, topLeftLayerPt);

        const ctx = this._canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, size.x, size.y);

        const props = drawPropsRef.current;
        const latYs = DOMAIN_EDGE_LATS.map((lat) => this._map.latLngToContainerPoint([lat, 65.0]).y);
        const lonXs = DOMAIN_EDGE_LONS.map((lon) => this._map.latLngToContainerPoint([6.0, lon]).x);

        // 1. Scalar 32 x 36 Heatmap (exact per-cell Mercator projection)
        if (props.grid2d) {
          for (let i = 0; i < GRID.NLAT; i += 1) {
            const yTop = latYs[i + 1];
            const yBot = latYs[i];
            const cellH = yBot - yTop;
            if (yBot < -4 || yTop > size.y + 4) continue;

            for (let j = 0; j < GRID.NLON; j += 1) {
              const xLeft = lonXs[j];
              const xRight = lonXs[j + 1];
              const cellW = xRight - xLeft;
              if (xRight < -4 || xLeft > size.x + 4) continue;

              const val = props.grid2d[i][j];
              if (!Number.isFinite(val)) continue;
              const [r, g, b] = valueToRgb(val, props.minVal, props.maxVal, props.scaleType);
              const inIndia = props.indiaMask[i]?.[j];
              const alpha = props.indiaOnlyFocus
                ? inIndia
                  ? props.opacity
                  : Math.max(0.14, props.opacity * 0.25)
                : props.opacity;
              ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha})`;
              ctx.fillRect(xLeft - 0.35, yTop - 0.35, cellW + 0.7, cellH + 0.7);
            }
          }
        }

        // 2. 32 x 36 Grid Lines & Model Domain Frame
        if (props.showGridLines || !props.grid2d) {
          ctx.save();
          ctx.strokeStyle = props.grid2d
            ? "rgba(148, 163, 184, 0.16)"
            : "rgba(56, 189, 248, 0.15)";
          ctx.lineWidth = props.grid2d ? 0.55 : 0.7;
          ctx.beginPath();
          for (let i = 0; i <= GRID.NLAT; i += 1) {
            const y = latYs[i];
            ctx.moveTo(lonXs[0], y);
            ctx.lineTo(lonXs[GRID.NLON], y);
          }
          for (let j = 0; j <= GRID.NLON; j += 1) {
            const x = lonXs[j];
            ctx.moveTo(x, latYs[GRID.NLAT]);
            ctx.lineTo(x, latYs[0]);
          }
          ctx.stroke();
          ctx.restore();
        }

        // Model Domain Outer Frame (6.0N..38.0N, 65.0E..101.0E)
        ctx.save();
        ctx.strokeStyle = "rgba(56, 189, 248, 0.5)";
        ctx.lineWidth = 1.2;
        ctx.setLineDash([5, 4]);
        ctx.strokeRect(
          lonXs[0],
          latYs[GRID.NLAT],
          lonXs[GRID.NLON] - lonXs[0],
          latYs[0] - latYs[GRID.NLAT]
        );
        ctx.restore();

        // Subtle Ocean Basin Geographic Labels (Arabian Sea & Bay of Bengal)
        ctx.save();
        ctx.font = "600 10px Inter, system-ui, sans-serif";
        ctx.fillStyle = "rgba(186, 230, 253, 0.58)";
        ctx.textAlign = "center";
        const arabPt = this._map.latLngToContainerPoint([14.5, 68.2]);
        const bobPt = this._map.latLngToContainerPoint([14.5, 88.8]);
        ctx.fillText("ARABIAN SEA", arabPt.x, arabPt.y);
        ctx.fillText("BAY OF BENGAL", bobPt.x, bobPt.y);
        ctx.restore();

        // 3. Optional Isobar Contours (Marching Squares on real grid)
        if (props.showContours && props.contours.length > 0) {
          ctx.save();
          ctx.strokeStyle = "rgba(224, 242, 254, 0.68)";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          for (let cIdx = 0; cIdx < props.contours.length; cIdx += 1) {
            const { segments } = props.contours[cIdx];
            for (let s = 0; s < segments.length; s += 1) {
              const [pA, pB] = segments[s];
              const ptA = this._map.latLngToContainerPoint(pA);
              const ptB = this._map.latLngToContainerPoint(pB);
              ctx.moveTo(ptA.x, ptA.y);
              ctx.lineTo(ptB.x, ptB.y);
            }
          }
          ctx.stroke();
          ctx.restore();
        }

        // 4. Optional Wind Vector Arrows (u10 eastward, v10 northward)
        if (props.showVectors && props.u2d && props.v2d) {
          const zoom = this._map.getZoom();
          const stride = zoom >= 6 ? 1 : 2;
          let maxSpd = 0;
          for (let i = 0; i < GRID.NLAT; i += stride) {
            for (let j = 0; j < GRID.NLON; j += stride) {
              const s = Math.hypot(props.u2d[i][j], props.v2d[i][j]);
              if (s > maxSpd) maxSpd = s;
            }
          }
          const scaleRef = Math.max(maxSpd, 1.0);
          const avgCellW = (lonXs[GRID.NLON] - lonXs[0]) / GRID.NLON;
          const maxLen = Math.min(28, Math.max(10, avgCellW * stride * 0.72));

          ctx.save();
          for (let i = stride === 1 ? 0 : 1; i < GRID.NLAT; i += stride) {
            const cy = (latYs[i] + latYs[i + 1]) * 0.5;
            for (let j = stride === 1 ? 0 : 1; j < GRID.NLON; j += stride) {
              const cx = (lonXs[j] + lonXs[j + 1]) * 0.5;
              if (cx < -20 || cx > size.x + 20 || cy < -20 || cy > size.y + 20) continue;
              const u = props.u2d[i][j];
              const v = props.v2d[i][j];
              const mag = Math.hypot(u, v);
              if (!Number.isFinite(mag) || mag < 0.15) continue;

              const len = 4 + (mag / scaleRef) * (maxLen - 4);
              const angle = Math.atan2(-v, u);
              const ex = cx + Math.cos(angle) * len;
              const ey = cy + Math.sin(angle) * len;
              const headLen = Math.min(6, Math.max(3.2, len * 0.32));

              // Contrast halo
              ctx.strokeStyle = "rgba(4, 11, 24, 0.65)";
              ctx.lineWidth = 2.4;
              ctx.beginPath();
              ctx.moveTo(cx, cy);
              ctx.lineTo(ex, ey);
              ctx.stroke();

              // Crisp foreground shaft & head
              ctx.strokeStyle = "rgba(248, 250, 252, 0.94)";
              ctx.fillStyle = "rgba(248, 250, 252, 0.94)";
              ctx.lineWidth = 1.25;
              ctx.beginPath();
              ctx.moveTo(cx, cy);
              ctx.lineTo(ex, ey);
              ctx.stroke();

              ctx.beginPath();
              ctx.moveTo(ex, ey);
              ctx.lineTo(
                ex - headLen * Math.cos(angle - 0.52),
                ey - headLen * Math.sin(angle - 0.52)
              );
              ctx.lineTo(
                ex - headLen * Math.cos(angle + 0.52),
                ey - headLen * Math.sin(angle + 0.52)
              );
              ctx.closePath();
              ctx.fill();
            }
          }
          ctx.restore();
        }

        // 5. Optional Shock Perturbation Domain Box
        if (props.highlightBoxId && SHOCK_BOXES[props.highlightBoxId]) {
          const box = SHOCK_BOXES[props.highlightBoxId];
          const latIndices = LAT_COORDS.map((l, idx) =>
            l >= box.latMin && l <= box.latMax ? idx : -1
          ).filter((idx) => idx >= 0);
          const lonIndices = LON_COORDS.map((l, idx) =>
            l >= box.lonMin && l <= box.lonMax ? idx : -1
          ).filter((idx) => idx >= 0);

          if (latIndices.length > 0 && lonIndices.length > 0) {
            const minI = Math.min(...latIndices);
            const maxI = Math.max(...latIndices);
            const minJ = Math.min(...lonIndices);
            const maxJ = Math.max(...lonIndices);
            const x = lonXs[minJ];
            const y = latYs[maxI + 1];
            const w = lonXs[maxJ + 1] - x;
            const h = latYs[minI] - y;

            ctx.save();
            ctx.strokeStyle = props.highlightBoxId === "warm_ocean" ? "#fbbf24" : "#22d3ee";
            ctx.fillStyle =
              props.highlightBoxId === "warm_ocean"
                ? "rgba(251, 191, 36, 0.08)"
                : "rgba(34, 211, 238, 0.08)";
            ctx.lineWidth = 2.2;
            ctx.setLineDash([6, 4]);
            ctx.fillRect(x, y, w, h);
            ctx.strokeRect(x, y, w, h);
            ctx.restore();
          }
        }

        // 6. Selected Cell Pin & Hover Highlight
        const drawCellOutline = (cell, color, width, dash = []) => {
          if (!cell) return;
          const x = lonXs[cell.j];
          const y = latYs[cell.i + 1];
          const w = lonXs[cell.j + 1] - x;
          const h = latYs[cell.i] - y;
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          ctx.setLineDash(dash);
          ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
          ctx.restore();
        };

        drawCellOutline(props.selectedCell, "#f8fafc", 2.2);
        drawCellOutline(props.hoverIndices, "#22d3ee", 1.8);
      },
    });

    const layer = new CustomCanvasLayer();
    layerRef.current = layer;
    layer.addTo(map);

    return () => {
      layer.remove();
      layerRef.current = null;
    };
  }, [map]);

  // Redraw ONLY the canvas whenever data/overlays change (map stays mounted)
  useEffect(() => {
    layerRef.current?._resetAndDraw();
  }, [
    grid2d,
    u2d,
    v2d,
    scaleType,
    minVal,
    maxVal,
    opacity,
    showGridLines,
    showVectors,
    showContours,
    contours,
    indiaOnlyFocus,
    highlightBoxId,
    hoverIndices,
    selectedCell,
  ]);

  return null;
}

/**
 * Handles map hover coordinate tracking, cell click pinning, initial fitBounds,
 * and optional multi-map viewport synchronization without recreating the map.
 */
function MapEventBridge({
  mapRef,
  containerRef,
  mapId,
  syncViewport,
  onViewportChange,
  onHoverCoords,
  onSelectCell,
}) {
  const map = useMap();
  const isApplyingSyncRef = useRef(false);
  const fittedOnceRef = useRef(false);

  useEffect(() => {
    mapRef.current = map;
    if (!fittedOnceRef.current) {
      fittedOnceRef.current = true;
      map.fitBounds(MODEL_DOMAIN_BOUNDS, { padding: [16, 16], animate: false });
    }
  }, [map, mapRef]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") return undefined;
    const ro = new ResizeObserver(() => {
      map.invalidateSize({ animate: false });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [map, containerRef]);

  useEffect(() => {
    const handleMouseMove = (e) => {
      const { lat, lng } = e.latlng;
      const indices = latLonToGridIndices(lat, lng);
      onHoverCoords({
        lat,
        lon: lng,
        indices,
        px: e.containerPoint.x,
        py: e.containerPoint.y,
      });
    };

    const handleMouseOut = () => {
      onHoverCoords(null);
    };

    const handleClick = (e) => {
      if (!onSelectCell) return;
      const indices = latLonToGridIndices(e.latlng.lat, e.latlng.lng);
      if (indices) {
        onSelectCell(indices);
      }
    };

    const handleMoveOrZoom = () => {
      if (!onViewportChange || isApplyingSyncRef.current) return;
      const center = map.getCenter();
      onViewportChange({
        center: [center.lat, center.lng],
        zoom: map.getZoom(),
        sourceId: mapId,
      });
    };

    map.on("mousemove", handleMouseMove);
    map.on("mouseout", handleMouseOut);
    map.on("click", handleClick);
    map.on("moveend", handleMoveOrZoom);

    return () => {
      map.off("mousemove", handleMouseMove);
      map.off("mouseout", handleMouseOut);
      map.off("click", handleClick);
      map.off("moveend", handleMoveOrZoom);
    };
  }, [map, mapId, onHoverCoords, onSelectCell, onViewportChange]);

  useEffect(() => {
    if (!syncViewport || syncViewport.sourceId === mapId) return;
    const curCenter = map.getCenter();
    const curZoom = map.getZoom();
    const dLat = Math.abs(curCenter.lat - syncViewport.center[0]);
    const dLng = Math.abs(curCenter.lng - syncViewport.center[1]);
    const dZoom = Math.abs(curZoom - syncViewport.zoom);
    if (dLat < 1e-4 && dLng < 1e-4 && dZoom < 1e-3) return;

    isApplyingSyncRef.current = true;
    map.setView(syncViewport.center, syncViewport.zoom, { animate: false });
    requestAnimationFrame(() => {
      isApplyingSyncRef.current = false;
    });
  }, [map, mapId, syncViewport]);

  return null;
}

export default function IndiaClimateMap({
  mapId = "primary-map",
  grid2d = null,
  u2d = null,
  v2d = null,
  layerMeta = null,
  selectedDay = 1,
  timeLabel = null,
  scaleType = "thermal",
  unit = "",
  digits = 1,
  minOverride = null,
  maxOverride = null,
  symmetricZero = false,
  isDiff = false,
  highlightBoxId = null,
  selectedCell = null,
  onSelectCell = null,
  showVectors: externalShowVectors,
  onToggleVectors,
  syncViewport = null,
  onViewportChange = null,
  heightClass = "h-[520px]",
  compact = false,
  title = "",
  badge = "",
  emptyOverlay = null,
}) {
  const mapRef = useRef(null);
  const containerRef = useRef(null);
  const [hoverInfo, setHoverInfo] = useState(null);
  const [showBoundaries, setShowBoundaries] = useState(true);
  const [showGridLines, setShowGridLines] = useState(true);
  const [internalShowVectors, setInternalShowVectors] = useState(false);
  const [showContours, setShowContours] = useState(true);
  const [indiaOnlyFocus, setIndiaOnlyFocus] = useState(false);
  const [opacity, setOpacity] = useState(0.84);

  const vectorsEnabled =
    typeof externalShowVectors === "boolean"
      ? externalShowVectors
      : internalShowVectors ||
        layerMeta?.key === "u10" ||
        layerMeta?.key === "v10" ||
        layerMeta?.key === "wind";
  const contoursEnabled = showContours && (layerMeta?.key === "msl" || scaleType === "pressure");

  const stats = useMemo(
    () => (grid2d ? computeFieldStats(grid2d) : { min: 0, max: 1, mean: 0, count: 0 }),
    [grid2d]
  );

  const effectiveSymmetricZero = symmetricZero || Boolean(layerMeta?.symmetricZero);

  const [minVal, maxVal] = useMemo(() => {
    if (minOverride !== null && maxOverride !== null) {
      return [minOverride, maxOverride];
    }
    if (effectiveSymmetricZero) {
      const m = Math.max(Math.abs(stats.min), Math.abs(stats.max), 1e-5);
      return [-m, m];
    }
    if (stats.min === stats.max) {
      return [stats.min - 0.5, stats.max + 0.5];
    }
    return [stats.min, stats.max];
  }, [minOverride, maxOverride, effectiveSymmetricZero, stats]);

  const hoveredCellData = useMemo(() => {
    if (!hoverInfo?.indices) return null;
    const { i, j } = hoverInfo.indices;
    const geo = getCellGeography(i, j);
    const val = grid2d ? grid2d[i]?.[j] : null;
    const u = u2d ? u2d[i]?.[j] : null;
    const v = v2d ? v2d[i]?.[j] : null;
    const windSpeed = u !== null && v !== null ? Math.hypot(u, v) : null;
    const windFromDeg = u !== null && v !== null ? computeWindFromDegrees(u, v) : null;
    const windSector = formatCompassSector(windFromDeg);
    return {
      ...geo,
      val,
      u,
      v,
      windSpeed,
      windFromDeg,
      windSector,
    };
  }, [hoverInfo, grid2d, u2d, v2d]);

  const neighborStyle = useMemo(
    () => ({
      fillColor: "#0a1527",
      fillOpacity: 0.96,
      color: "#1b2e4f",
      weight: 0.75,
    }),
    []
  );

  const indiaFillStyle = useMemo(
    () => ({
      fillColor: "#0d1d36",
      fillOpacity: 1,
      stroke: false,
    }),
    []
  );

  const stateOutlineStyle = useMemo(
    () => ({
      fill: false,
      color: "rgba(226, 232, 240, 0.44)",
      weight: compact ? 0.65 : 0.9,
    }),
    [compact]
  );

  const indiaBorderStyle = useMemo(
    () => ({
      fill: false,
      color: "rgba(241, 245, 249, 0.92)",
      weight: compact ? 1.3 : 1.75,
    }),
    [compact]
  );

  const handleToggleVectors = () => {
    if (onToggleVectors) onToggleVectors();
    else setInternalShowVectors((prev) => !prev);
  };

  const handleFitDomain = () => {
    mapRef.current?.fitBounds(MODEL_DOMAIN_BOUNDS, { padding: [16, 16] });
  };

  const handleFitIndia = () => {
    mapRef.current?.fitBounds(INDIA_FOCUS_BOUNDS, { padding: [14, 14] });
  };

  return (
    <div className="flex flex-col space-y-2.5">
      {/* Compact Header & Map Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 min-h-[30px]">
        <div className="flex items-center gap-2 min-w-0 max-w-full overflow-hidden">
          {title && (
            <h3
              className="text-xs sm:text-sm font-semibold text-slate-100 truncate min-w-0"
              title={title}
            >
              {title}
            </h3>
          )}
          {badge && (
            <span className="rounded-md border border-cyan-500/30 bg-cyan-950/50 px-2 py-0.5 font-mono text-[11px] text-cyan-200 shrink-0">
              {badge}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setShowBoundaries((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
              showBoundaries
                ? "border-cyan-400/50 bg-cyan-500/15 text-cyan-100"
                : "border-slate-700 bg-navy-950 text-slate-400 hover:text-slate-200"
            }`}
            title="Toggle India state boundaries"
          >
            <Layers className="h-3 w-3" />
            States
          </button>

          <button
            type="button"
            onClick={() => setShowGridLines((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
              showGridLines
                ? "border-cyan-400/50 bg-cyan-500/15 text-cyan-100"
                : "border-slate-700 bg-navy-950 text-slate-400 hover:text-slate-200"
            }`}
            title="Toggle 32 × 36 (1° × 1°) model grid lines"
          >
            <Grid className="h-3 w-3" />
            1° Grid
          </button>

          {u2d && v2d && (
            <button
              type="button"
              onClick={handleToggleVectors}
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
                vectorsEnabled
                  ? "border-teal-400/50 bg-teal-500/15 text-teal-100"
                  : "border-slate-700 bg-navy-950 text-slate-400 hover:text-slate-200"
              }`}
              title="Toggle 10m wind direction arrows"
            >
              <Wind className="h-3 w-3" />
              Vectors
            </button>
          )}

          {grid2d && (layerMeta?.key === "msl" || scaleType === "pressure") && (
            <button
              type="button"
              onClick={() => setShowContours((v) => !v)}
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
                showContours
                  ? "border-sky-400/50 bg-sky-500/15 text-sky-100"
                  : "border-slate-700 bg-navy-950 text-slate-400 hover:text-slate-200"
              }`}
              title="Toggle pressure isobar contours"
            >
              Isobars
            </button>
          )}

          {grid2d && !compact && (
            <button
              type="button"
              onClick={() => setIndiaOnlyFocus((v) => !v)}
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
                indiaOnlyFocus
                  ? "border-amber-400/50 bg-amber-500/15 text-amber-100"
                  : "border-slate-700 bg-navy-950 text-slate-400 hover:text-slate-200"
              }`}
              title="Dim grid cells outside India political boundary while keeping them visible"
            >
              <Eye className="h-3 w-3" />
              {indiaOnlyFocus ? "India Focus" : "Full Basin"}
            </button>
          )}

          {grid2d && !compact && (
            <div className="hidden sm:flex items-center gap-1.5 rounded-md border border-slate-800 bg-navy-950 px-2 py-0.5 text-[10px] text-slate-400">
              <span>Opacity</span>
              <input
                type="range"
                min={0.35}
                max={0.95}
                step={0.05}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="w-14 accent-cyan-400 cursor-pointer"
                aria-label="Climate layer opacity"
              />
            </div>
          )}
        </div>
      </div>

      {/* Interactive Leaflet Map Container */}
      <div
        ref={containerRef}
        className={`relative w-full ${heightClass} overflow-hidden rounded-xl border border-slate-800/90 bg-[#040b18] shadow-inner shadow-black/60`}
      >
        <MapContainer
          center={INDIA_CENTER}
          zoom={4}
          minZoom={3}
          maxZoom={8}
          maxBounds={[
            [-4, 52],
            [46, 114],
          ]}
          maxBoundsViscosity={0.85}
          zoomControl={false}
          zoomAnimation={false}
          attributionControl={false}
          className="h-full w-full monsoon-leaflet-container"
        >
          <AttributionControl
            position="bottomright"
            prefix={`<a href="${MAP_DATA_ATTRIBUTION.osmUrl}" target="_blank" rel="noreferrer">${MAP_DATA_ATTRIBUTION.osmText}</a> · ${MAP_DATA_ATTRIBUTION.naturalEarthText} · Offline GeoJSON`}
          />

          <MapEventBridge
            mapRef={mapRef}
            containerRef={containerRef}
            mapId={mapId}
            syncViewport={syncViewport}
            onViewportChange={onViewportChange}
            onHoverCoords={setHoverInfo}
            onSelectCell={onSelectCell}
          />

          {/* Base Landmasses (Surrounding countries + GoI-aligned India base fill) */}
          <Pane name="basemap-neighbors" style={{ zIndex: 210, pointerEvents: "none" }}>
            <GeoJSON
              data={surroundingCountriesGeo}
              style={neighborStyle}
              interactive={false}
            />
          </Pane>
          <Pane name="basemap-india-fill" style={{ zIndex: 220, pointerEvents: "none" }}>
            <GeoJSON
              data={indiaOutline}
              style={indiaFillStyle}
              interactive={false}
            />
          </Pane>

          {/* Custom High-Performance 32x36 Canvas Climate Grid Layer */}
          <Pane name="climate-canvas-pane" style={{ zIndex: 350, pointerEvents: "none" }}>
            <ClimateCanvasLayer
              grid2d={grid2d}
              u2d={u2d}
              v2d={v2d}
              scaleType={scaleType}
              minVal={minVal}
              maxVal={maxVal}
              opacity={opacity}
              showGridLines={showGridLines}
              showVectors={vectorsEnabled}
              showContours={contoursEnabled}
              indiaOnlyFocus={indiaOnlyFocus}
              highlightBoxId={highlightBoxId}
              hoverIndices={hoverInfo?.indices || null}
              selectedCell={selectedCell}
            />
          </Pane>

          {/* Crisp Non-Interactive India State & National Boundaries Above Grid */}
          <Pane name="india-boundaries-pane" style={{ zIndex: 420, pointerEvents: "none" }}>
            {showBoundaries && (
              <GeoJSON
                data={indiaStatesGeo}
                style={stateOutlineStyle}
                interactive={false}
              />
            )}
            <GeoJSON
              data={indiaOutline}
              style={indiaBorderStyle}
              interactive={false}
            />
          </Pane>
        </MapContainer>

        {/* Top-Right Custom Zoom & Fit Controls */}
        <div className="pointer-events-auto absolute top-3 right-3 z-[500] flex flex-col gap-1.5">
          <div className="flex flex-col overflow-hidden rounded-lg border border-slate-700/80 bg-navy-950/90 backdrop-blur-sm shadow-lg shadow-black/50">
            <button
              type="button"
              onClick={() => mapRef.current?.zoomIn()}
              className="p-1.5 text-slate-200 hover:bg-cyan-500/20 hover:text-cyan-200 transition-colors border-b border-slate-800"
              aria-label="Zoom in"
              title="Zoom in"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => mapRef.current?.zoomOut()}
              className="p-1.5 text-slate-200 hover:bg-cyan-500/20 hover:text-cyan-200 transition-colors"
              aria-label="Zoom out"
              title="Zoom out"
            >
              <Minus className="h-3.5 w-3.5" />
            </button>
          </div>
          <button
            type="button"
            onClick={handleFitIndia}
            className="rounded-lg border border-slate-700/80 bg-navy-950/90 p-1.5 text-slate-200 hover:border-cyan-400/50 hover:text-cyan-200 backdrop-blur-sm shadow-lg shadow-black/50 transition-colors"
            title="Fit India boundaries"
            aria-label="Fit India boundaries"
          >
            <Compass className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={handleFitDomain}
            className="rounded-lg border border-slate-700/80 bg-navy-950/90 p-1.5 text-slate-200 hover:border-cyan-400/50 hover:text-cyan-200 backdrop-blur-sm shadow-lg shadow-black/50 transition-colors"
            title="Fit 32 × 36 model domain (6.5°N–37.5°N, 65.5°E–100.5°E)"
            aria-label="Fit full 32x36 model domain"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Top-Left Domain & Shock Badge HUD */}
        <div className="pointer-events-none absolute top-3 left-3 z-[500] flex flex-wrap items-center gap-1.5 max-w-[75%]">
          <span className="rounded-md border border-slate-700/80 bg-navy-950/88 px-2 py-1 font-mono text-[10px] text-slate-200 backdrop-blur-xs">
            32×36 (1°×1°) • 6.5°N–37.5°N, 65.5°E–100.5°E
          </span>
          {highlightBoxId && SHOCK_BOXES[highlightBoxId] && (
            <span
              className={`rounded-md border px-2 py-1 font-mono text-[10px] backdrop-blur-xs ${
                highlightBoxId === "warm_ocean"
                  ? "border-amber-400/50 bg-amber-950/85 text-amber-200"
                  : "border-cyan-400/50 bg-cyan-950/85 text-cyan-200"
              }`}
            >
              {SHOCK_BOXES[highlightBoxId].label}
            </span>
          )}
        </div>

        {/* Floating Cell Tooltip (tracks hover cleanly inside container bounds) */}
        {hoveredCellData && (() => {
          const boxW = containerRef.current?.clientWidth || 640;
          const boxH = containerRef.current?.clientHeight || 480;
          const tipLeft = hoverInfo.px + 265 > boxW ? Math.max(10, hoverInfo.px - 252) : Math.max(10, hoverInfo.px + 14);
          const tipTop = hoverInfo.py + 150 > boxH ? Math.max(40, hoverInfo.py - 125) : Math.max(40, hoverInfo.py - 16);
          return (
          <div
            className="pointer-events-none absolute z-[510] w-60 rounded-xl border border-cyan-500/45 bg-navy-950/95 p-2.5 text-[11px] shadow-xl shadow-black/75 backdrop-blur-md"
            style={{
              left: tipLeft,
              top: tipTop,
            }}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono font-semibold text-cyan-200">
                {hoveredCellData.lat.toFixed(1)}°N, {hoveredCellData.lon.toFixed(1)}°E
              </span>
              <span className="font-mono text-[10px] text-slate-400">
                [{hoveredCellData.i}, {hoveredCellData.j}]
              </span>
            </div>
            <div className="mt-0.5 flex items-center justify-between text-[10px]">
              <span
                className={
                  hoveredCellData.isIndiaTerritory ? "text-emerald-300" : "text-slate-400"
                }
              >
                {hoveredCellData.isIndiaTerritory
                  ? "Within India Boundary"
                  : "Domain Basin (Outside India)"}
              </span>
              <span className="text-slate-400">
                {hoveredCellData.isLand
                  ? `Land · ${Math.round(hoveredCellData.orographyM)}m`
                  : "Ocean"}
              </span>
            </div>

            {hoveredCellData.val !== null && Number.isFinite(hoveredCellData.val) ? (
              <div className="mt-1.5 border-t border-slate-800 pt-1.5 space-y-0.5">
                <div className="flex items-center justify-between text-[10px] text-slate-400">
                  <span>
                    {layerMeta?.shortName || "Value"} · {timeLabel || `Day ${selectedDay}`}
                  </span>
                  {isDiff && <span className="text-amber-300">Multiverse − Prime</span>}
                </div>
                <div className="font-mono text-sm font-semibold text-slate-50">
                  {isDiff && hoveredCellData.val >= 0 ? "+" : ""}
                  {hoveredCellData.val.toFixed(digits)} {unit}
                  {layerMeta?.key === "t2m" && !isDiff && (
                    <span className="ml-1.5 text-[10px] font-normal text-slate-400">
                      ({(hoveredCellData.val + 273.15).toFixed(1)} K)
                    </span>
                  )}
                  {layerMeta?.key === "msl" && !isDiff && (
                    <span className="ml-1.5 text-[10px] font-normal text-slate-400">
                      ({Math.round(hoveredCellData.val * 100)} Pa)
                    </span>
                  )}
                </div>
                {hoveredCellData.windSpeed !== null && (
                  <div className="font-mono text-[10px] text-teal-300">
                    |V|={hoveredCellData.windSpeed.toFixed(2)} m/s ·{" "}
                    {hoveredCellData.windFromDeg !== null
                      ? `From ${Math.round(hoveredCellData.windFromDeg)}° (${hoveredCellData.windSector})`
                      : "Calm"}{" "}
                    (u={hoveredCellData.u.toFixed(1)}, v={hoveredCellData.v.toFixed(1)})
                  </div>
                )}
              </div>
            ) : (
              <div className="mt-1.5 border-t border-slate-800 pt-1 text-[10px] text-slate-400">
                No forecast simulated yet — run /simulate to populate cell values.
              </div>
            )}
          </div>
          );
        })()}

        {/* Bottom-Left Live Cursor Coordinates HUD */}
        <div className="pointer-events-none absolute bottom-6 sm:bottom-2.5 left-3 z-[500] max-w-[calc(100%-24px)] sm:max-w-[56%] truncate rounded-md border border-slate-800/90 bg-navy-950/88 px-2.5 py-1 font-mono text-[10px] text-slate-300 backdrop-blur-xs">
          {hoverInfo ? (
            hoverInfo.indices ? (
              <span>
                Cursor: {hoverInfo.lat.toFixed(2)}°N, {hoverInfo.lon.toFixed(2)}°E · Cell (
                {LAT_COORDS[hoverInfo.indices.i].toFixed(1)}°N,{" "}
                {LON_COORDS[hoverInfo.indices.j].toFixed(1)}°E)
              </span>
            ) : (
              <span>
                Cursor: {hoverInfo.lat.toFixed(2)}°N, {hoverInfo.lon.toFixed(2)}°E · Outside 32×36 Domain
              </span>
            )
          ) : (
            <span>Hover map for 1° × 1° coordinates{onSelectCell ? " · Click cell to pin" : ""}</span>
          )}
        </div>

        {/* Optional Empty State Overlay */}
        {emptyOverlay}
      </div>

      {/* Synchronized Legend */}
      {grid2d && (
        <ClimateLegend
          minVal={minVal}
          maxVal={maxVal}
          unit={unit}
          scaleType={scaleType}
          digits={digits}
          title={
            isDiff
              ? `Difference Scale (${stats.min >= 0 ? "+" : ""}${stats.min.toFixed(digits)} to ${
                  stats.max >= 0 ? "+" : ""
                }${stats.max.toFixed(digits)} ${unit})`
              : `${layerMeta?.name || "Layer"} · Grid Range (${stats.min.toFixed(
                  digits
                )} to ${stats.max.toFixed(digits)} ${unit})`
          }
        />
      )}
    </div>
  );
}
