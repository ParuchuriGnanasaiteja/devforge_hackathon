import { encodeInitStatesB64, encodePerturbationB64 } from "../utils/validation";

const FALLBACK_API_BASE_URL = "http://localhost:8000";

export function normalizeBaseUrl(url) {
  const trimmed = (url || FALLBACK_API_BASE_URL).trim();
  return trimmed.replace(/\/+$/, "");
}

export const DEFAULT_API_BASE_URL = normalizeBaseUrl(
  import.meta.env?.VITE_API_BASE_URL || FALLBACK_API_BASE_URL
);

async function fetchWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const externalSignal = options.signal;
  if (externalSignal) {
    if (externalSignal.aborted) controller.abort();
    else externalSignal.addEventListener("abort", () => controller.abort(), { once: true });
  }
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } catch (err) {
    if (err.name === "AbortError") {
      throw new Error(`Request timed out or was cancelled (${Math.round(timeoutMs / 1000)}s limit).`);
    }
    throw new Error(`Cannot reach backend at ${url}. Verify serve.py is running (${err.message}).`);
  } finally {
    clearTimeout(timer);
  }
}

export async function checkBackendHealth(baseUrl = DEFAULT_API_BASE_URL, timeoutMs = 8000) {
  const clean = normalizeBaseUrl(baseUrl);
  const res = await fetchWithTimeout(
    `${clean}/health`,
    { method: "POST", headers: { "Content-Type": "application/json" } },
    timeoutMs
  );
  let data = null;
  try {
    data = await res.json();
  } catch {
    throw new Error(`Backend /health returned HTTP ${res.status} with non-JSON response.`);
  }
  if (!res.ok) {
    throw new Error(data?.detail || `Backend /health failed (HTTP ${res.status}).`);
  }
  return data;
}

export async function simulateForecast({
  baseUrl = DEFAULT_API_BASE_URL,
  initStates,
  doySincos,
  steps,
  perturbation = null,
  useBase64 = true,
  timeoutMs = 30000,
  signal,
}) {
  const clean = normalizeBaseUrl(baseUrl);
  const body = {
    init_states: useBase64 ? encodeInitStatesB64(initStates) : initStates,
    doy_sincos: doySincos,
    steps: Number(steps),
    perturbation:
      perturbation === null || perturbation === undefined
        ? null
        : useBase64
          ? encodePerturbationB64(perturbation)
          : perturbation,
  };

  const res = await fetchWithTimeout(
    `${clean}/simulate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    },
    timeoutMs
  );

  let data = null;
  try {
    data = await res.json();
  } catch {
    throw new Error(`Backend /simulate returned HTTP ${res.status} with non-JSON response.`);
  }

  if (!res.ok) {
    const detail = Array.isArray(data?.detail)
      ? data.detail.map((d) => `${d.loc?.join(".") || "input"}: ${d.msg}`).join("; ")
      : data?.detail;
    throw new Error(detail || `Simulation failed with HTTP ${res.status}.`);
  }

  if (!Array.isArray(data?.rollout) || data.rollout.length !== Number(steps)) {
    throw new Error("Backend response shape mismatch on rollout payload.");
  }
  return data;
}
