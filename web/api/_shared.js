// Shared helpers for the Vercel functions. Secrets come only from environment variables:
//   RUNPOD_API_KEY            RunPod key (serverless scope) — never sent to the browser
//   RUNPOD_SERVE_ENDPOINT_ID  the slm-serve endpoint id
//   ACCESS_CODE               a passcode you share with friends; blocks strangers from spending your credits
import { timingSafeEqual } from "node:crypto";

const RUNPOD_API = "https://api.runpod.ai/v2";
const ID_RE = /^[A-Za-z0-9_-]{1,128}$/;

export function config() {
  const key = process.env.RUNPOD_API_KEY;
  const endpoint = process.env.RUNPOD_SERVE_ENDPOINT_ID;
  const code = process.env.ACCESS_CODE;
  if (!key || !endpoint || !code || !ID_RE.test(endpoint)) {
    throw new Error("server is missing RUNPOD_API_KEY, RUNPOD_SERVE_ENDPOINT_ID or ACCESS_CODE");
  }
  return { key, endpoint, code };
}

export function codeMatches(given, expected) {
  if (typeof given !== "string") return false;
  const a = Buffer.from(given);
  const b = Buffer.from(expected);
  return a.length === b.length && timingSafeEqual(a, b);
}

export function isValidJobId(id) {
  return typeof id === "string" && ID_RE.test(id);
}

export async function runpod(cfg, method, path, body) {
  const res = await fetch(`${RUNPOD_API}/${cfg.endpoint}/${path}`, {
    method,
    headers: { Authorization: `Bearer ${cfg.key}`, "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(15000),
  });
  if (!res.ok) throw new Error(`RunPod returned HTTP ${res.status}`);
  return res.json();
}

export function send(res, status, payload) {
  res.status(status).setHeader("Cache-Control", "no-store").json(payload);
}
