// POST /api/ask  { question, temperature, code }  ->  { id }
// Submits an async job to RunPod and returns its id; the page then polls /api/status.
import { codeMatches, config, runpod, send } from "./_shared.js";

const MAX_QUESTION_CHARS = 500;

export default async function handler(req, res) {
  if (req.method !== "POST") return send(res, 405, { error: "use POST" });
  let cfg;
  try {
    cfg = config();
  } catch {
    return send(res, 500, { error: "server not configured" });
  }

  const { question, temperature = 0.3, code } = req.body ?? {};
  if (!codeMatches(code, cfg.code)) return send(res, 401, { error: "wrong access code" });
  if (typeof question !== "string" || !question.trim()) return send(res, 400, { error: "question is required" });
  if (question.length > MAX_QUESTION_CHARS) {
    return send(res, 400, { error: `question must be at most ${MAX_QUESTION_CHARS} characters` });
  }
  const temp = Number(temperature);
  if (!Number.isFinite(temp) || temp < 0.1 || temp > 1.5) {
    return send(res, 400, { error: "temperature must be between 0.1 and 1.5" });
  }

  try {
    const job = await runpod(cfg, "POST", "run", {
      input: { question: question.trim(), temperature: temp, max_new_tokens: 120 },
    });
    return send(res, 200, { id: job.id });
  } catch {
    return send(res, 502, { error: "could not reach the model server" });
  }
}
