// GET /api/status?id=...  (header X-Access-Code)  ->  { status, answer?, error? }
// Returns only the fields the page needs, never RunPod's raw response.
import { codeMatches, config, isValidJobId, runpod, send } from "./_shared.js";

export default async function handler(req, res) {
  if (req.method !== "GET") return send(res, 405, { error: "use GET" });
  let cfg;
  try {
    cfg = config();
  } catch {
    return send(res, 500, { error: "server not configured" });
  }
  if (!codeMatches(req.headers["x-access-code"], cfg.code)) return send(res, 401, { error: "wrong access code" });

  const id = req.query?.id;
  if (!isValidJobId(id)) return send(res, 400, { error: "bad job id" });

  try {
    const job = await runpod(cfg, "GET", `status/${id}`);
    const out = { status: job.status };
    if (job.status === "COMPLETED") {
      if (job.output?.error) out.error = String(job.output.error);
      else out.answer = String(job.output?.answer ?? "");
    } else if (["FAILED", "CANCELLED", "TIMED_OUT"].includes(job.status)) {
      out.error = "the model could not answer, please try again";
    }
    return send(res, 200, out);
  } catch {
    return send(res, 502, { error: "could not reach the model server" });
  }
}
