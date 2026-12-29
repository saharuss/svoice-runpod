import { errorResponse } from "@/lib/server/http";

/** The 404 to send when no training server is set, or null when one is. */
export function trainingNotConfigured(): Response | null {
  return process.env.TRAINING_METRICS_URL
    ? null
    : errorResponse(404, "The training dashboard is not configured on this server.");
}

/** Asks the machine that runs metrics_server.py. */
export async function fetchFromTrainingServer(
  path: string,
  timeoutMs: number
): Promise<Response> {
  const baseUrl = (process.env.TRAINING_METRICS_URL ?? "").replace(/\/+$/, "");
  const token = process.env.TRAINING_METRICS_TOKEN;
  try {
    const upstream = await fetch(`${baseUrl}${path}`, {
      cache: "no-store",
      headers: token ? { Authorization: `Bearer ${token}` } : {},
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (upstream.ok) return upstream;
    console.error(`Training server answered ${upstream.status} for ${path}`);
  } catch (error) {
    console.error(`Training server is not reachable for ${path}:`, error);
  }
  return errorResponse(502, "The training server did not answer.");
}
