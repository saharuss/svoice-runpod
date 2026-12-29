import { errorResponse, tooManyRequests } from "@/lib/server/http";
import { createRateLimiter } from "@/lib/server/rate-limit";
import { fetchFromTrainingServer, trainingNotConfigured } from "@/lib/server/training-server";

export const maxDuration = 120;

// The files that metrics_server.py serves.
const ALLOWED_FILES = ["checkpoint.th", "history.json"];

const limiter = createRateLimiter({ limit: 10, windowMs: 60_000 });

export async function GET(request: Request) {
  const refused = trainingNotConfigured() ?? tooManyRequests(request, limiter);
  if (refused) return refused;

  const file = new URL(request.url).searchParams.get("file");
  if (!file || !ALLOWED_FILES.includes(file)) {
    return errorResponse(400, `Invalid file. Allowed: ${ALLOWED_FILES.join(", ")}`);
  }

  const upstream = await fetchFromTrainingServer(`/download/${file}`, 120_000);
  if (!upstream.ok) return upstream;

  // Passed through as a stream: a checkpoint is larger than a function may buffer.
  const headers = new Headers({
    "Content-Type": "application/octet-stream",
    "Content-Disposition": `attachment; filename="${file}"`,
    "Cache-Control": "no-store",
  });
  const length = upstream.headers.get("content-length");
  if (length) headers.set("Content-Length", length);
  return new Response(upstream.body, { headers });
}
