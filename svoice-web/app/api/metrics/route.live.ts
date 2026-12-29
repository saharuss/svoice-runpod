import { tooManyRequests } from "@/lib/server/http";
import { createRateLimiter } from "@/lib/server/rate-limit";
import { fetchFromTrainingServer, trainingNotConfigured } from "@/lib/server/training-server";

const limiter = createRateLimiter({ limit: 60, windowMs: 60_000 });

export async function GET(request: Request) {
  const refused = trainingNotConfigured() ?? tooManyRequests(request, limiter);
  if (refused) return refused;

  const upstream = await fetchFromTrainingServer("/api/metrics", 8_000);
  return new Response(upstream.body, {
    status: upstream.status,
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
  });
}
