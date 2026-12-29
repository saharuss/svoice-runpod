import axios from "axios";
import { NextResponse } from "next/server";
import {
  errorResponse,
  logUpstreamError,
  streamJson,
  tooManyRequests,
} from "@/lib/server/http";
import { describeJobError } from "@/lib/server/job-error";
import { createRateLimiter } from "@/lib/server/rate-limit";
import type { JobState, JobStatus } from "@/lib/worker";

export const maxDuration = 60;

// The page asks every two seconds, so one visitor makes about 30 a minute.
const limiter = createRateLimiter({ limit: 120, windowMs: 60_000 });

export async function GET(request: Request) {
  const limited = tooManyRequests(request, limiter);
  if (limited) return limited;

  const { RUNPOD_API_KEY, RUNPOD_ENDPOINT_ID } = process.env;
  if (!RUNPOD_API_KEY || !RUNPOD_ENDPOINT_ID) {
    return errorResponse(503, "No GPU endpoint is configured on this server.");
  }

  // The id becomes part of a URL that is called with the API key.
  const id = new URL(request.url).searchParams.get("id") ?? "";
  if (!/^[A-Za-z0-9-]{1,100}$/.test(id)) {
    return errorResponse(400, "The job id is missing or not valid.");
  }

  try {
    const { data } = await axios.get<{
      status: JobState;
      output?: unknown;
      error?: unknown;
    }>(`https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}/status/${id}`, {
      headers: { Authorization: `Bearer ${RUNPOD_API_KEY}` },
      timeout: 30_000,
    });

    if (data.status === "COMPLETED") {
      return streamJson({ status: "COMPLETED", output: data.output } satisfies JobStatus);
    }
    if (data.status === "FAILED") {
      console.error("The worker reported a failed job:", data.error);
      return NextResponse.json({
        status: "FAILED",
        error: describeJobError(data.error),
      } satisfies JobStatus);
    }
    return NextResponse.json({ status: data.status } satisfies JobStatus);
  } catch (error) {
    logUpstreamError("RunPod /status failed:", error);
    return errorResponse(502, "The status of the job could not be read.");
  }
}
