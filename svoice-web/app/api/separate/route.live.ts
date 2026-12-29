import axios from "axios";
import { NextResponse } from "next/server";
import {
  errorResponse,
  logUpstreamError,
  readBody,
  RequestError,
  tooManyRequests,
} from "@/lib/server/http";
import { createRateLimiter } from "@/lib/server/rate-limit";
import { parseSeparationRequest, type SeparationInput } from "@/lib/server/separation-request";
import { MAX_BODY_BYTES } from "@/lib/upload-limit";

export const maxDuration = 60;

// Every accepted request spends GPU time.
const limiter = createRateLimiter({ limit: 10, windowMs: 10 * 60_000 });

export async function POST(request: Request) {
  const limited = tooManyRequests(request, limiter);
  if (limited) return limited;

  const { RUNPOD_API_KEY, RUNPOD_ENDPOINT_ID } = process.env;
  if (!RUNPOD_API_KEY || !RUNPOD_ENDPOINT_ID) {
    return errorResponse(503, "No GPU endpoint is configured on this server.");
  }

  let input: SeparationInput;
  try {
    input = parseSeparationRequest(await readBody(request, MAX_BODY_BYTES));
  } catch (error) {
    if (error instanceof RequestError) return errorResponse(error.status, error.message);
    logUpstreamError("Could not read the request:", error);
    return errorResponse(400, "The request could not be read.");
  }

  try {
    // /run queues the job and answers at once; the page then polls /api/status.
    const { data } = await axios.post<{ id?: unknown }>(
      `https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}/run`,
      { input },
      { headers: { Authorization: `Bearer ${RUNPOD_API_KEY}` }, timeout: 30_000 }
    );
    if (typeof data.id !== "string") {
      console.error("RunPod accepted the job but sent no id:", data);
      return errorResponse(502, "The GPU endpoint did not accept the job.");
    }
    return NextResponse.json({ id: data.id });
  } catch (error) {
    logUpstreamError("RunPod /run failed:", error);
    return errorResponse(502, "The GPU endpoint did not accept the job.");
  }
}
