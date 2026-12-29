import axios from "axios";
import { NextResponse } from "next/server";
import { clientAddress, type RateLimiter } from "@/lib/server/rate-limit";

export class RequestError extends Error {
  constructor(
    readonly status: number,
    message: string
  ) {
    super(message);
  }
}

export function errorResponse(
  status: number,
  message: string,
  headers?: HeadersInit
): NextResponse {
  return NextResponse.json({ error: message }, { status, headers });
}

export function tooManyRequests(
  request: Request,
  limiter: RateLimiter
): NextResponse | null {
  const wait = limiter.check(clientAddress(request.headers));
  if (wait === null) return null;
  return errorResponse(429, `Too many requests. Please try again in ${wait} seconds.`, {
    "Retry-After": String(wait),
  });
}

/** Reads the body and stops as soon as it is larger than maxBytes. */
export async function readBody(request: Request, maxBytes: number): Promise<string> {
  const tooLarge = () => new RequestError(413, "The request is too large.");
  if (Number(request.headers.get("content-length")) > maxBytes) throw tooLarge();
  if (!request.body) return "";

  const reader = request.body.getReader();
  const decoder = new TextDecoder();
  let received = 0;
  let body = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return body + decoder.decode();
    received += value.byteLength;
    if (received > maxBytes) {
      await reader.cancel();
      throw tooLarge();
    }
    body += decoder.decode(value, { stream: true });
  }
}

/**
 * Seven WAV tracks as base64 pass Vercel's 4.5 MB response limit after about
 * 15 seconds of audio. Streamed responses are exempt from that limit:
 * https://vercel.com/docs/functions/limitations#response-body-size
 */
export function streamJson(value: unknown): Response {
  const bytes = new TextEncoder().encode(JSON.stringify(value));
  const chunkSize = 256 * 1024;
  let offset = 0;
  const stream = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (offset >= bytes.byteLength) {
        controller.close();
        return;
      }
      controller.enqueue(bytes.subarray(offset, offset + chunkSize));
      offset += chunkSize;
    },
  });
  return new Response(stream, {
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
  });
}

/**
 * Details of a failed upstream call go to the server log only. The axios error
 * itself is never logged: it contains the request headers and the API key.
 */
export function logUpstreamError(label: string, error: unknown): void {
  if (axios.isAxiosError(error)) {
    console.error(label, error.response?.status ?? error.code, error.response?.data ?? error.message);
  } else {
    console.error(label, error instanceof Error ? error.message : error);
  }
}
