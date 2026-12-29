import axios from "axios";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MAX_AUDIO_BYTES, MAX_BODY_BYTES } from "@/lib/upload-limit";

// No request leaves the machine: axios and fetch are replaced, and every test
// gets fresh route modules with empty rate limit counters.
const post = vi.spyOn(axios, "post");
const get = vi.spyOn(axios, "get");
const fetchMock = vi.fn<typeof fetch>();

beforeEach(() => {
  vi.resetModules();
  vi.stubEnv("RUNPOD_API_KEY", "test-key");
  vi.stubEnv("RUNPOD_ENDPOINT_ID", "endpoint");
  vi.stubGlobal("fetch", fetchMock);
  vi.spyOn(console, "error").mockImplementation(() => {});
});

afterEach(() => {
  vi.resetAllMocks();
  vi.unstubAllGlobals();
});

function wav(bytes = 44): string {
  const buffer = Buffer.alloc(bytes);
  buffer.write("RIFF", 0);
  buffer.write("WAVE", 8);
  return buffer.toString("base64");
}

async function separate(body: unknown): Promise<Response> {
  const { POST } = await import("@/app/api/separate/route.live");
  return POST(
    new Request("http://localhost/api/separate", {
      method: "POST",
      body: typeof body === "string" ? body : JSON.stringify(body),
    })
  );
}

async function status(id: string): Promise<Response> {
  const { GET } = await import("@/app/api/status/route.live");
  return GET(new Request(`http://localhost/api/status?id=${encodeURIComponent(id)}`));
}

describe("POST /api/separate", () => {
  it("sends the recording to RunPod and returns only the job id", async () => {
    post.mockResolvedValue({ data: { id: "job-1", status: "IN_QUEUE", workerId: "w" } });
    const res = await separate({
      audio_base64: wav(),
      sample_rate: 8000,
      identities: [{ name: " Ada ", audio_base64: wav() }],
    });
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ id: "job-1" });
    expect(post).toHaveBeenCalledWith(
      "https://api.runpod.ai/v2/endpoint/run",
      {
        input: {
          audio_base64: wav(),
          sample_rate: 16000,
          identities: [{ name: "Ada", audio_base64: wav() }],
        },
      },
      expect.objectContaining({ headers: { Authorization: "Bearer test-key" } })
    );
  });

  it.each<[string, unknown, number]>([
    ["text that is not JSON", "hello", 400],
    ["no recording", {}, 400],
    ["text that is not base64", { audio_base64: "****" }, 400],
    ["a file that is not audio", { audio_base64: Buffer.from("%PDF-1.7 abcdefgh").toString("base64") }, 415],
    ["audio over the limit", { audio_base64: wav(MAX_AUDIO_BYTES + 1) }, 413],
    ["a body over the platform limit", "x".repeat(MAX_BODY_BYTES + 1), 413],
    ["an identity without a name", { audio_base64: wav(), identities: [{ audio_base64: wav() }] }, 400],
    ["too many identities", { audio_base64: wav(), identities: Array(11).fill({ name: "a", audio_base64: wav() }) }, 400],
  ])("refuses %s", async (_, body, expected) => {
    const res = await separate(body);
    expect(res.status).toBe(expected);
    expect(await res.json()).toEqual({ error: expect.any(String) });
    expect(post).not.toHaveBeenCalled();
  });

  it("accepts a recording of exactly the limit", async () => {
    post.mockResolvedValue({ data: { id: "job-1" } });
    expect((await separate({ audio_base64: wav(MAX_AUDIO_BYTES) })).status).toBe(200);
  });

  it("does not pass on RunPod's error text", async () => {
    post.mockRejectedValue(new Error("quota of account 42 exceeded"));
    const res = await separate({ audio_base64: wav() });
    expect(res.status).toBe(502);
    expect(await res.text()).not.toContain("42");
  });

  it("answers 429 after ten requests", async () => {
    for (let i = 0; i < 10; i++) expect((await separate({})).status).toBe(400);
    const res = await separate({});
    expect(res.status).toBe(429);
    expect(Number(res.headers.get("retry-after"))).toBeGreaterThan(0);
  });

  it("says when no endpoint is configured", async () => {
    vi.stubEnv("RUNPOD_API_KEY", "");
    expect((await separate({ audio_base64: wav() })).status).toBe(503);
  });
});

describe("GET /api/status", () => {
  it("returns the complete output, however large", async () => {
    const output = { separated_tracks: [{ audio_base64: "A".repeat(6_000_000) }] };
    get.mockResolvedValue({ data: { status: "COMPLETED", output } });
    const res = await status("abc-123-u1");
    expect(await res.json()).toEqual({ status: "COMPLETED", output });
  });

  it("reports a failed job without the worker's error text", async () => {
    get.mockResolvedValue({ data: { status: "FAILED", error: "Traceback in /app/handler.py" } });
    const body = await (await status("abc")).json();
    expect(body.status).toBe("FAILED");
    expect(body.error).toBe("The worker could not process this recording.");
  });

  it.each([
    ["Model not loaded: no checkpoint at /app/model/checkpoint.th.", "no separation model"],
    ["Failed to load audio: not an audio file that ffmpeg can read", "could not read this recording"],
  ])("explains the worker's error %j", async (error, expected) => {
    get.mockResolvedValue({ data: { status: "FAILED", error } });
    const body = await (await status("abc")).json();
    expect(body.error).toContain(expected);
    expect(body.error).not.toMatch(/app|ffmpeg/);
  });

  it.each(["", "../../other/run", "a b"])("refuses the id %j", async (id) => {
    expect((await status(id)).status).toBe(400);
    expect(get).not.toHaveBeenCalled();
  });
});

describe("training routes", () => {
  const metrics = async () => {
    const { GET } = await import("@/app/api/metrics/route.live");
    return GET(new Request("http://localhost/api/metrics"));
  };
  const download = async (file: string) => {
    const { GET } = await import("@/app/api/download/route.live");
    return GET(new Request(`http://localhost/api/download?file=${file}`));
  };

  it("answer 404 with a message when no server is configured", async () => {
    vi.stubEnv("TRAINING_METRICS_URL", "");
    for (const res of [await metrics(), await download("checkpoint.th")]) {
      expect(res.status).toBe(404);
      expect((await res.json()).error).toContain("not configured");
    }
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("send the token as a header and pass the answer on", async () => {
    vi.stubEnv("TRAINING_METRICS_URL", "https://trainer.example/");
    vi.stubEnv("TRAINING_METRICS_TOKEN", "secret");
    fetchMock.mockResolvedValue(Response.json({ status: "training" }));
    expect(await (await metrics()).json()).toEqual({ status: "training" });
    expect(fetchMock).toHaveBeenCalledWith(
      "https://trainer.example/api/metrics",
      expect.objectContaining({ headers: { Authorization: "Bearer secret" } })
    );
  });

  it("only offer the known files for download", async () => {
    vi.stubEnv("TRAINING_METRICS_URL", "https://trainer.example");
    fetchMock.mockResolvedValue(new Response("weights"));
    expect((await download("../../etc/passwd")).status).toBe(400);
    const res = await download("checkpoint.th");
    expect(res.headers.get("content-disposition")).toContain("checkpoint.th");
    expect(await res.text()).toBe("weights");
  });

  it("hide the reason when the server does not answer", async () => {
    vi.stubEnv("TRAINING_METRICS_URL", "https://trainer.example");
    fetchMock.mockRejectedValue(new Error("connect ECONNREFUSED 203.0.113.7"));
    const res = await metrics();
    expect(res.status).toBe(502);
    expect(await res.text()).not.toContain("203.0.113.7");
  });
});
