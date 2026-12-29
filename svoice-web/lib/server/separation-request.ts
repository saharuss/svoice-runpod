import { RequestError } from "@/lib/server/http";
import {
  describeSizeProblem,
  MAX_IDENTITIES,
  MAX_IDENTITY_NAME_LENGTH,
} from "@/lib/upload-limit";
import { isRecord, type IdentityPayload } from "@/lib/worker";

// The checkpoint works at this rate. The worker resamples to it.
const MODEL_SAMPLE_RATE = 16_000;

export interface SeparationInput {
  audio_base64: string;
  sample_rate: number;
  identities?: IdentityPayload[];
}

/** True when the first bytes are those of a WAV, FLAC, MP3 or M4A file. */
export function isSupportedAudio(head: Uint8Array): boolean {
  const ascii = (from: number, to: number) =>
    String.fromCharCode(...head.subarray(from, to));
  return (
    (ascii(0, 4) === "RIFF" && ascii(8, 12) === "WAVE") ||
    ascii(0, 4) === "fLaC" ||
    ascii(0, 3) === "ID3" ||
    (head[0] === 0xff && (head[1] & 0xe0) === 0xe0) || // MP3 without a tag
    ascii(4, 8) === "ftyp" // MP4 container: M4A
  );
}

function decodedSize(base64: string): number {
  const padding = base64.endsWith("==") ? 2 : base64.endsWith("=") ? 1 : 0;
  return (base64.length / 4) * 3 - padding;
}

function readAudio(value: unknown, what: string): { base64: string; bytes: number } {
  if (typeof value !== "string" || value === "") {
    throw new RequestError(400, `${what} is missing.`);
  }
  if (value.length % 4 !== 0 || !/^[A-Za-z0-9+/]+={0,2}$/.test(value)) {
    throw new RequestError(400, `${what} is not valid base64.`);
  }
  if (!isSupportedAudio(Buffer.from(value.slice(0, 16), "base64"))) {
    throw new RequestError(415, `${what} is not a WAV, MP3, M4A or FLAC file.`);
  }
  return { base64: value, bytes: decodedSize(value) };
}

/** Checks a request body and builds the worker's input from it. */
export function parseSeparationRequest(body: string): SeparationInput {
  let json: unknown;
  try {
    json = JSON.parse(body);
  } catch {
    json = null;
  }
  if (!isRecord(json)) throw new RequestError(400, "The request is not a JSON object.");

  const recording = readAudio(json.audio_base64, "The recording");

  const rawIdentities = json.identities ?? [];
  if (!Array.isArray(rawIdentities) || rawIdentities.length > MAX_IDENTITIES) {
    throw new RequestError(400, `Send at most ${MAX_IDENTITIES} voice identities.`);
  }
  const identities = rawIdentities.map((entry: unknown) => {
    const name = isRecord(entry) && typeof entry.name === "string" ? entry.name.trim() : "";
    if (!isRecord(entry) || name === "" || name.length > MAX_IDENTITY_NAME_LENGTH) {
      throw new RequestError(
        400,
        `Every voice identity needs a name of at most ${MAX_IDENTITY_NAME_LENGTH} characters.`
      );
    }
    return { name, ...readAudio(entry.audio_base64, "A voice identity clip") };
  });

  const sizeProblem = describeSizeProblem(
    recording.bytes,
    identities.map((identity) => identity.bytes)
  );
  if (sizeProblem) throw new RequestError(413, sizeProblem);

  return {
    audio_base64: recording.base64,
    sample_rate: MODEL_SAMPLE_RATE,
    ...(identities.length > 0 && {
      identities: identities.map(({ name, base64 }) => ({ name, audio_base64: base64 })),
    }),
  };
}
