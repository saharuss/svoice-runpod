// Vercel Functions reject request bodies over 4.5 MB with a 413:
// https://vercel.com/docs/functions/limitations#request-body-size
// (RunPod's own /run limit is 10 MB, so Vercel's is the one that binds.)
export const MAX_BODY_BYTES = 4_500_000;

// Room for the JSON around the audio: keys, quotes and identity names.
export const RESERVED_JSON_BYTES = 50_000;

const ROUND_TO = 100_000;

/** Length of the base64 text for a number of raw bytes, padding included. */
export function base64Length(rawBytes: number): number {
  return Math.ceil(rawBytes / 3) * 4;
}

/** Raw bytes that still fit in a JSON body once base64 has added a third. */
export function maxRawBytes(bodyBytes: number, reservedBytes: number): number {
  const raw = Math.floor((bodyBytes - reservedBytes) / 4) * 3;
  return Math.max(0, Math.floor(raw / ROUND_TO) * ROUND_TO);
}

/** Limit for one request: the recording plus all voice identity clips. */
export const MAX_AUDIO_BYTES = maxRawBytes(MAX_BODY_BYTES, RESERVED_JSON_BYTES);

export const MAX_IDENTITIES = 10;
export const MAX_IDENTITY_NAME_LENGTH = 80;

export function formatMegabytes(bytes: number, digits = 1): string {
  return `${(bytes / 1_000_000).toFixed(digits)} MB`;
}

/** Null when the audio fits, otherwise the sentence to show the user. */
export function describeSizeProblem(
  recordingBytes: number,
  identityBytes: number[] = []
): string | null {
  const total = recordingBytes + identityBytes.reduce((sum, n) => sum + n, 0);
  if (total <= MAX_AUDIO_BYTES) return null;

  const limit = formatMegabytes(MAX_AUDIO_BYTES);
  return identityBytes.length > 0
    ? `The recording and the identity clips are ${formatMegabytes(total, 2)} together. The limit for one request is ${limit}.`
    : `This file is ${formatMegabytes(total, 2)}. The limit is ${limit}.`;
}
