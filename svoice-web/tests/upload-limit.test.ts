import { describe, expect, it } from "vitest";
import {
  base64Length,
  describeSizeProblem,
  formatMegabytes,
  MAX_AUDIO_BYTES,
  MAX_BODY_BYTES,
  MAX_IDENTITIES,
  MAX_IDENTITY_NAME_LENGTH,
  maxRawBytes,
} from "@/lib/upload-limit";

describe("upload limit", () => {
  it("knows how long base64 text gets", () => {
    for (const n of [0, 1, 2, 3, 4, 1000]) {
      expect(base64Length(n)).toBe(Buffer.alloc(n).toString("base64").length);
    }
  });

  it("is the number the page shows", () => {
    expect(formatMegabytes(MAX_AUDIO_BYTES)).toBe("3.3 MB");
  });

  it("keeps the largest allowed request inside the platform limit", () => {
    // Worst case: every identity slot used, long names, three bytes per letter.
    const name = "\u4e2d".repeat(MAX_IDENTITY_NAME_LENGTH);
    const clip = 30_001;
    const recording = MAX_AUDIO_BYTES - MAX_IDENTITIES * clip;
    const body = JSON.stringify({
      audio_base64: "A".repeat(base64Length(recording)),
      identities: Array.from({ length: MAX_IDENTITIES }, () => ({
        name,
        audio_base64: "A".repeat(base64Length(clip)),
      })),
    });
    expect(describeSizeProblem(recording, Array(MAX_IDENTITIES).fill(clip))).toBeNull();
    expect(Buffer.byteLength(body)).toBeLessThanOrEqual(MAX_BODY_BYTES);
  });

  it("never returns a negative limit", () => {
    expect(maxRawBytes(100, 5_000)).toBe(0);
  });

  it("accepts the exact limit and refuses one byte more", () => {
    expect(describeSizeProblem(MAX_AUDIO_BYTES)).toBeNull();
    expect(describeSizeProblem(MAX_AUDIO_BYTES + 1)).toContain("3.3 MB");
  });

  it("counts the identity clips", () => {
    expect(describeSizeProblem(MAX_AUDIO_BYTES - 10, [5, 5])).toBeNull();
    expect(describeSizeProblem(MAX_AUDIO_BYTES - 10, [5, 6])).toContain("together");
  });
});
