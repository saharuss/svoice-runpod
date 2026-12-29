import { describe, expect, it } from "vitest";
import { groupTracks, parseWorkerOutput, type Track } from "@/lib/worker";

const track = (speaker: number, is_main: boolean, words: string[] = []): Track => ({
  speaker,
  is_main,
  audio_base64: "UklGRg==",
  confidence: is_main ? 0.8 : 0.1,
  transcription: {
    text: words.join(" "),
    words: words.map((text, i) => ({ text, start: i, end: i + 1 })),
  },
});

describe("groupTracks", () => {
  it("uses is_main, not the presence of a transcript", () => {
    const { main, other } = groupTracks([track(3, true), track(1, false, ["noise"])]);
    expect(main.map((t) => t.speaker)).toEqual([3]);
    expect(other.map((t) => t.speaker)).toEqual([1]);
  });

  it("keeps every track and its order", () => {
    const tracks = Array.from({ length: 10 }, (_, i) => track(i + 1, i % 2 === 0));
    const { main, other } = groupTracks(tracks);
    expect(main.map((t) => t.speaker)).toEqual([1, 3, 5, 7, 9]);
    expect(other.map((t) => t.speaker)).toEqual([2, 4, 6, 8, 10]);
  });
});

describe("parseWorkerOutput", () => {
  it("accepts the worker's response", () => {
    const output = parseWorkerOutput({
      separated_tracks: [track(1, true)],
      num_speakers: 1,
      main_voices: 1,
      identity_matches: { "0": { name: "Ada", similarity: 0.6 } },
    });
    expect(output?.separated_tracks).toHaveLength(1);
    expect(output?.identity_matches?.["0"].name).toBe("Ada");
  });

  it.each([
    ["nothing", undefined],
    ["an error", { error: "Inference failed" }],
    ["an empty list", { separated_tracks: [] }],
    ["a track without audio", { separated_tracks: [{ speaker: 1, is_main: true, confidence: 1 }] }],
  ])("refuses %s", (_, value) => {
    expect(parseWorkerOutput(value)).toBeNull();
  });
});
