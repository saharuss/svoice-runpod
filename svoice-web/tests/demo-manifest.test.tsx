import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { RecordedDemo } from "@/components/recorded-demo";
import { parseManifest } from "@/lib/demo-manifest";
import { loadDemoManifest } from "@/lib/server/load-demo-manifest";

const track = (index: number, is_main: boolean) => ({
  index,
  file: `demo/two/track-${index}.m4a`,
  rms_db: -23.4,
  active_ratio: 0.8,
  is_main,
});

const sample = {
  id: "two",
  title: "Two speakers",
  mixture: "demo/two/mixture.m4a",
  seconds: 5.5,
  speakers_in_mixture: 2,
  tracks: [track(1, true), track(2, false)],
};

const good = {
  model: { name: "SWave", speakers: 7, sample_rate: 16000, parameters_millions: 7.64, note: "Not included." },
  generated: "2026-01-31",
  samples: [sample],
};

const withSample = (change: object) => ({ ...good, samples: [{ ...sample, ...change }] });

describe("parseManifest", () => {
  it("returns a good manifest unchanged", () => {
    expect(parseManifest(good)).toEqual(good);
  });

  it("accepts a placeholder without samples or date", () => {
    expect(parseManifest({ ...good, generated: null, samples: [] }).samples).toEqual([]);
  });

  it.each<[string, unknown, string]>([
    ["a list instead of an object", [], "the file"],
    ["no model", { ...good, model: undefined }, "model"],
    ["samples without a date", { ...good, generated: null }, "generated"],
    ["a date in another format", { ...good, generated: "31.01.2026" }, "generated"],
    ["samples that are not a list", { ...good, samples: {} }, "samples"],
    ["two samples with one id", { ...good, samples: [sample, sample] }, "samples[].id"],
    ["a sample without tracks", withSample({ tracks: [] }), "samples[0].tracks"],
    ["two tracks with one index", withSample({ tracks: [track(1, true), track(1, false)] }), "index"],
    ["a path outside demo/", withSample({ mixture: "demo/../secret.wav" }), "samples[0].mixture"],
    ["an absolute URL", withSample({ mixture: "https://example.com/a.wav" }), "samples[0].mixture"],
    ["a share over 1", withSample({ tracks: [{ ...track(1, true), active_ratio: 80 }] }), "active_ratio"],
    ["a level that is not a number", withSample({ tracks: [{ ...track(1, true), rms_db: null }] }), "rms_db"],
    ["is_main as a string", withSample({ tracks: [{ ...track(1, true), is_main: "yes" }] }), "is_main"],
  ])("refuses %s and names the field", (_, value, field) => {
    expect(() => parseManifest(value)).toThrow(field);
  });
});

describe("loadDemoManifest", () => {
  it("accepts the manifest in this repo", async () => {
    const manifest = await loadDemoManifest();
    expect(manifest.model.speakers).toBe(7);
    expect(manifest.samples.map((s) => s.tracks.length)).toEqual([7, 7, 7, 7]);
  });

  it("stops the build when an audio file is missing", async () => {
    const dir = await mkdtemp(path.join(tmpdir(), "demo-manifest-"));
    try {
      await mkdir(path.join(dir, "demo", "two"), { recursive: true });
      await writeFile(path.join(dir, "demo", "manifest.json"), JSON.stringify(good));
      await writeFile(path.join(dir, "demo", "two", "mixture.m4a"), "");
      await expect(loadDemoManifest(dir)).rejects.toThrow("public/demo/two/track-1.m4a");
    } finally {
      await rm(dir, { recursive: true });
    }
  });
});

describe("RecordedDemo", () => {
  it("says so when there are no samples", () => {
    const manifest = parseManifest({ ...good, generated: null, samples: [] });
    const html = renderToStaticMarkup(<RecordedDemo manifest={manifest} />);
    expect(html).toContain("This is a recorded demo.");
    expect(html).toContain("No recorded samples are bundled");
    expect(html).not.toContain("<audio");
  });

  it("shows levels relative to the loudest track", () => {
    const tracks = [{ ...track(1, true), rms_db: 31.1 }, { ...track(2, true), rms_db: 27.9 }];
    const html = renderToStaticMarkup(<RecordedDemo manifest={parseManifest(withSample({ tracks }))} />);
    expect(html).toContain("Loudest track");
    expect(html).toContain("3.2 dB below the loudest track");
  });

  it("credits the authors of the model and names the licence", () => {
    const html = renderToStaticMarkup(<RecordedDemo manifest={parseManifest(good)} />);
    expect(html).toContain("Nachmani");
    expect(html).toContain('href="https://github.com/facebookresearch/svoice"');
    expect(html).toContain("CC BY-NC-SA 4.0");
  });

  it("puts the base path in front of every audio file", () => {
    vi.stubEnv("NEXT_PUBLIC_BASE_PATH", "/svoice-runpod");
    const html = renderToStaticMarkup(<RecordedDemo manifest={parseManifest(good)} />);
    expect(html).toContain('<audio src="/svoice-runpod/demo/two/mixture.m4a"');
    expect(html).toContain('<audio src="/svoice-runpod/demo/two/track-1.m4a"');
    expect(html).not.toContain('src="demo/');
  });
});
