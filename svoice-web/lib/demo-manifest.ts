// Reads public/demo/manifest.json. The format is described in README.md.
import { isRecord } from "@/lib/worker";

export interface DemoTrack {
  index: number;
  file: string;
  rms_db: number;
  active_ratio: number;
  is_main: boolean;
}

export interface DemoSample {
  id: string;
  title: string;
  mixture: string;
  seconds: number;
  speakers_in_mixture: number;
  tracks: DemoTrack[];
}

export interface DemoManifest {
  model: {
    name: string;
    speakers: number;
    sample_rate: number;
    parameters_millions: number;
    note: string;
  };
  generated: string | null;
  samples: DemoSample[];
}

function fail(where: string, expected: string): never {
  throw new Error(`demo manifest: ${where} must be ${expected}`);
}

function object(value: unknown, where: string): Record<string, unknown> {
  return isRecord(value) ? value : fail(where, "an object");
}

function list(value: unknown, where: string): unknown[] {
  return Array.isArray(value) ? value : fail(where, "a list");
}

function text(value: unknown, where: string): string {
  return typeof value === "string" && value.trim() !== ""
    ? value
    : fail(where, "a non-empty string");
}

function finite(value: unknown, where: string): number {
  return typeof value === "number" && Number.isFinite(value)
    ? value
    : fail(where, "a finite number");
}

function positive(value: unknown, where: string): number {
  const n = finite(value, where);
  return n > 0 ? n : fail(where, "greater than 0");
}

function count(value: unknown, where: string): number {
  const n = positive(value, where);
  return Number.isInteger(n) ? n : fail(where, "a whole number");
}

function ratio(value: unknown, where: string): number {
  const n = finite(value, where);
  return n >= 0 && n <= 1 ? n : fail(where, "between 0 and 1");
}

function flag(value: unknown, where: string): boolean {
  return typeof value === "boolean" ? value : fail(where, "true or false");
}

// Paths are relative to public/, so that the base path can be put in front.
function demoPath(value: unknown, where: string): string {
  const path = text(value, where);
  const safe = /^demo\/[\w-]+(\/[\w-]+)*\.\w+$/.test(path);
  return safe ? path : fail(where, 'a path such as "demo/<id>/mixture.m4a"');
}

function unique(values: (string | number)[], where: string): void {
  if (new Set(values).size !== values.length) fail(where, "unique");
}

function parseTrack(value: unknown, where: string): DemoTrack {
  const track = object(value, where);
  return {
    index: count(track.index, `${where}.index`),
    file: demoPath(track.file, `${where}.file`),
    rms_db: finite(track.rms_db, `${where}.rms_db`),
    active_ratio: ratio(track.active_ratio, `${where}.active_ratio`),
    is_main: flag(track.is_main, `${where}.is_main`),
  };
}

function parseSample(value: unknown, where: string): DemoSample {
  const sample = object(value, where);
  const tracks = list(sample.tracks, `${where}.tracks`).map((track, i) =>
    parseTrack(track, `${where}.tracks[${i}]`)
  );
  if (tracks.length === 0) fail(`${where}.tracks`, "a list with at least one track");
  unique(tracks.map((track) => track.index), `${where}.tracks[].index`);
  return {
    id: text(sample.id, `${where}.id`),
    title: text(sample.title, `${where}.title`),
    mixture: demoPath(sample.mixture, `${where}.mixture`),
    seconds: positive(sample.seconds, `${where}.seconds`),
    speakers_in_mixture: count(sample.speakers_in_mixture, `${where}.speakers_in_mixture`),
    tracks,
  };
}

/** Throws an error that names the field when the manifest is not usable. */
export function parseManifest(value: unknown): DemoManifest {
  const root = object(value, "the file");
  const model = object(root.model, "model");
  const samples = list(root.samples, "samples").map((sample, i) =>
    parseSample(sample, `samples[${i}]`)
  );
  unique(samples.map((sample) => sample.id), "samples[].id");

  // The placeholder has no samples and therefore no date.
  const generated =
    samples.length === 0 && root.generated === null
      ? null
      : text(root.generated, "generated");
  if (generated !== null && !/^\d{4}-\d{2}-\d{2}$/.test(generated)) {
    fail("generated", "a date such as 2026-01-31");
  }

  return {
    model: {
      name: text(model.name, "model.name"),
      speakers: count(model.speakers, "model.speakers"),
      sample_rate: count(model.sample_rate, "model.sample_rate"),
      parameters_millions: positive(model.parameters_millions, "model.parameters_millions"),
      note: text(model.note, "model.note"),
    },
    generated,
    samples,
  };
}
