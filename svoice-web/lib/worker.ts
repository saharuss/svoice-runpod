// The JSON the GPU worker (handler.py) returns, and a check that it has the
// parts the page depends on.

export interface TimedWord {
  text: string;
  start: number;
  end: number;
}

export interface Transcription {
  text: string;
  words: TimedWord[];
}

export interface Track {
  speaker: number;
  audio_base64: string;
  confidence: number;
  is_main: boolean;
  transcription?: Transcription;
}

export interface IdentityMatch {
  name: string;
  similarity: number;
}

export interface WorkerOutput {
  separated_tracks: Track[];
  /** Keyed by the position of the track in separated_tracks, as a string. */
  identity_matches?: Record<string, IdentityMatch>;
}

export interface IdentityPayload {
  name: string;
  audio_base64: string;
}

// https://docs.runpod.io/serverless/references/job-states
export type JobState =
  | "IN_QUEUE"
  | "IN_PROGRESS"
  | "COMPLETED"
  | "FAILED"
  | "CANCELLED"
  | "TIMED_OUT";

export interface JobStatus {
  status: JobState;
  output?: unknown;
  error?: string;
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isTrack(value: unknown): value is Track {
  return (
    isRecord(value) &&
    typeof value.speaker === "number" &&
    typeof value.audio_base64 === "string" &&
    typeof value.confidence === "number" &&
    typeof value.is_main === "boolean"
  );
}

export function parseWorkerOutput(value: unknown): WorkerOutput | null {
  if (!isRecord(value)) return null;
  const tracks = value.separated_tracks;
  if (!Array.isArray(tracks) || tracks.length === 0 || !tracks.every(isTrack)) {
    return null;
  }
  return {
    separated_tracks: tracks,
    identity_matches: isRecord(value.identity_matches)
      ? (value.identity_matches as Record<string, IdentityMatch>)
      : undefined,
  };
}

/** Splits tracks by the is_main flag and keeps the order inside each group. */
export function groupTracks<T extends { is_main: boolean }>(
  tracks: readonly T[]
): { main: T[]; other: T[] } {
  return {
    main: tracks.filter((track) => track.is_main),
    other: tracks.filter((track) => !track.is_main),
  };
}
