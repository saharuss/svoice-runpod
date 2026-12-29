// What the visitor reads when RunPod marks a job as failed. The worker's own text
// stays in the server log, because it can contain paths and tracebacks.

const KNOWN_ERRORS: [start: string, message: string][] = [
  // Both texts come from handler.py.
  ["Model not loaded", "The GPU worker has no separation model loaded. This has nothing to do with your recording."],
  ["Failed to load audio", "The worker could not read this recording. Please try another file."],
];

export function describeJobError(error: unknown): string {
  const known =
    typeof error === "string" && KNOWN_ERRORS.find(([start]) => error.startsWith(start));
  return known ? known[1] : "The worker could not process this recording.";
}
