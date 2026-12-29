import type { JobState, JobStatus } from "@/lib/worker";

export const POLL_INTERVAL_MS = 2_000;

// On a cold start the worker loads four models before the job begins, and may
// have to pull its image first, so the page waits ten minutes. RunPod keeps a finished result for 30 minutes.
export const JOB_TIMEOUT_MS = 10 * 60 * 1_000;

// One dropped status request should not throw away a running GPU job.
const MAX_FAILED_CHECKS = 3;

export class JobError extends Error {}

interface WaitOptions {
  getStatus: () => Promise<JobStatus>;
  onState: (state: JobState) => void;
  signal?: AbortSignal;
  timeoutMs?: number;
  intervalMs?: number;
  now?: () => number;
  sleep?: (ms: number) => Promise<void>;
}

const defaultSleep = (ms: number) =>
  new Promise<void>((resolve) => setTimeout(resolve, ms));

/** Polls until the job ends, and returns the worker's output. */
export async function waitForJob({
  getStatus,
  onState,
  signal,
  timeoutMs = JOB_TIMEOUT_MS,
  intervalMs = POLL_INTERVAL_MS,
  now = Date.now,
  sleep = defaultSleep,
}: WaitOptions): Promise<unknown> {
  const deadline = now() + timeoutMs;
  let failedChecks = 0;
  let lastState: JobState = "IN_QUEUE";

  while (now() < deadline) {
    signal?.throwIfAborted();

    let job: JobStatus | null = null;
    try {
      job = await getStatus();
      failedChecks = 0;
    } catch (err) {
      signal?.throwIfAborted();
      failedChecks += 1;
      if (failedChecks >= MAX_FAILED_CHECKS) throw err;
    }

    if (job) {
      switch (job.status) {
        case "COMPLETED":
          return job.output;
        case "FAILED":
          throw new JobError(job.error ?? "The worker could not process this recording.");
        case "CANCELLED":
          throw new JobError("The job was cancelled before it finished.");
        case "TIMED_OUT":
          throw new JobError("The GPU endpoint gave up on this job. Please try again.");
        default:
          lastState = job.status;
          onState(job.status);
      }
    }

    await sleep(intervalMs);
  }

  const minutes = Math.round(timeoutMs / 60_000);
  throw new JobError(
    lastState === "IN_QUEUE"
      ? `No GPU worker picked up the job within ${minutes} minutes. Please try again later.`
      : `The worker did not finish within ${minutes} minutes. Please try a shorter recording.`
  );
}
