import { describe, expect, it, vi } from "vitest";
import { waitForJob } from "@/lib/wait-for-job";
import type { JobState, JobStatus } from "@/lib/worker";

/** Runs waitForJob against a list of answers and a clock that sleep() moves. */
function run(answers: (JobStatus | Error)[], signal?: AbortSignal) {
  let time = 0;
  const states: JobState[] = [];
  const getStatus = vi.fn(async () => {
    const answer = answers.length > 1 ? answers.shift()! : answers[0];
    if (answer instanceof Error) throw answer;
    return answer;
  });
  const result = waitForJob({
    getStatus,
    signal,
    onState: (state) => states.push(state),
    now: () => time,
    sleep: async (ms) => {
      time += ms;
    },
  });
  return { result, states, getStatus, elapsed: () => time };
}

describe("waitForJob", () => {
  it("waits through a cold start of several minutes", async () => {
    const queued = Array<JobStatus>(150).fill({ status: "IN_QUEUE" }); // 5 minutes
    const { result, states, elapsed } = run([
      ...queued,
      { status: "IN_PROGRESS" },
      { status: "COMPLETED", output: "tracks" },
    ]);
    await expect(result).resolves.toBe("tracks");
    expect(elapsed()).toBeGreaterThan(120_000);
    expect(states[0]).toBe("IN_QUEUE");
    expect(states.at(-1)).toBe("IN_PROGRESS");
  });

  it("gives up after ten minutes and says what the job was doing", async () => {
    await expect(run([{ status: "IN_QUEUE" }]).result).rejects.toThrow(/No GPU worker.*10 minutes/);
    await expect(run([{ status: "IN_PROGRESS" }]).result).rejects.toThrow(/did not finish.*10 minutes/);
  });

  it.each(["FAILED", "CANCELLED", "TIMED_OUT"] as const)("stops on %s", async (status) => {
    const { result, getStatus } = run([{ status }]);
    await expect(result).rejects.toThrow();
    expect(getStatus).toHaveBeenCalledTimes(1);
  });

  it("survives a dropped status request, but not three in a row", async () => {
    const lost = new Error("network");
    await expect(
      run([lost, lost, { status: "IN_PROGRESS" }, lost, { status: "COMPLETED", output: 1 }]).result
    ).resolves.toBe(1);
    await expect(run([lost]).result).rejects.toThrow("network");
  });

  it("stops when the visitor moves on", async () => {
    const { result, getStatus } = run([{ status: "IN_QUEUE" }], AbortSignal.abort());
    await expect(result).rejects.toThrow();
    expect(getStatus).not.toHaveBeenCalled();
  });
});
