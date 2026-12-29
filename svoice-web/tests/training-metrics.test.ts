import { expect, it } from "vitest";
import { isTrainingMetrics, lineSegments, lossRange } from "@/lib/training-metrics";

it("keeps a negative loss inside the chart", () => {
  const { min, max } = lossRange([
    { train: -4, valid: -3 },
    { train: -12, valid: -10 },
  ]);
  expect(min).toBeLessThan(-12);
  expect(max).toBeGreaterThan(-3);
});

it("still has a range when every value is the same", () => {
  const { min, max } = lossRange([{ train: 2, valid: 2 }]);
  expect(max).toBeGreaterThan(min);
});

it("leaves a diverged epoch out of the range", () => {
  const good = [
    { train: -12, valid: -10 },
    { train: -11, valid: -9.9 },
  ];
  expect(lossRange([good[0], { train: null, valid: null }, good[1]])).toEqual(lossRange(good));
  const { min, max } = lossRange([{ train: null, valid: null }]);
  expect(max).toBeGreaterThan(min);
});

it("breaks the line at a diverged epoch", () => {
  expect(lineSegments([null, 3, 2, null, 0, null])).toEqual([
    [[1, 3], [2, 2]],
    [[4, 0]],
  ]);
  expect(lineSegments([null])).toEqual([]);
});

it("does not take an error message for figures", () => {
  expect(isTrainingMetrics({ error: "The training server did not answer." })).toBe(false);
});
