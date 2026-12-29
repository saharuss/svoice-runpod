import { describe, expect, it } from "vitest";
import { clientAddress, createRateLimiter } from "@/lib/server/rate-limit";

describe("createRateLimiter", () => {
  it("lets the limit through, then names the wait", () => {
    const limiter = createRateLimiter({ limit: 2, windowMs: 10_000 });
    expect(limiter.check("a", 0)).toBeNull();
    expect(limiter.check("a", 1_000)).toBeNull();
    expect(limiter.check("a", 4_000)).toBe(6);
  });

  it("counts every client separately", () => {
    const limiter = createRateLimiter({ limit: 1, windowMs: 10_000 });
    expect(limiter.check("a", 0)).toBeNull();
    expect(limiter.check("b", 0)).toBeNull();
    expect(limiter.check("a", 1)).not.toBeNull();
  });

  it("starts again when the window is over", () => {
    const limiter = createRateLimiter({ limit: 1, windowMs: 10_000 });
    limiter.check("a", 0);
    expect(limiter.check("a", 9_999)).toBe(1);
    expect(limiter.check("a", 10_000)).toBeNull();
  });

  it("drops the oldest client when its memory is full", () => {
    const limiter = createRateLimiter({ limit: 1, windowMs: 10_000, maxClients: 2 });
    limiter.check("a", 0);
    limiter.check("b", 1);
    limiter.check("c", 2);
    expect(limiter.check("b", 3)).not.toBeNull();
    expect(limiter.check("a", 3)).toBeNull();
  });
});

describe("clientAddress", () => {
  it("takes the first forwarded address", () => {
    const headers = new Headers({ "x-forwarded-for": "203.0.113.7, 198.51.100.1" });
    expect(clientAddress(headers)).toBe("203.0.113.7");
  });

  it("puts requests without the header together", () => {
    expect(clientAddress(new Headers())).toBe("unknown");
  });
});
