// A fixed-window counter per client address, kept in memory.
//
// This slows down one careless or impatient visitor. It is not a spending
// limit: a serverless host runs several instances, each with its own counters,
// and a counter is lost when its instance stops. Whoever runs a public
// deployment should also cap the workers on the RunPod endpoint, or put the
// limit in a shared store.

interface Window {
  count: number;
  resetsAt: number;
}

export interface RateLimiter {
  /** Null when the request may go on, otherwise the seconds to wait. */
  check(client: string, now?: number): number | null;
}

export function createRateLimiter(options: {
  limit: number;
  windowMs: number;
  maxClients?: number;
}): RateLimiter {
  const { limit, windowMs, maxClients = 10_000 } = options;
  const windows = new Map<string, Window>();

  return {
    check(client, now = Date.now()) {
      const current = windows.get(client);
      if (current && current.resetsAt > now) {
        if (current.count >= limit) {
          return Math.ceil((current.resetsAt - now) / 1000);
        }
        current.count += 1;
        return null;
      }

      // Re-inserting keeps the map ordered by expiry, so the entries to drop
      // are always at the front.
      windows.delete(client);
      for (const [key, window] of windows) {
        if (window.resetsAt > now && windows.size < maxClients) break;
        windows.delete(key);
      }
      windows.set(client, { count: 1, resetsAt: now + windowMs });
      return null;
    },
  };
}

/**
 * Vercel overwrites x-forwarded-for, so the first entry is the visitor there.
 * Behind another proxy the header is only as reliable as that proxy makes it.
 * Requests without the header share one counter.
 */
export function clientAddress(headers: Headers): string {
  return headers.get("x-forwarded-for")?.split(",")[0].trim() || "unknown";
}
