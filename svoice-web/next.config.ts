import type { NextConfig } from "next";

// The same source builds two sites.
//
//   live (default)   upload page, /dev and the API routes; needs a Node server.
//   recorded demo    one static page that plays bundled files; no server.
//
// A static export cannot contain Route Handlers that read the request, so the
// files that need a server are named *.live.ts(x) and the page that replaces
// them is app/page.demo.tsx. pageExtensions decides which set Next.js sees.
const isRecordedDemo = process.env.NEXT_PUBLIC_DEMO_MODE === "recorded";

const nextConfig: NextConfig = {
  // Next.js wants undefined, not an empty string, when there is no base path.
  basePath: process.env.NEXT_PUBLIC_BASE_PATH || undefined,
  pageExtensions: isRecordedDemo
    ? ["demo.tsx", "tsx", "ts"]
    : ["live.tsx", "live.ts", "tsx", "ts"],
  output: isRecordedDemo ? "export" : undefined,
};

export default nextConfig;
