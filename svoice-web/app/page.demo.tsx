import { RecordedDemo } from "@/components/recorded-demo";
import { loadDemoManifest } from "@/lib/server/load-demo-manifest";

// Replaces page.live.tsx when NEXT_PUBLIC_DEMO_MODE=recorded (next.config.ts).
export default async function DemoPage() {
  return <RecordedDemo manifest={await loadDemoManifest()} />;
}
