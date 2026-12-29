import { access, readFile } from "node:fs/promises";
import path from "node:path";
import { parseManifest, type DemoManifest } from "@/lib/demo-manifest";

/** Runs at build time, so a bad manifest or a missing file stops the build. */
export async function loadDemoManifest(
  publicDir = path.join(process.cwd(), "public")
): Promise<DemoManifest> {
  const raw = await readFile(path.join(publicDir, "demo", "manifest.json"), "utf8");
  const manifest = parseManifest(JSON.parse(raw));

  const files = manifest.samples.flatMap((sample) => [
    sample.mixture,
    ...sample.tracks.map((track) => track.file),
  ]);
  for (const file of files) {
    try {
      await access(path.join(publicDir, file));
    } catch {
      throw new Error(`demo manifest: public/${file} does not exist`);
    }
  }
  return manifest;
}
