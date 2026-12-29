"use client";

import { useState } from "react";
import { Info } from "lucide-react";
import { ModelCredit } from "@/components/model-credit";
import { SampleCard } from "@/components/sample-card";
import { TrackCard } from "@/components/track-card";
import { TrackGroups } from "@/components/track-groups";
import { withBasePath } from "@/lib/base-path";
import type { DemoManifest, DemoTrack } from "@/lib/demo-manifest";

const REPO_URL = "https://github.com/saharuss/svoice-runpod";
const SETUP_URL = `${REPO_URL}/blob/main/svoice-web/README.md#run-it-with-your-own-gpu-endpoint`;

/** The model's output scale is arbitrary, so only the difference between tracks means something. */
function describeLevel(track: DemoTrack, tracks: DemoTrack[]): string {
  const below = Math.max(...tracks.map((other) => other.rms_db)) - track.rms_db;
  return below === 0 ? "Loudest track" : `${below.toFixed(1)} dB below the loudest track`;
}

export function RecordedDemo({ manifest }: { manifest: DemoManifest }) {
  const { model, generated, samples } = manifest;
  const [selectedId, setSelectedId] = useState(samples[0]?.id);
  const selected = samples.find((sample) => sample.id === selectedId);

  return (
    <div className="relative min-h-screen overflow-hidden">
      {/* Background Orbs */}
      <div className="absolute top-0 left-0 w-96 h-96 bg-purple-600/20 rounded-full blur-3xl -translate-x-1/2 -translate-y-1/2" />
      <div className="absolute bottom-0 right-0 w-96 h-96 bg-blue-600/20 rounded-full blur-3xl translate-x-1/2 translate-y-1/2" />

      <main className="relative z-10 mx-auto w-full max-w-3xl p-6 sm:py-24 space-y-12">
        <header className="text-center space-y-4">
          <h1 className="text-5xl font-bold tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-purple-400">
            svoice
          </h1>
          <p className="text-lg text-white/60">Speaker voice separation</p>
        </header>

        <div className="glass rounded-2xl p-5 flex items-start gap-3 text-sm text-white/70 leading-relaxed">
          <Info className="w-5 h-5 mt-0.5 shrink-0 text-purple-400" />
          <div className="space-y-2">
            <p>
              <strong className="font-semibold text-white/90">This is a recorded demo.</strong>{" "}
              The tracks were produced offline by the same model code. Live
              separation needs your own GPU endpoint:{" "}
              <a href={SETUP_URL} className="text-purple-300 underline hover:text-purple-200">
                how to set one up
              </a>
              .
            </p>
            <p className="text-white/50">
              Upload and voice identities are switched off here because both need
              the GPU worker.
            </p>
          </div>
        </div>

        <section className="space-y-6">
          <header className="text-center space-y-3">
            <h2 className="text-3xl font-bold tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-purple-400 to-blue-400">
              Sample Audio
            </h2>
            {samples.length > 0 ? (
              <p className="text-base text-white/50">
                Listen to a mixture, then to the tracks the model made from it
              </p>
            ) : (
              <p className="text-base text-white/50">
                No recorded samples are bundled with this build yet.
              </p>
            )}
          </header>
          {samples.length > 0 && (
            <div className="grid gap-4 sm:grid-cols-2">
              {samples.map((sample) => (
                <SampleCard
                  key={sample.id}
                  title={sample.title}
                  detail={`${sample.speakers_in_mixture} speakers • ${sample.seconds.toFixed(1)} s • Mixed audio`}
                  src={withBasePath(sample.mixture)}
                  actionLabel={sample.id === selectedId ? "Tracks Shown Below" : "Show Separated Tracks"}
                  onAction={() => setSelectedId(sample.id)}
                  selected={sample.id === selectedId}
                />
              ))}
            </div>
          )}
        </section>

        {selected && (
          <section aria-label={`Separated tracks: ${selected.title}`} className="space-y-6">
            <p className="text-center text-white/50">
              {selected.title}: {selected.speakers_in_mixture} speakers in the
              mixture, {selected.tracks.length} tracks from the model,{" "}
              {selected.tracks.filter((track) => track.is_main).length} loud enough
              to count as a main voice
            </p>
            <TrackGroups
              key={selected.id}
              tracks={selected.tracks}
              renderTrack={(track) => (
                <TrackCard
                  key={track.index}
                  number={track.index}
                  title={`Track ${track.index}`}
                  detail={`${describeLevel(track, selected.tracks)} • Active ${Math.round(track.active_ratio * 100)}% of the time`}
                  isMain={track.is_main}
                  src={withBasePath(track.file)}
                  downloadName={track.file.split("/").slice(1).join("_")}
                />
              )}
            />
          </section>
        )}

        <footer className="pt-8 border-t border-white/10 text-center text-sm text-white/40 space-y-2">
          <p>
            Model: {model.name}, {model.speakers} output tracks,{" "}
            {model.parameters_millions} M parameters, {model.sample_rate / 1000} kHz.{" "}
            {model.note}
            {generated && ` Tracks generated on ${generated}.`}
          </p>
          <ModelCredit />
          <a href={REPO_URL} className="inline-block hover:text-purple-400 transition-colors">
            Source code
          </a>
        </footer>
      </main>
    </div>
  );
}
