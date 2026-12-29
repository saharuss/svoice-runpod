"use client";

import { useState, useCallback, useRef, useEffect } from "react";
import Link from "next/link";
import { useDropzone, type FileRejection } from "react-dropzone";
import axios from "axios";
import {
  UploadCloud,
  Music,
  Loader2,
  AlertCircle,
  ChevronDown,
  Mail,
  Users,
  UserCheck,
  X,
  Plus,
  PanelRightOpen,
  PanelRightClose,
} from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import { FileAudioPlayer } from "@/components/file-audio-player";
import { ModelCredit } from "@/components/model-credit";
import { SampleCard } from "@/components/sample-card";
import { TrackCard } from "@/components/track-card";
import { TrackGroups } from "@/components/track-groups";
import { withBasePath } from "@/lib/base-path";
import {
  describeSizeProblem,
  formatMegabytes,
  MAX_AUDIO_BYTES,
  MAX_IDENTITIES,
  MAX_IDENTITY_NAME_LENGTH,
} from "@/lib/upload-limit";
import { JobError, waitForJob } from "@/lib/wait-for-job";
import {
  parseWorkerOutput,
  type IdentityMatch,
  type IdentityPayload,
  type JobState,
  type JobStatus,
  type WorkerOutput,
} from "@/lib/worker";

interface VoiceIdentity {
  id: string;
  name: string;
  file: File | null;
}

// ── Sample data ──────────────────────────────────────────────
// Durations are what ffprobe reports for the files in public/samples.
const SAMPLES = [
  { file: "/samples/2people.wav", label: "2 Speakers", duration: "5.0 s" },
  { file: "/samples/4people.wav", label: "4 Speakers", duration: "7.0 s" },
  { file: "/samples/5people.wav", label: "5 Speakers", duration: "7.0 s" },
  { file: "/samples/7people.wav", label: "7 Speakers", duration: "5.6 s" },
];

const AUDIO_EXTENSIONS = [".wav", ".mp3", ".m4a", ".flac"];

function readAsBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve((reader.result as string).split(",")[1] ?? "");
    reader.onerror = () => reject(new JobError(`"${file.name}" could not be read.`));
    reader.readAsDataURL(file);
  });
}

function describeError(err: unknown): string {
  if (err instanceof JobError) return err.message;
  if (axios.isAxiosError<{ error?: unknown }>(err)) {
    // Our own routes answer with { error }. The host's 413 page does not.
    const message = err.response?.data?.error;
    if (typeof message === "string") return message;
    if (err.response?.status === 413) return "The file is too large for the server.";
    return "The server could not be reached. Please try again.";
  }
  return "Something went wrong. Please try again.";
}

function describeProgress(state: JobState | null): string {
  if (state === null) return "Sending the recording.";
  if (state === "IN_QUEUE") {
    return "Waiting for a GPU worker. If none is running, one has to start first, which can take a few minutes.";
  }
  return "The worker is separating the voices.";
}

// ── Track badges ─────────────────────────────────────────────
function ConfidenceBadge({ confidence }: { confidence: number }) {
  const pct = Math.round(confidence * 100);
  let color = "bg-red-500/20 text-red-300 border-red-500/30";
  if (pct >= 60) color = "bg-emerald-500/20 text-emerald-300 border-emerald-500/30";
  else if (pct >= 30) color = "bg-yellow-500/20 text-yellow-300 border-yellow-500/30";

  return (
    <span className={`text-xs font-mono px-2 py-0.5 rounded-full border ${color}`}>
      {pct}%
    </span>
  );
}

function IdentityBadge({ match }: { match: IdentityMatch }) {
  return (
    <span className="text-xs font-medium px-2.5 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/20 flex items-center gap-1">
      <UserCheck className="w-3 h-3" />
      {match.name} • {Math.round(match.similarity * 100)}%
    </span>
  );
}

// ── Main Page ────────────────────────────────────────────────
export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [jobState, setJobState] = useState<JobState | null>(null);
  const [result, setResult] = useState<WorkerOutput | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [shimmer, setShimmer] = useState(false);
  const [identities, setIdentities] = useState<VoiceIdentity[]>([]);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const samplesRef = useRef<HTMLDivElement>(null);
  const heroRef = useRef<HTMLElement>(null);
  const requestRef = useRef<AbortController | null>(null);

  // Stop polling when the page goes away.
  useEffect(() => () => requestRef.current?.abort(), []);

  // A new choice also ends the wait for the previous recording, so that an old
  // result cannot replace what is on the page.
  const selectFile = useCallback((next: File | null) => {
    requestRef.current?.abort();
    setIsProcessing(false);
    setFile(next);
    setResult(null);
    setError(next && describeSizeProblem(next.size));
  }, []);

  const onDrop = useCallback(
    (accepted: File[], rejected: FileRejection[]) => {
      if (accepted.length > 0) selectFile(accepted[0]);
      else if (rejected.length > 0) setError("Please drop one WAV, MP3, M4A or FLAC file.");
    },
    [selectFile]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { "audio/*": AUDIO_EXTENSIONS },
    maxFiles: 1,
  });

  // Handle "Try it" from a sample card
  const handleTrySample = async (sampleUrl: string) => {
    try {
      const resp = await fetch(withBasePath(sampleUrl));
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      const fileName = sampleUrl.split("/").pop() || "sample.wav";
      selectFile(new File([blob], fileName, { type: blob.type }));
      // Trigger shimmer on upload zone
      setShimmer(true);
      setTimeout(() => setShimmer(false), 1500);
    } catch (err) {
      console.error("Failed to load sample:", err);
      setError("The sample could not be loaded.");
    }
    // Scroll back to the upload section, which also shows the error
    heroRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  const scrollToSamples = () => {
    samplesRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  const processAudio = async () => {
    if (!file) return;

    const clips = identities.flatMap(({ name, file: clip }) =>
      clip ? [{ name, clip }] : []
    );
    const sizeProblem = describeSizeProblem(
      file.size,
      clips.map(({ clip }) => clip.size)
    );
    if (sizeProblem) {
      setError(sizeProblem);
      return;
    }

    const controller = new AbortController();
    requestRef.current = controller;
    const { signal } = controller;

    setIsProcessing(true);
    setJobState(null);
    setResult(null);
    setError(null);

    try {
      const audioBase64 = await readAsBase64(file);
      const identityPayloads: IdentityPayload[] = await Promise.all(
        clips.map(async ({ name, clip }) => ({
          name,
          audio_base64: await readAsBase64(clip),
        }))
      );

      const { data: job } = await axios.post<{ id: string }>(
        withBasePath("/api/separate"),
        {
          audio_base64: audioBase64,
          ...(identityPayloads.length > 0 && { identities: identityPayloads }),
        },
        { signal }
      );

      const output = await waitForJob({
        signal,
        onState: setJobState,
        getStatus: async () => {
          const { data } = await axios.get<JobStatus>(withBasePath("/api/status"), {
            params: { id: job.id },
            signal,
          });
          return data;
        },
      });

      const parsed = parseWorkerOutput(output);
      if (!parsed) throw new JobError("The worker finished but returned no tracks.");
      if (!signal.aborted) setResult(parsed);
    } catch (err) {
      if (signal.aborted) return;
      console.error("Separation failed:", err);
      setError(describeError(err));
    } finally {
      if (!signal.aborted) setIsProcessing(false);
    }
  };

  return (
    <div className="snap-container">
      {/* ── Section 1: Hero + Upload + Results ── */}
      <section ref={heroRef} className="snap-section relative overflow-hidden flex flex-col">
        {/* Dev button, only when a training server is configured */}
        {process.env.NEXT_PUBLIC_TRAINING_DASHBOARD === "1" && (
          <Link
            href="/dev"
            className="fixed top-4 left-4 z-50 flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white/[0.06] hover:bg-white/[0.12] border border-white/[0.08] text-[11px] font-medium text-white/50 hover:text-white/80 transition-all backdrop-blur-sm"
          >
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="16 18 22 12 16 6" /><polyline points="8 6 2 12 8 18" /></svg>
            Dev
          </Link>
        )}
        {/* Background Orbs */}
        <div className="absolute top-0 left-0 w-96 h-96 bg-purple-600/20 rounded-full blur-3xl -translate-x-1/2 -translate-y-1/2" />
        <div className="absolute bottom-0 right-0 w-96 h-96 bg-blue-600/20 rounded-full blur-3xl translate-x-1/2 translate-y-1/2" />

        <main className="flex-1 flex flex-col items-center justify-center p-6 sm:p-24 relative z-10 overflow-y-auto">
          <div className="w-full max-w-3xl space-y-12">
            <header className="text-center space-y-4">
              <h1
                onClick={() => {
                  selectFile(null);
                  heroRef.current?.scrollIntoView({ behavior: "smooth" });
                }}
                className="text-5xl font-bold tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-purple-400 cursor-pointer hover:opacity-80 transition-opacity"
              >
                svoice
              </h1>
              <p className="text-lg text-white/60">
                Speaker voice separation
              </p>
            </header>

            {/* Upload Zone */}
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              className="space-y-6"
            >
              <div
                {...getRootProps()}
                className={`
                  glass rounded-3xl p-12 text-center cursor-pointer transition-all duration-300 border-2
                  ${isDragActive ? "border-purple-400 bg-purple-400/10 scale-[1.02]" : "border-white/5 hover:border-white/20"}
                  ${file ? "ring-2 ring-purple-500/50" : ""}
                  ${shimmer ? "animate-shimmer" : ""}
                `}
              >
                <input {...getInputProps()} />
                <div className="flex flex-col items-center space-y-4">
                  <div className="p-4 bg-white/5 rounded-full">
                    {file ? (
                      <Music className="w-10 h-10 text-purple-400" />
                    ) : (
                      <UploadCloud className="w-10 h-10 text-white/40" />
                    )}
                  </div>
                  <div className="space-y-2">
                    <p className="text-xl font-medium text-white/90">
                      {file ? file.name : "Drop your audio file here"}
                    </p>
                    <p className="text-sm text-white/40">
                      {file
                        ? formatMegabytes(file.size, 2)
                        : `WAV, MP3, M4A, FLAC • Max ${formatMegabytes(MAX_AUDIO_BYTES)}`}
                    </p>
                  </div>
                  {file && (
                    <div
                      className="mt-2"
                      onClick={(e) => e.stopPropagation()}
                      onKeyDown={(e) => e.stopPropagation()}
                    >
                      <FileAudioPlayer file={file} />
                    </div>
                  )}
                </div>
              </div>

              <div className="flex justify-center">
                <button
                  onClick={processAudio}
                  disabled={!file || isProcessing}
                  className={`
                    px-8 py-3 rounded-full font-medium text-lg transition-all duration-300 flex items-center gap-2
                    ${!file || isProcessing
                      ? "bg-white/5 text-white/20 cursor-not-allowed"
                      : "bg-white text-black hover:scale-105 hover:shadow-[0_0_20px_rgba(255,255,255,0.3)]"
                    }
                  `}
                >
                  {isProcessing ? (
                    <>
                      <Loader2 className="w-5 h-5 animate-spin" />
                      Separating Voices...
                    </>
                  ) : (
                    "Start Separation"
                  )}
                </button>
              </div>
              {isProcessing && (
                <p role="status" className="text-center text-sm text-white/40">
                  {describeProgress(jobState)}
                </p>
              )}
            </motion.div>

            {/* Error */}
            <AnimatePresence>
              {error && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: "auto" }}
                  exit={{ opacity: 0, height: 0 }}
                  className="bg-red-500/10 border border-red-500/20 text-red-200 p-4 rounded-xl flex items-center gap-3"
                >
                  <AlertCircle className="w-5 h-5 shrink-0" />
                  {error}
                </motion.div>
              )}
            </AnimatePresence>

            {/* Results */}
            {result && (
              <TrackGroups
                tracks={result.separated_tracks}
                renderTrack={(track) => {
                  const position = result.separated_tracks.indexOf(track);
                  const match = result.identity_matches?.[String(position)];
                  return (
                    <TrackCard
                      key={track.speaker}
                      number={track.speaker}
                      title={`Speaker ${track.speaker}`}
                      detail={track.is_main ? "Main Voice" : "Background / Noise"}
                      isMain={track.is_main}
                      src={`data:audio/wav;base64,${track.audio_base64}`}
                      downloadName={`speaker_${track.speaker}.wav`}
                      transcription={track.transcription}
                      badges={
                        <>
                          <ConfidenceBadge confidence={track.confidence} />
                          {match && <IdentityBadge match={match} />}
                        </>
                      }
                    />
                  );
                }}
              />
            )}
          </div>
        </main>

        {/* Scroll Down Hint — only when on the landing page */}
        {!result && (
          <button
            onClick={scrollToSamples}
            className="absolute bottom-8 left-1/2 -translate-x-1/2 flex flex-col items-center gap-1 text-white/30 hover:text-white/60 transition-colors z-20 animate-bounce"
          >
            <span className="text-xs font-medium tracking-wider uppercase">
              Samples
            </span>
            <ChevronDown className="w-5 h-5" />
          </button>
        )}
      </section>

      {/* ── Voice Identities Sidebar ── */}
      <AnimatePresence>
        {sidebarOpen && (
          <motion.div
            initial={{ x: 320, opacity: 0 }}
            animate={{ x: 0, opacity: 1 }}
            exit={{ x: 320, opacity: 0 }}
            transition={{ type: "spring", damping: 25, stiffness: 300 }}
            className="fixed right-0 top-0 bottom-0 w-80 glass border-l border-white/10 z-50 flex flex-col"
          >
            <div className="flex items-center justify-between p-4 border-b border-white/10">
              <div className="flex items-center gap-2">
                <Users className="w-5 h-5 text-amber-400" />
                <h3 className="font-semibold text-white/90">Voice Identities</h3>
              </div>
              <button onClick={() => setSidebarOpen(false)} aria-label="Close voice identities" className="p-1.5 rounded-lg hover:bg-white/10 transition-colors">
                <PanelRightClose className="w-4 h-4 text-white/50" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-4 space-y-3">
              {identities.length === 0 && (
                <p className="text-sm text-white/30 text-center py-8">No identities added yet. Add a voice identity to tag separated tracks.</p>
              )}
              {identities.map((ident) => (
                <div key={ident.id} className="glass rounded-xl p-3 border border-white/10 space-y-2">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <div className="w-8 h-8 rounded-full bg-amber-500/20 flex items-center justify-center text-amber-300 text-sm font-bold">
                        {ident.name.charAt(0).toUpperCase()}
                      </div>
                      <div>
                        <p className="text-sm font-medium text-white/80">{ident.name}</p>
                        <p className="text-xs text-white/30">
                          {ident.file ? ident.file.name : "No audio file"}
                        </p>
                      </div>
                    </div>
                    <button
                      onClick={() => setIdentities(prev => prev.filter(i => i.id !== ident.id))}
                      aria-label={`Remove ${ident.name}`}
                      className="p-1 rounded-lg hover:bg-white/10 transition-colors"
                    >
                      <X className="w-3.5 h-3.5 text-white/30" />
                    </button>
                  </div>
                  {ident.file && <FileAudioPlayer file={ident.file} />}
                  {!ident.file && (
                    <label className="block">
                      <input
                        type="file"
                        accept={AUDIO_EXTENSIONS.join(",")}
                        className="hidden"
                        onChange={(e) => {
                          if (e.target.files?.[0]) {
                            const f = e.target.files[0];
                            setIdentities(prev => prev.map(i => i.id === ident.id ? { ...i, file: f } : i));
                          }
                        }}
                      />
                      <span className="text-xs text-amber-400/70 hover:text-amber-400 cursor-pointer transition-colors">+ Upload audio</span>
                    </label>
                  )}
                </div>
              ))}
            </div>

            {/* Add identity form */}
            <div className="p-4 border-t border-white/10">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const form = e.target as HTMLFormElement;
                  const nameInput = form.elements.namedItem("identityName") as HTMLInputElement;
                  const fileInput = form.elements.namedItem("identityFile") as HTMLInputElement;
                  const name = nameInput.value.trim();
                  if (!name || identities.length >= MAX_IDENTITIES) return;
                  const file = fileInput.files?.[0] || null;
                  setIdentities(prev => [...prev, { id: crypto.randomUUID(), name, file }]);
                  nameInput.value = "";
                  fileInput.value = "";
                }}
                className="space-y-3"
              >
                <input
                  name="identityName"
                  type="text"
                  maxLength={MAX_IDENTITY_NAME_LENGTH}
                  placeholder="Name (e.g. Mom, Dad)"
                  className="w-full bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm text-white/80 placeholder-white/30 focus:outline-none focus:border-amber-500/50 transition-colors"
                />
                <input
                  name="identityFile"
                  type="file"
                  accept={AUDIO_EXTENSIONS.join(",")}
                  className="w-full text-xs text-white/40 file:mr-2 file:py-1.5 file:px-3 file:rounded-lg file:border-0 file:text-xs file:font-medium file:bg-white/10 file:text-white/60 hover:file:bg-white/20 file:cursor-pointer file:transition-colors"
                />
                <button
                  type="submit"
                  className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-lg bg-amber-500/20 text-amber-300 text-sm font-medium hover:bg-amber-500/30 transition-colors"
                >
                  <Plus className="w-4 h-4" />
                  {identities.length < MAX_IDENTITIES ? "Add Identity" : `Limit of ${MAX_IDENTITIES} reached`}
                </button>
              </form>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Sidebar toggle button */}
      <button
        onClick={() => setSidebarOpen(!sidebarOpen)}
        className="fixed right-4 top-4 z-40 glass px-3 py-2 rounded-full flex items-center gap-2 border border-white/10 hover:border-amber-500/30 hover:bg-amber-500/5 transition-all duration-300 group"
      >
        {sidebarOpen ? (
          <PanelRightClose className="w-4 h-4 text-white/50 group-hover:text-amber-400 transition-colors" />
        ) : (
          <PanelRightOpen className="w-4 h-4 text-white/50 group-hover:text-amber-400 transition-colors" />
        )}
        <span className="text-xs font-medium text-white/50 group-hover:text-white/70 transition-colors">
          Identities{identities.length > 0 ? ` (${identities.length})` : ""}
        </span>
      </button>

      {/* ── Section 2: Samples (only on homepage) ── */}
      {!result && (
        <section
          ref={samplesRef}
          className="snap-section relative overflow-hidden flex flex-col items-center justify-center p-6 sm:p-24"
        >
          {/* Background Orbs */}
          <div className="absolute top-1/4 right-0 w-80 h-80 bg-blue-600/15 rounded-full blur-3xl translate-x-1/3" />
          <div className="absolute bottom-1/4 left-0 w-80 h-80 bg-purple-600/15 rounded-full blur-3xl -translate-x-1/3" />

          <div className="z-10 w-full max-w-3xl space-y-10">
            <header className="text-center space-y-3">
              <h2 className="text-3xl font-bold tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-purple-400 to-blue-400">
                Sample Audio
              </h2>
              <p className="text-base text-white/50">
                Listen to mixed-speaker audio and try separating voices
              </p>
            </header>

            <div className="grid gap-4 sm:grid-cols-3">
              {SAMPLES.map((sample) => (
                <SampleCard
                  key={sample.file}
                  title={sample.label}
                  detail={`${sample.duration} • Mixed audio`}
                  src={withBasePath(sample.file)}
                  actionLabel="Try Separation"
                  onAction={() => handleTrySample(sample.file)}
                />
              ))}
            </div>

            {/* Footer */}
            <footer className="pt-8 border-t border-white/10 text-center text-sm text-white/40 space-y-4">
              <ModelCredit />
              <a
                href="mailto:sjiradej@ucsc.edu"
                className="inline-flex items-center gap-2 text-sm text-white/40 hover:text-purple-400 transition-colors"
              >
                <Mail className="w-4 h-4" />
                sjiradej@ucsc.edu
              </a>
            </footer>
          </div>
        </section>
      )}
    </div>
  );
}
