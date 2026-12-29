"use client";

import type { ReactNode } from "react";
import { Download, FileText } from "lucide-react";
import { PlayerBar, useAudioPlayer } from "@/components/audio-player";
import type { Transcription } from "@/lib/worker";

function TranscriptionBox({
  transcription,
  isPlaying,
  currentTime,
}: {
  transcription: Transcription;
  isPlaying: boolean;
  currentTime: number;
}) {
  const { text, words } = transcription;

  return (
    <div className="ml-14 p-3 rounded-lg bg-white/5 border border-white/10">
      <div className="flex items-center gap-2 mb-2">
        <FileText className="w-3.5 h-3.5 text-purple-400" />
        <span className="text-xs font-medium text-purple-400/80">Transcription</span>
      </div>
      {words.length === 0 ? (
        <p className="text-sm text-white/70 leading-relaxed italic">&ldquo;{text}&rdquo;</p>
      ) : (
        <p className="text-sm leading-relaxed flex flex-wrap gap-x-1.5 gap-y-1">
          {words.map((word, i) => {
            const isActive =
              isPlaying && currentTime >= word.start && currentTime < word.end;
            const isPast = isPlaying && currentTime >= word.end;
            return (
              <span
                key={i}
                className={`inline-block rounded px-0.5 ${isActive
                  ? "text-white font-semibold bg-purple-500/30 shadow-[0_0_12px_rgba(168,85,247,0.4)]"
                  : isPast
                    ? "text-white/70"
                    : "text-white/35"
                  }`}
                style={{
                  transform: isActive ? "scale(1.1)" : "scale(1)",
                  transition: "all 0.15s ease-out",
                }}
              >
                {word.text}
              </span>
            );
          })}
        </p>
      )}
    </div>
  );
}

export function TrackCard({
  number,
  title,
  detail,
  isMain,
  src,
  downloadName,
  badges,
  transcription,
}: {
  number: number;
  title: string;
  detail: string;
  isMain: boolean;
  src: string;
  downloadName: string;
  badges?: ReactNode;
  transcription?: Transcription;
}) {
  const { audioRef, player } = useAudioPlayer();

  return (
    <div className="glass p-4 rounded-xl space-y-3 group hover:bg-white/10 transition-colors">
      <audio ref={audioRef} src={src} preload="metadata" />

      {/* Header: speaker info + download */}
      <div className="flex items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <div
            className={`w-10 h-10 shrink-0 rounded-full flex items-center justify-center font-bold ${isMain
              ? "bg-purple-500/30 text-purple-300"
              : "bg-white/5 text-white/30"
              }`}
          >
            {number}
          </div>
          <div className="space-y-0.5">
            <div className="flex items-center gap-2">
              <p className="font-medium text-white/90">{title}</p>
              {badges}
            </div>
            <p className="text-xs text-white/40">{detail}</p>
          </div>
        </div>
        <a
          href={src}
          download={downloadName}
          className="p-2 rounded-full bg-white/10 hover:bg-white/20 transition-colors text-white/80 hover:text-white"
          title="Download Track"
          aria-label={`Download ${title}`}
        >
          <Download className="w-5 h-5" />
        </a>
      </div>

      <PlayerBar player={player} label={title} size="large" />

      {transcription && (transcription.words.length > 0 || transcription.text) && (
        <TranscriptionBox
          transcription={transcription}
          isPlaying={player.isPlaying}
          currentTime={player.currentTime}
        />
      )}
    </div>
  );
}
