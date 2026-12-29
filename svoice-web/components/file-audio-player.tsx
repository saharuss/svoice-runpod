"use client";

import { useEffect } from "react";
import { Pause, Play } from "lucide-react";
import { useAudioPlayer } from "@/components/audio-player";

/** Compact player for a file the visitor has picked but not sent yet. */
export function FileAudioPlayer({ file }: { file: File }) {
  const { audioRef, player } = useAudioPlayer();
  const { isPlaying, toggle } = player;

  // The source is set on the element itself: the URL has to be created and
  // revoked together, and neither step may happen during render.
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    const url = URL.createObjectURL(file);
    audio.src = url;
    return () => {
      audio.removeAttribute("src");
      URL.revokeObjectURL(url);
    };
  }, [audioRef, file]);

  return (
    <div className="flex items-center gap-2 bg-white/5 rounded-lg px-2 py-1.5">
      <audio ref={audioRef} preload="metadata" />
      <button
        onClick={toggle}
        aria-label={`${isPlaying ? "Pause" : "Play"} ${file.name}`}
        className="p-1.5 rounded-full bg-amber-500/20 hover:bg-amber-500/30 transition-colors text-amber-300 flex items-center justify-center shrink-0"
      >
        {isPlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
      </button>
      <span className="text-xs text-white/40 truncate">{file.name}</span>
    </div>
  );
}
