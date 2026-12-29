"use client";

import { useEffect, useRef, useState, type RefObject } from "react";
import { Pause, Play, Volume2 } from "lucide-react";

function formatTime(seconds: number): string {
  if (!isFinite(seconds) || seconds < 0) return "0:00";
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export interface AudioPlayer {
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  toggle: () => void;
  seek: (fraction: number) => void;
}

/** State and controls for one <audio ref={audioRef}> element. */
export function useAudioPlayer(): {
  audioRef: RefObject<HTMLAudioElement | null>;
  player: AudioPlayer;
} {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    let frame = 0;

    const onLoadedMetadata = () => setDuration(audio.duration);
    // timeupdate fires about four times a second, too coarse for highlighting
    // single words, so the position is read once per frame while playing.
    const onPlay = () => {
      setIsPlaying(true);
      const tick = () => {
        setCurrentTime(audio.currentTime);
        frame = requestAnimationFrame(tick);
      };
      frame = requestAnimationFrame(tick);
    };
    const onPause = () => {
      setIsPlaying(false);
      cancelAnimationFrame(frame);
    };
    const onEnded = () => {
      onPause();
      setCurrentTime(0);
    };

    audio.addEventListener("loadedmetadata", onLoadedMetadata);
    audio.addEventListener("play", onPlay);
    audio.addEventListener("pause", onPause);
    audio.addEventListener("ended", onEnded);
    // The metadata may have arrived before this effect ran.
    if (audio.duration) onLoadedMetadata();

    return () => {
      audio.removeEventListener("loadedmetadata", onLoadedMetadata);
      audio.removeEventListener("play", onPlay);
      audio.removeEventListener("pause", onPause);
      audio.removeEventListener("ended", onEnded);
      cancelAnimationFrame(frame);
    };
  }, []);

  const toggle = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (isPlaying) {
      audio.pause();
    } else {
      // play() rejects when the file cannot be loaded or decoded.
      audio.play().catch((err: unknown) => {
        console.warn("Playback failed:", err);
        audio.pause();
      });
    }
  };

  const seek = (fraction: number) => {
    const audio = audioRef.current;
    if (!audio || !duration) return;
    audio.currentTime = Math.max(0, Math.min(fraction, 1)) * duration;
    setCurrentTime(audio.currentTime);
  };

  return { audioRef, player: { isPlaying, currentTime, duration, toggle, seek } };
}

const SIZES = {
  small: {
    bar: "py-2",
    active: "",
    idle: "",
    button: "w-8 h-8",
    glow: "shadow-[0_0_10px_rgba(168,85,247,0.4)]",
    icon: "w-3.5 h-3.5",
    time: "w-8",
    track: "h-1",
    idleButton: "text-white/60",
    clock: "text-white/40",
    total: "text-white/25",
    idleFill: "bg-white/25",
  },
  large: {
    bar: "py-2.5",
    active: "shadow-[0_0_15px_rgba(168,85,247,0.1)]",
    idle: "hover:border-white/10",
    button: "w-9 h-9",
    glow: "shadow-[0_0_12px_rgba(168,85,247,0.5)] hover:bg-purple-400",
    icon: "w-4 h-4",
    time: "w-9",
    track: "h-1.5",
    idleButton: "text-white/70",
    clock: "text-white/50",
    total: "text-white/30",
    idleFill: "bg-white/30",
  },
};

/** Play button, clock and seek bar, as used on the sample and track cards. */
export function PlayerBar({
  player,
  label,
  size,
}: {
  player: AudioPlayer;
  label: string;
  size: keyof typeof SIZES;
}) {
  const { isPlaying, currentTime, duration, toggle, seek } = player;
  const progress = duration > 0 ? (currentTime / duration) * 100 : 0;
  const s = SIZES[size];

  return (
    <div
      className={`flex items-center gap-3 px-3 ${s.bar} rounded-lg transition-all duration-300 ${isPlaying
        ? `bg-purple-500/10 border border-purple-500/20 ${s.active}`
        : `bg-white/5 border border-white/5 ${s.idle}`
        }`}
    >
      <button
        onClick={toggle}
        aria-label={`${isPlaying ? "Pause" : "Play"} ${label}`}
        className={`${s.button} rounded-full flex items-center justify-center shrink-0 transition-all duration-200 ${isPlaying
          ? `bg-purple-500 text-white ${s.glow}`
          : `bg-white/10 ${s.idleButton} hover:bg-white/20 hover:text-white`
          }`}
      >
        {isPlaying ? (
          <Pause className={s.icon} />
        ) : (
          <Play className={`${s.icon} ml-0.5`} />
        )}
      </button>

      <span className={`text-xs font-mono ${s.clock} ${s.time} shrink-0 text-right`}>
        {formatTime(currentTime)}
      </span>

      <div
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          seek((e.clientX - rect.left) / rect.width);
        }}
        className={`flex-1 ${s.track} bg-white/10 rounded-full cursor-pointer group/bar relative overflow-hidden`}
      >
        <div
          className={`h-full rounded-full transition-colors duration-200 relative ${isPlaying
            ? "bg-gradient-to-r from-purple-500 to-blue-400"
            : s.idleFill
            }`}
          style={{ width: `${progress}%` }}
        >
          {size === "large" && progress > 0 && (
            <div
              className={`absolute right-0 top-1/2 -translate-y-1/2 w-2.5 h-2.5 rounded-full transition-opacity duration-200 ${isPlaying
                ? "bg-white shadow-[0_0_8px_rgba(168,85,247,0.8)] opacity-100"
                : "bg-white/60 opacity-0 group-hover/bar:opacity-100"
                }`}
            />
          )}
        </div>
      </div>

      <span className={`text-xs font-mono ${s.total} ${s.time} shrink-0`}>
        {formatTime(duration)}
      </span>

      {size === "large" && (
        <Volume2
          className={`w-3.5 h-3.5 shrink-0 transition-colors ${isPlaying ? "text-purple-400/60" : "text-white/20"
            }`}
        />
      )}
    </div>
  );
}
