"use client";

import { motion } from "framer-motion";
import { Headphones, Users } from "lucide-react";
import { PlayerBar, useAudioPlayer } from "@/components/audio-player";

export function SampleCard({
  title,
  detail,
  src,
  actionLabel,
  onAction,
  selected = false,
}: {
  title: string;
  detail: string;
  src: string;
  actionLabel: string;
  onAction: () => void;
  selected?: boolean;
}) {
  const { audioRef, player } = useAudioPlayer();

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className={`glass rounded-2xl p-5 space-y-4 hover:bg-white/10 transition-all duration-300 group ${selected ? "ring-2 ring-purple-500/50" : ""}`}
    >
      <audio ref={audioRef} src={src} preload="metadata" />

      {/* Header */}
      <div className="flex items-center gap-3">
        <div className="w-12 h-12 shrink-0 rounded-xl bg-gradient-to-br from-purple-500/30 to-blue-500/30 flex items-center justify-center border border-purple-500/20">
          <Users className="w-5 h-5 text-purple-300" />
        </div>
        <div>
          <p className="font-semibold text-white/90">{title}</p>
          <p className="text-xs text-white/40">{detail}</p>
        </div>
      </div>

      <PlayerBar player={player} label={title} size="small" />

      <button
        onClick={onAction}
        className="w-full px-4 py-2.5 rounded-xl font-medium text-sm bg-gradient-to-r from-purple-600/80 to-blue-600/80 text-white hover:from-purple-500 hover:to-blue-500 transition-all duration-300 hover:shadow-[0_0_20px_rgba(168,85,247,0.3)] flex items-center justify-center gap-2"
      >
        <Headphones className="w-4 h-4" />
        {actionLabel}
      </button>
    </motion.div>
  );
}
