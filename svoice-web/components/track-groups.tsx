"use client";

import { useState, type ReactNode } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AudioLines, ChevronDown, ChevronRight, Mic } from "lucide-react";
import { groupTracks } from "@/lib/worker";

/** Main voices first, everything else in a section that can be folded. */
export function TrackGroups<T extends { is_main: boolean }>({
  tracks,
  renderTrack,
}: {
  tracks: T[];
  renderTrack: (track: T) => ReactNode;
}) {
  const { main, other } = groupTracks(tracks);
  // With no main voice the other tracks are the whole result, so they start open.
  const [showOther, setShowOther] = useState(main.length === 0);

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-8"
    >
      {main.length > 0 ? (
        <div className="space-y-4">
          <div className="flex items-center gap-3 pl-2 border-l-4 border-emerald-500">
            <Mic className="w-5 h-5 text-emerald-400" />
            <h2 className="text-2xl font-semibold text-white/90">Main Voices</h2>
            <span className="text-sm text-white/40">({main.length} detected)</span>
          </div>
          <div className="grid gap-3">{main.map(renderTrack)}</div>
        </div>
      ) : (
        <p className="text-center text-white/40 py-4">
          No clear main voice detected. Every track is under Other Tracks.
        </p>
      )}

      {other.length > 0 && (
        <div className="space-y-3">
          <button
            onClick={() => setShowOther(!showOther)}
            aria-expanded={showOther}
            className="flex items-center gap-3 pl-2 border-l-4 border-white/20 hover:border-white/40 transition-colors w-full text-left group"
          >
            {showOther ? (
              <ChevronDown className="w-4 h-4 text-white/40 group-hover:text-white/60" />
            ) : (
              <ChevronRight className="w-4 h-4 text-white/40 group-hover:text-white/60" />
            )}
            <AudioLines className="w-4 h-4 text-white/30" />
            <h3 className="text-lg font-medium text-white/50 group-hover:text-white/70 transition-colors">
              Other Tracks
            </h3>
            <span className="text-sm text-white/30">({other.length})</span>
          </button>
          <AnimatePresence initial={false}>
            {showOther && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                className="grid gap-3 overflow-hidden"
              >
                {other.map(renderTrack)}
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      )}
    </motion.div>
  );
}
