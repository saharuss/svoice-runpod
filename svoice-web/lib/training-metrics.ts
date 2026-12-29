// The JSON that metrics_server.py returns from /api/metrics.
import { isRecord } from "@/lib/worker";

export interface DownloadableFile {
  name: string;
  size_bytes: number;
  size_human: string;
}

export interface WatchdogEvent {
  time: string;
  level: string;
  message: string;
  action_taken?: string;
}

export interface EpochLoss {
  /** null when the epoch diverged: JSON cannot hold NaN. */
  train: number | null;
  valid: number | null;
  lr?: number;
}

export interface TrainingMetrics {
  status: string;
  gpu_name: string;
  gpu_temp: number;
  gpu_util: number;
  gpu_mem_used: number;
  gpu_mem_total: number;
  current_epoch: number;
  total_epochs: number;
  train_loss: number;
  valid_loss: number;
  best_loss: number;
  lr: number;
  disk_used: string;
  disk_total: string;
  disk_pct: number;
  history: EpochLoss[];
  log_tail: string[];
  training_complete: boolean;
  downloadable_files: DownloadableFile[];
  watchdog?: {
    status: string;
    alerts: WatchdogEvent[];
    last_check: string;
  };
}

const NUMBERS = [
  "current_epoch",
  "total_epochs",
  "train_loss",
  "valid_loss",
  "best_loss",
  "lr",
] as const;

export function isTrainingMetrics(value: unknown): value is TrainingMetrics {
  return (
    isRecord(value) &&
    typeof value.status === "string" &&
    NUMBERS.every((key) => typeof value[key] === "number") &&
    Array.isArray(value.history) &&
    Array.isArray(value.log_tail) &&
    Array.isArray(value.downloadable_files)
  );
}

/** Y-axis range with a margin. The loss is negative SI-SNR, so often below 0. */
export function lossRange(history: EpochLoss[]): { min: number; max: number } {
  const values = history
    .flatMap((epoch) => [epoch.train, epoch.valid])
    .filter((value) => value !== null);
  if (values.length === 0) return { min: -1, max: 1 };
  const min = Math.min(...values);
  const max = Math.max(...values);
  const margin = (max - min) * 0.1 || 1;
  return { min: min - margin, max: max + margin };
}

/** The stretches of a line between missing values, each point with its epoch index. */
export function lineSegments(values: (number | null)[]): [index: number, value: number][][] {
  const segments: [number, number][][] = [];
  let current: [number, number][] = [];
  values.forEach((value, index) => {
    if (value === null) {
      current = [];
      return;
    }
    if (current.length === 0) segments.push(current);
    current.push([index, value]);
  });
  return segments;
}
