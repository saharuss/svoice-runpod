"use client";

import { useState, useEffect, useCallback } from "react";
import Link from "next/link";
import {
    ArrowLeft,
    Activity,
    Cpu,
    HardDrive,
    Thermometer,
    Zap,
    TrendingDown,
    Wifi,
    WifiOff,
    BarChart3,
    Download,
    CheckCircle2,
    ScrollText,
    Shield,
    AlertTriangle,
    type LucideIcon,
} from "lucide-react";
import { withBasePath } from "@/lib/base-path";
import {
    isTrainingMetrics,
    lineSegments,
    lossRange,
    type EpochLoss,
    type TrainingMetrics,
} from "@/lib/training-metrics";

// The browser asks our own route, which adds the token and avoids mixing
// HTTPS and HTTP. Every figure on this page comes from its response.
const METRICS_URL = withBasePath("/api/metrics");
const POLL_INTERVAL = 10_000;

type Connection = "connecting" | "connected" | "offline" | "not-configured";

const CONNECTION_LABEL: Record<Connection, string> = {
    connecting: "connecting...",
    connected: "connected",
    offline: "training server not reachable",
    "not-configured": "not configured",
};

function StatusDot({ status }: { status: string }) {
    const color =
        status.startsWith("training") || status === "complete"
            ? "bg-emerald-400 shadow-emerald-400/50"
            : status.includes("download") || status.includes("generat")
                ? "bg-amber-400 shadow-amber-400/50"
                : status === "waiting" || status === "unknown"
                    ? "bg-zinc-500"
                    : "bg-red-400 shadow-red-400/50";
    return (
        <span
            className={`inline-block w-2 h-2 rounded-full ${color} shadow-lg animate-pulse`}
        />
    );
}

function MetricCard({
    label,
    value,
    sub,
    icon: Icon,
    color = "text-white",
}: {
    label: string;
    value: string;
    sub?: string;
    icon: LucideIcon;
    color?: string;
}) {
    return (
        <div className="glass-card rounded-2xl p-5 hover:-translate-y-0.5 transition-transform">
            <div className="flex items-center gap-2 mb-2">
                <Icon className="w-3.5 h-3.5 text-white/30" />
                <span className="text-[10px] uppercase tracking-[1.5px] text-white/40 font-medium">
                    {label}
                </span>
            </div>
            <div className={`text-3xl font-bold ${color} leading-none`}>{value}</div>
            {sub && <div className="text-[11px] text-white/30 mt-1.5">{sub}</div>}
        </div>
    );
}

function MiniBar({
    label,
    value,
    max,
    unit,
    gradient,
}: {
    label: string;
    value: number;
    max: number;
    unit: string;
    gradient: string;
}) {
    const pct = max > 0 ? (value / max) * 100 : 0;
    return (
        <div>
            <div className="flex justify-between text-[10px] text-white/40 mb-1">
                <span>{label}</span>
                <span>
                    {value}
                    {unit} / {max}
                    {unit}
                </span>
            </div>
            <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
                <div
                    className={`h-full rounded-full transition-all duration-700 ${gradient}`}
                    style={{ width: `${pct}%` }}
                />
            </div>
        </div>
    );
}

// ── Simple canvas chart ──
function LossChart({
    history,
}: {
    history: EpochLoss[];
}) {
    const canvasRef = useCallback(
        (canvas: HTMLCanvasElement | null) => {
            if (!canvas || history.length < 2) return;
            const ctx = canvas.getContext("2d");
            if (!ctx) return;

            const dpr = window.devicePixelRatio || 1;
            const rect = canvas.getBoundingClientRect();
            canvas.width = rect.width * dpr;
            canvas.height = rect.height * dpr;
            ctx.scale(dpr, dpr);

            const w = rect.width;
            const h = rect.height;
            const pad = { top: 20, right: 20, bottom: 30, left: 50 };
            const plotW = w - pad.left - pad.right;
            const plotH = h - pad.top - pad.bottom;

            ctx.clearRect(0, 0, w, h);

            const { min: minY, max: maxY } = lossRange(history);

            const toX = (i: number) => pad.left + (i / (history.length - 1)) * plotW;
            const toY = (v: number) =>
                pad.top + (1 - (v - minY) / (maxY - minY)) * plotH;

            // Grid
            ctx.strokeStyle = "rgba(255,255,255,0.04)";
            ctx.lineWidth = 1;
            for (let i = 0; i <= 4; i++) {
                const y = pad.top + (plotH / 4) * i;
                ctx.beginPath();
                ctx.moveTo(pad.left, y);
                ctx.lineTo(w - pad.right, y);
                ctx.stroke();

                ctx.fillStyle = "rgba(255,255,255,0.25)";
                ctx.font = "10px Inter, sans-serif";
                ctx.textAlign = "right";
                const val = maxY - ((maxY - minY) / 4) * i;
                ctx.fillText(val.toFixed(3), pad.left - 8, y + 3);
            }

            // X labels
            ctx.fillStyle = "rgba(255,255,255,0.25)";
            ctx.textAlign = "center";
            const step = Math.max(1, Math.floor(history.length / 5));
            for (let i = 0; i < history.length; i += step) {
                ctx.fillText(`${i + 1}`, toX(i), h - 8);
            }
            ctx.fillText("Epoch", w / 2, h - 0);

            // Draw lines
            const drawLine = (
                data: (number | null)[],
                color: string,
                fillColor: string
            ) => {
                // The line has a gap where an epoch diverged.
                for (const segment of lineSegments(data)) {
                    const first = toX(segment[0][0]);
                    const last = toX(segment[segment.length - 1][0]);
                    if (segment.length === 1) {
                        // One epoch between two gaps: a line of one point would not show.
                        ctx.fillStyle = color;
                        ctx.fillRect(first - 1.5, toY(segment[0][1]) - 1.5, 3, 3);
                        continue;
                    }
                    ctx.beginPath();
                    for (const [i, value] of segment) ctx.lineTo(toX(i), toY(value));
                    ctx.strokeStyle = color;
                    ctx.lineWidth = 2;
                    ctx.stroke();

                    // Fill
                    ctx.lineTo(last, pad.top + plotH);
                    ctx.lineTo(first, pad.top + plotH);
                    ctx.closePath();
                    ctx.fillStyle = fillColor;
                    ctx.fill();
                }
            };

            drawLine(
                history.map((h) => h.train),
                "#34d399",
                "rgba(52,211,153,0.08)"
            );
            drawLine(
                history.map((h) => h.valid),
                "#60a5fa",
                "rgba(96,165,250,0.08)"
            );

            // Legend
            const legendX = w - pad.right - 140;
            const legendY = pad.top + 5;
            [
                { label: "Train Loss", color: "#34d399" },
                { label: "Valid Loss", color: "#60a5fa" },
            ].forEach((item, i) => {
                ctx.fillStyle = item.color;
                ctx.fillRect(legendX + i * 80, legendY, 10, 3);
                ctx.fillStyle = "rgba(255,255,255,0.5)";
                ctx.font = "10px Inter, sans-serif";
                ctx.textAlign = "left";
                ctx.fillText(item.label, legendX + 14 + i * 80, legendY + 4);
            });
        },
        [history]
    );

    if (history.length < 2) {
        return (
            <div className="glass-card rounded-2xl p-6">
                <h3 className="text-xs font-semibold text-white/40 uppercase tracking-widest mb-4 flex items-center gap-2">
                    <BarChart3 className="w-3.5 h-3.5" /> Loss Over Epochs
                </h3>
                <div className="h-[240px] flex items-center justify-center text-white/20 text-sm">
                    The chart starts after two finished epochs.
                </div>
            </div>
        );
    }

    return (
        <div className="glass-card rounded-2xl p-6">
            <h3 className="text-xs font-semibold text-white/40 uppercase tracking-widest mb-4 flex items-center gap-2">
                <BarChart3 className="w-3.5 h-3.5" /> Loss Over Epochs
            </h3>
            <canvas
                ref={canvasRef}
                className="w-full h-[240px]"
                style={{ width: "100%", height: "240px" }}
            />
        </div>
    );
}

function NotConfigured() {
    return (
        <div className="glass-card rounded-2xl p-6 text-sm text-white/50 leading-relaxed space-y-2">
            <h2 className="text-base font-semibold text-white/80">No training server is configured</h2>
            <p>
                This page shows the live figures of a training run: losses, GPU load and the log.
                It has nothing to show until a machine runs <code className="font-mono">metrics_server.py</code>{" "}
                and <code className="font-mono">TRAINING_METRICS_URL</code> points to it.
            </p>
        </div>
    );
}

function Figures({ metrics }: { metrics: TrainingMetrics }) {
    const pct =
        metrics.total_epochs > 0
            ? Math.round((metrics.current_epoch / metrics.total_epochs) * 100)
            : 0;
    const hasEpochs = metrics.current_epoch > 0;

    return (
        <>
            {/* Progress Bar */}
            <div>
                <div className="h-6 bg-white/[0.03] rounded-xl overflow-hidden border border-white/5">
                    <div
                        className="h-full rounded-xl bg-gradient-to-r from-indigo-500 via-violet-500 to-purple-500 transition-all duration-1000 flex items-center justify-center text-[10px] font-bold text-white min-w-[40px]"
                        style={{ width: `${Math.max(pct, 2)}%` }}
                    >
                        {pct}%
                    </div>
                </div>
                <div className="flex justify-between mt-2 text-[11px] text-white/30">
                    <span>
                        Epoch {metrics.current_epoch} / {metrics.total_epochs}
                    </span>
                </div>
            </div>

            {/* Metric Cards */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                <MetricCard
                    label="Epoch"
                    value={metrics.current_epoch.toString()}
                    sub={`of ${metrics.total_epochs}`}
                    icon={Activity}
                    color="text-violet-400"
                />
                <MetricCard
                    label="Train Loss"
                    value={hasEpochs ? metrics.train_loss.toFixed(4) : "—"}
                    sub="lower is better"
                    icon={TrendingDown}
                    color="text-emerald-400"
                />
                <MetricCard
                    label="Valid Loss"
                    value={hasEpochs ? metrics.valid_loss.toFixed(4) : "—"}
                    sub={hasEpochs ? `Best: ${metrics.best_loss.toFixed(4)}` : undefined}
                    icon={TrendingDown}
                    color="text-blue-400"
                />
                <MetricCard
                    label="Learning Rate"
                    value={metrics.lr ? metrics.lr.toExponential(1) : "—"}
                    icon={Zap}
                    color="text-cyan-400"
                />
            </div>

            {/* GPU + Chart Row */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                {/* GPU Card */}
                <div className="glass-card rounded-2xl p-5 space-y-3">
                    <h3 className="text-xs font-semibold text-white/40 uppercase tracking-widest flex items-center gap-2">
                        <Cpu className="w-3.5 h-3.5" /> GPU
                    </h3>
                    <div className="text-sm font-medium text-white/70">
                        {metrics.gpu_name || "—"}
                    </div>
                    <div className="space-y-2.5">
                        <div>
                            <div className="flex justify-between text-[10px] text-white/40 mb-1">
                                <span className="flex items-center gap-1">
                                    <Thermometer className="w-2.5 h-2.5" /> Temperature
                                </span>
                                <span>{metrics.gpu_temp}°C</span>
                            </div>
                            <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
                                <div
                                    className="h-full rounded-full bg-gradient-to-r from-emerald-400 via-amber-400 to-red-400 transition-all duration-700"
                                    style={{ width: `${metrics.gpu_temp}%` }}
                                />
                            </div>
                        </div>
                        <MiniBar
                            label="Utilization"
                            value={metrics.gpu_util}
                            max={100}
                            unit="%"
                            gradient="bg-gradient-to-r from-indigo-500 to-violet-500"
                        />
                        <MiniBar
                            label="VRAM"
                            value={metrics.gpu_mem_used}
                            max={metrics.gpu_mem_total}
                            unit=" MiB"
                            gradient="bg-gradient-to-r from-blue-500 to-cyan-500"
                        />
                    </div>
                    <div className="pt-2 border-t border-white/5">
                        <div className="flex justify-between text-[10px] text-white/30">
                            <span className="flex items-center gap-1">
                                <HardDrive className="w-2.5 h-2.5" /> Disk
                            </span>
                            <span>
                                {metrics.disk_used} / {metrics.disk_total} (
                                {metrics.disk_pct}%)
                            </span>
                        </div>
                        <div className="h-1.5 bg-white/5 rounded-full overflow-hidden mt-1">
                            <div
                                className="h-full rounded-full bg-gradient-to-r from-violet-500 to-purple-500 transition-all duration-700"
                                style={{ width: `${metrics.disk_pct}%` }}
                            />
                        </div>
                    </div>
                </div>

                {/* Chart */}
                <div className="lg:col-span-2">
                    <LossChart history={metrics.history} />
                </div>
            </div>

            {/* Log */}
            <div className="glass-card rounded-2xl p-5">
                <h3 className="text-xs font-semibold text-white/40 uppercase tracking-widest mb-3 flex items-center gap-2">
                    <ScrollText className="w-3.5 h-3.5" /> Live Log
                </h3>
                <div className="max-h-[200px] overflow-y-auto scrollbar-thin">
                    {metrics.log_tail.map((line, i) => (
                        <div
                            key={i}
                            className={`font-mono text-[11px] leading-relaxed ${line.includes("epoch") || line.includes("loss")
                                ? "text-violet-400/80"
                                : line.includes("ERROR") || line.includes("error")
                                    ? "text-red-400/80"
                                    : line.includes("WARNING")
                                        ? "text-amber-400/80"
                                        : "text-white/30"
                                }`}
                        >
                            {line}
                        </div>
                    ))}
                    {metrics.log_tail.length === 0 && (
                        <div className="text-white/20 text-xs">
                            No logs yet...
                        </div>
                    )}
                </div>
            </div>

            {/* Watchdog Alerts */}
            {metrics.watchdog?.alerts?.length ? (
                <div className="glass-card rounded-2xl p-5">
                    <div className="flex items-center justify-between mb-3">
                        <div className="flex items-center gap-2">
                            <Shield className={`w-4 h-4 ${metrics.watchdog.status === "watching"
                                ? "text-emerald-400"
                                : "text-white/40"
                                }`} />
                            <h3 className="text-xs font-semibold text-white/40 uppercase tracking-widest">
                                Watchdog
                            </h3>
                        </div>
                        <div className="text-[10px] text-white/20">
                            {metrics.watchdog?.last_check && `Last check: ${metrics.watchdog.last_check.split(" ")[1] || metrics.watchdog.last_check}`}
                        </div>
                    </div>
                    <div className="space-y-1.5 max-h-[180px] overflow-y-auto scrollbar-thin">
                        {[...(metrics.watchdog?.alerts ?? [])].reverse().slice(0, 10).map((alert, i) => (
                            <div
                                key={i}
                                className={`flex items-start gap-2 p-2 rounded-lg text-[11px] ${alert.level === "warning"
                                    ? "bg-amber-500/10 border border-amber-500/20"
                                    : alert.level === "action"
                                        ? "bg-violet-500/10 border border-violet-500/20"
                                        : "bg-white/[0.02] border border-white/[0.05]"
                                    }`}
                            >
                                {alert.level === "warning" ? (
                                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400 mt-0.5 shrink-0" />
                                ) : alert.level === "action" ? (
                                    <Zap className="w-3.5 h-3.5 text-violet-400 mt-0.5 shrink-0" />
                                ) : (
                                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400/60 mt-0.5 shrink-0" />
                                )}
                                <div className="min-w-0">
                                    <div className={`${alert.level === "warning" ? "text-amber-300" :
                                        alert.level === "action" ? "text-violet-300" :
                                            "text-white/50"
                                        }`}>
                                        {alert.message}
                                    </div>
                                    {alert.action_taken && (
                                        <div className="text-[10px] text-white/30 mt-0.5">
                                            → {alert.action_taken}
                                        </div>
                                    )}
                                    <div className="text-[9px] text-white/15 mt-0.5">
                                        {alert.time}
                                    </div>
                                </div>
                            </div>
                        ))}
                    </div>
                </div>
            ) : null}

            {/* Download Section */}
            {metrics.downloadable_files.length > 0 && (
                <div className={`glass-card rounded-2xl p-6 ${metrics.training_complete
                    ? "ring-1 ring-emerald-500/30 bg-gradient-to-br from-emerald-500/[0.04] to-transparent"
                    : ""
                    }`}>
                    <div className="flex items-center gap-3 mb-4">
                        {metrics.training_complete ? (
                            <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                        ) : (
                            <Download className="w-4 h-4 text-white/40" />
                        )}
                        <div>
                            <h3 className="text-xs font-semibold text-white/40 uppercase tracking-widest">
                                {metrics.training_complete
                                    ? "Training Complete: Download Model"
                                    : "Available Files"}
                            </h3>
                            {metrics.training_complete && (
                                <p className="text-[11px] text-emerald-400/60 mt-0.5">
                                    Best loss: {metrics.best_loss.toFixed(4)} • {metrics.total_epochs} epochs
                                </p>
                            )}
                        </div>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                        {metrics.downloadable_files.map((file) => (
                            <a
                                key={file.name}
                                href={withBasePath(`/api/download?file=${file.name}`)}
                                download={file.name}
                                className="flex items-center justify-between p-4 rounded-xl bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.06] hover:border-violet-500/30 transition-all group cursor-pointer"
                            >
                                <div className="flex items-center gap-3">
                                    <div className={`w-8 h-8 rounded-lg flex items-center justify-center ${file.name === "checkpoint.th"
                                        ? "bg-violet-500/20"
                                        : "bg-blue-500/20"
                                        }`}>
                                        <Download className={`w-3.5 h-3.5 ${file.name === "checkpoint.th"
                                            ? "text-violet-400"
                                            : "text-blue-400"
                                            }`} />
                                    </div>
                                    <div>
                                        <div className="text-sm font-medium text-white/80 group-hover:text-white transition-colors">
                                            {file.name}
                                        </div>
                                        <div className="text-[10px] text-white/30">
                                            {file.name === "checkpoint.th"
                                                ? "Latest and best weights"
                                                : "Training history"}
                                        </div>
                                    </div>
                                </div>
                                <span className="text-[11px] text-white/30 group-hover:text-white/50">
                                    {file.size_human}
                                </span>
                            </a>
                        ))}
                    </div>
                </div>
            )}
        </>
    );
}

export default function DevDashboard() {
    const [metrics, setMetrics] = useState<TrainingMetrics | null>(null);
    const [connection, setConnection] = useState<Connection>("connecting");
    const [lastUpdate, setLastUpdate] = useState("");

    useEffect(() => {
        let active = true;
        let timer: ReturnType<typeof setTimeout> | undefined;

        const poll = async () => {
            let next: Connection = "offline";
            try {
                const res = await fetch(METRICS_URL, { signal: AbortSignal.timeout(10_000) });
                const data: unknown = await res.json();
                if (!active) return;
                if (res.status === 404) {
                    next = "not-configured";
                } else if (res.ok && isTrainingMetrics(data)) {
                    next = "connected";
                    setMetrics(data);
                    setLastUpdate(new Date().toLocaleTimeString());
                }
            } catch {
                // Shown as "not reachable"; the last figures stay on the page.
            }
            if (!active) return;
            setConnection(next);
            if (next !== "not-configured") timer = setTimeout(poll, POLL_INTERVAL);
        };

        poll();
        return () => {
            active = false;
            clearTimeout(timer);
        };
    }, []);

    const connected = connection === "connected";

    return (
        <div className="min-h-screen bg-[#08080d]">
            {/* Header */}
            <header className="sticky top-0 z-50 backdrop-blur-xl bg-[#08080d]/80 border-b border-white/5">
                <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
                    <div className="flex items-center gap-4">
                        <Link
                            href="/"
                            className="p-2 rounded-lg bg-white/5 hover:bg-white/10 transition-colors"
                        >
                            <ArrowLeft className="w-4 h-4 text-white/60" />
                        </Link>
                        <div>
                            <h1 className="text-lg font-semibold bg-gradient-to-r from-violet-400 via-indigo-400 to-purple-400 bg-clip-text text-transparent">
                                Training Dashboard
                            </h1>
                            {metrics?.gpu_name && (
                                <p className="text-[11px] text-white/30 mt-0.5">{metrics.gpu_name}</p>
                            )}
                        </div>
                    </div>
                    <div className="flex items-center gap-3 text-xs text-white/40">
                        <div className="flex items-center gap-1.5">
                            {connected ? (
                                <Wifi className="w-3.5 h-3.5 text-emerald-400" />
                            ) : (
                                <WifiOff className="w-3.5 h-3.5 text-red-400" />
                            )}
                            <StatusDot status={(connected && metrics?.status) || "unknown"} />
                            <span className="font-medium">
                                {connected ? metrics?.status : CONNECTION_LABEL[connection]}
                            </span>
                        </div>
                        <span className="text-white/20">|</span>
                        <span>{lastUpdate || "—"}</span>
                    </div>
                </div>
            </header>

            <main className="max-w-7xl mx-auto px-6 py-6 space-y-6">
                {connection === "not-configured" ? (
                    <NotConfigured />
                ) : metrics ? (
                    <Figures metrics={metrics} />
                ) : (
                    <p className="text-sm text-white/40">No figures yet: {CONNECTION_LABEL[connection]}</p>
                )}
            </main>
        </div>
    );
}
