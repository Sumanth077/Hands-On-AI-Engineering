import { useEffect, useState } from "react";
import { Camera, ExternalLink, RotateCcw, X } from "lucide-react";
import type { BrowserSessionState, TaskScreenshot } from "@shared/task";
import { formatDurationMs, formatTimestamp } from "../lib/api";

interface ScreenshotGalleryProps {
  screenshots: TaskScreenshot[];
  browserSession?: BrowserSessionState;
}

const STAGE_LABELS: Record<string, { label: string; classes: string }> = {
  search_results: {
    label: "search_results",
    classes: "border-slate-200 bg-slate-100 text-slate-700",
  },
  checkout_prefilled: {
    label: "form_filled",
    classes: "border-blue-200 bg-blue-50 text-blue-800",
  },
  form_filled: {
    label: "form_filled",
    classes: "border-blue-200 bg-blue-50 text-blue-800",
  },
  confirmation_review: {
    label: "confirmation_page",
    classes: "border-amber-200 bg-amber-50 text-amber-900",
  },
  confirmation_page: {
    label: "confirmation_page",
    classes: "border-amber-200 bg-amber-50 text-amber-900",
  },
  booking_confirmed: {
    label: "booking_confirmed",
    classes: "border-emerald-200 bg-emerald-50 text-emerald-800",
  },
  error: {
    label: "error",
    classes: "border-rose-200 bg-rose-50 text-rose-800",
  },
};

export function ScreenshotGallery({ screenshots, browserSession }: ScreenshotGalleryProps) {
  const [expanded, setExpanded] = useState<TaskScreenshot | null>(null);

  useEffect(() => {
    if (!expanded) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") setExpanded(null);
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [expanded]);

  const wasReplayed =
    (browserSession?.replayCount ?? 0) > 0 || Boolean(browserSession?.replayedFromSessionId);

  return (
    <section
      aria-labelledby="evidence-heading"
      className="rounded border border-slate-200 bg-white p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
        <div className="flex items-center gap-2">
          <Camera className="h-4 w-4 text-slate-600" />
          <h3
            id="evidence-heading"
            className="text-xs font-semibold uppercase tracking-wider text-slate-700"
          >
            Browser Evidence Gallery ({screenshots.length})
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {wasReplayed && (
            <span className="inline-flex items-center gap-1 rounded border border-blue-200 bg-blue-50 px-2 py-0.5 font-mono text-[11px] font-medium text-blue-800">
              <RotateCcw className="h-3 w-3" />
              Session Replayed (5m Timeout Recovery)
            </span>
          )}
          {browserSession && (
            <span className="font-mono text-[11px] text-slate-500">
              {browserSession.sessionId} · {formatDurationMs(browserSession.activeDurationMs)}
            </span>
          )}
        </div>
      </div>

      {wasReplayed && browserSession?.replayedFromSessionId && (
        <div className="mt-3 rounded border border-blue-200 bg-blue-50 px-3 py-2 text-xs text-blue-900">
          Original session{" "}
          <span className="font-mono font-semibold">{browserSession.replayedFromSessionId}</span>{" "}
          reached the 5-minute idle timeout while waiting for SMS approval. The agent spun up fresh
          session <span className="font-mono font-semibold">{browserSession.sessionId}</span> and
          deterministically replayed the saved checkout form payload.
        </div>
      )}

      {screenshots.length === 0 ? (
        <div className="mt-4 rounded border border-dashed border-slate-200 bg-slate-50 p-6 text-center text-xs text-slate-500">
          No browser screenshots captured yet.
        </div>
      ) : (
        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
          {screenshots.map((shot) => {
            const stageMeta = STAGE_LABELS[shot.stage] ?? {
              label: shot.stage,
              classes: "border-slate-200 bg-slate-100 text-slate-700",
            };
            return (
              <figure
                key={shot.id}
                className="overflow-hidden rounded border border-slate-200 bg-white"
              >
                <button
                  type="button"
                  onClick={() => setExpanded(shot)}
                  className="block w-full border-b border-slate-200 bg-slate-50 text-left focus:outline-none"
                  aria-label={`Inspect screenshot: ${shot.caption}`}
                >
                  <img
                    src={shot.url}
                    alt={shot.caption}
                    className="aspect-video w-full object-cover object-top"
                  />
                </button>

                <figcaption className="space-y-1.5 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span
                      className={`inline-flex rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium ${stageMeta.classes}`}
                    >
                      {stageMeta.label}
                    </span>
                    <span className="font-mono text-[11px] text-slate-500">
                      {formatTimestamp(shot.capturedAt)}
                    </span>
                  </div>
                  <p className="text-xs text-slate-800">{shot.caption}</p>
                  {shot.pageUrl && (
                    <p className="truncate font-mono text-[11px] text-slate-500" title={shot.pageUrl}>
                      <ExternalLink className="mr-1 inline h-3 w-3 align-text-bottom" />
                      {shot.pageUrl}
                    </p>
                  )}
                </figcaption>
              </figure>
            );
          })}
        </div>
      )}

      {/* Flat Lightbox Modal */}
      {expanded && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Expanded Screenshot Evidence"
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 p-4"
          onClick={() => setExpanded(null)}
        >
          <div
            className="max-h-[90vh] w-full max-w-4xl overflow-auto rounded border border-slate-300 bg-white"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3">
              <div>
                <p className="font-mono text-xs font-semibold text-slate-900">
                  {STAGE_LABELS[expanded.stage]?.label ?? expanded.stage} ·{" "}
                  {formatTimestamp(expanded.capturedAt)}
                </p>
                <p className="text-xs text-slate-600">{expanded.caption}</p>
              </div>
              <button
                type="button"
                onClick={() => setExpanded(null)}
                aria-label="Close screenshot preview"
                className="rounded border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-50"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="bg-slate-50 p-4">
              <img
                src={expanded.url}
                alt={expanded.caption}
                className="w-full rounded border border-slate-200 bg-white"
              />
              {expanded.pageUrl && (
                <p className="mt-2 font-mono text-xs text-slate-500">{expanded.pageUrl}</p>
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
