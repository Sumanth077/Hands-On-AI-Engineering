import { Clock, DollarSign, ListOrdered } from "lucide-react";
import type { TaskEvent, TelnyxCostBreakdown } from "@shared/task";
import { formatDurationMs, formatTimestamp, formatUsd } from "../lib/api";

interface TimelineAndCostProps {
  events: TaskEvent[];
  elapsedMs: number;
  cost: TelnyxCostBreakdown;
}

export function TimelineAndCost({ events, elapsedMs, cost }: TimelineAndCostProps) {
  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
      {/* Execution Timeline */}
      <section
        aria-labelledby="timeline-heading"
        className="rounded border border-slate-200 bg-white p-5"
      >
        <div className="flex items-center justify-between border-b border-slate-200 pb-3">
          <div className="flex items-center gap-2">
            <ListOrdered className="h-4 w-4 text-slate-600" />
            <h3
              id="timeline-heading"
              className="text-xs font-semibold uppercase tracking-wider text-slate-700"
            >
              Execution Timeline
            </h3>
          </div>
          <span className="inline-flex items-center gap-1 font-mono text-xs font-medium text-slate-700">
            <Clock className="h-3.5 w-3.5 text-slate-500" />
            {formatDurationMs(elapsedMs)}
          </span>
        </div>

        {events.length === 0 ? (
          <p className="mt-3 text-xs text-slate-500">No execution events recorded yet.</p>
        ) : (
          <ol className="mt-4 space-y-3">
            {events.map((evt, idx) => (
              <li key={evt.id} className="flex gap-3 text-xs">
                <div className="flex flex-col items-center">
                  <span className="mt-1 h-2 w-2 rounded-full border border-slate-400 bg-white" />
                  {idx < events.length - 1 && <span className="mt-1 w-px flex-1 bg-slate-200" />}
                </div>
                <div className="flex-1 pb-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-[11px] font-semibold text-slate-700">
                      {evt.type}
                    </span>
                    <span className="font-mono text-[11px] text-slate-400">
                      {formatTimestamp(evt.timestamp)}
                    </span>
                  </div>
                  <p className="mt-0.5 text-slate-700">{evt.message}</p>
                </div>
              </li>
            ))}
          </ol>
        )}
      </section>

      {/* Itemized Telnyx Cost Breakdown */}
      <section
        aria-labelledby="cost-heading"
        className="rounded border border-slate-200 bg-white p-5"
      >
        <div className="flex items-center justify-between border-b border-slate-200 pb-3">
          <div className="flex items-center gap-2">
            <DollarSign className="h-4 w-4 text-slate-600" />
            <h3
              id="cost-heading"
              className="text-xs font-semibold uppercase tracking-wider text-slate-700"
            >
              Telnyx Usage Cost Breakdown
            </h3>
          </div>
          <span className="font-mono text-xs font-semibold text-emerald-700">
            {formatUsd(cost.totalUsd)} USD
          </span>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                <th className="py-2 pr-3 font-medium">Component</th>
                <th className="py-2 pr-3 font-medium">Usage</th>
                <th className="py-2 text-right font-medium">Est. Cost</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              <tr>
                <td className="py-2.5 pr-3 font-medium text-slate-900">SMS Messaging</td>
                <td className="py-2.5 pr-3 font-mono text-slate-600">
                  {cost.sms.inboundCount} in / {cost.sms.outboundCount} out @{" "}
                  {formatUsd(cost.sms.unitCostUsd, 3)}
                </td>
                <td className="py-2.5 text-right font-mono text-slate-900">
                  {formatUsd(cost.sms.totalUsd)}
                </td>
              </tr>
              <tr>
                <td className="py-2.5 pr-3 font-medium text-slate-900">Telnyx Inference</td>
                <td className="py-2.5 pr-3 font-mono text-slate-600">
                  {cost.inference.totalTokens.toLocaleString()} tok ({cost.inference.promptTokens}p /{" "}
                  {cost.inference.completionTokens}c)
                </td>
                <td className="py-2.5 text-right font-mono text-slate-900">
                  {formatUsd(cost.inference.totalUsd)}
                </td>
              </tr>
              <tr>
                <td className="py-2.5 pr-3 font-medium text-slate-900">Agent Browser</td>
                <td className="py-2.5 pr-3 font-mono text-slate-600">
                  {cost.browser.sessionCount} session{cost.browser.sessionCount === 1 ? "" : "s"} ·{" "}
                  {cost.browser.billedMinutes.toFixed(2)} min
                </td>
                <td className="py-2.5 text-right font-mono text-slate-900">
                  {formatUsd(cost.browser.totalUsd)}
                </td>
              </tr>
            </tbody>
            <tfoot>
              <tr className="border-t border-slate-200 font-semibold text-slate-900">
                <td className="pt-3 pr-3">Total Estimated Spend</td>
                <td className="pt-3 pr-3 font-mono text-[11px] font-normal text-slate-500">
                  Model: {cost.inference.model}
                </td>
                <td className="pt-3 text-right font-mono text-sm">
                  {formatUsd(cost.totalUsd)} USD
                </td>
              </tr>
            </tfoot>
          </table>
        </div>
      </section>
    </div>
  );
}
