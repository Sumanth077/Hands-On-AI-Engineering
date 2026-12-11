import { CheckCircle2, MessageSquareWarning, Send } from "lucide-react";
import type { ApprovalState } from "@shared/task";
import { formatTimestamp } from "../lib/api";
import { ApprovalStatusBadge } from "./StatusBadge";

interface ApprovalCardProps {
  approval: ApprovalState;
  userPhone: string;
}

export function ApprovalCard({ approval, userPhone }: ApprovalCardProps) {
  return (
    <section
      aria-labelledby="approval-heading"
      className="rounded border border-slate-200 bg-white p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
        <div className="flex items-center gap-2">
          {approval.status === "APPROVED" ? (
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
          ) : (
            <MessageSquareWarning className="h-4 w-4 text-amber-600" />
          )}
          <h3 id="approval-heading" className="text-xs font-semibold uppercase tracking-wider text-slate-700">
            Human-in-the-Loop SMS Approval
          </h3>
        </div>
        <ApprovalStatusBadge status={approval.status} />
      </div>

      {approval.status === "NOT_REQUESTED" ? (
        <p className="mt-3 text-xs text-slate-500">
          Approval prompt has not been dispatched yet. The agent will pause at the final
          confirmation step and text <span className="font-mono text-slate-700">{userPhone}</span>{" "}
          before submitting.
        </p>
      ) : (
        <div className="mt-4 space-y-3">
          {/* Outbound Prompt SMS */}
          <div className="rounded border border-slate-200 bg-slate-50 p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
              <span className="inline-flex items-center gap-1 font-medium text-slate-700">
                <Send className="h-3 w-3" />
                Outbound Prompt to {userPhone}
              </span>
              <span className="font-mono">{formatTimestamp(approval.requestedAt)}</span>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-800">
              {approval.promptText ?? "Reply YES to submit or NO to stop."}
            </p>
          </div>

          {/* Inbound User Reply */}
          {approval.replyText ? (
            <div
              className={`rounded border p-3.5 ${
                approval.status === "APPROVED"
                  ? "border-emerald-200 bg-emerald-50"
                  : "border-rose-200 bg-rose-50"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-medium text-slate-800">
                  Inbound Reply from <span className="font-mono">{userPhone}</span>
                </span>
                <span className="font-mono text-slate-600">
                  {formatTimestamp(approval.respondedAt)}
                </span>
              </div>
              <p className="mt-1.5 font-mono text-sm font-semibold text-slate-900">
                &ldquo;{approval.replyText}&rdquo;
              </p>
            </div>
          ) : (
            <div className="rounded border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900">
              Waiting for <span className="font-mono font-semibold">YES</span> or{" "}
              <span className="font-mono font-semibold">NO</span> SMS reply from{" "}
              <span className="font-mono">{userPhone}</span>. Submission is blocked until explicit
              approval arrives.
            </div>
          )}
        </div>
      )}
    </section>
  );
}
