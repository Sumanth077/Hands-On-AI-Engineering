import type { ApprovalStatus, ErrandTaskStatus } from "@shared/task";

const TASK_STATUS_STYLES: Record<
  ErrandTaskStatus,
  { label: string; classes: string; dot: string }
> = {
  RECEIVED: {
    label: "RECEIVED",
    classes: "border-slate-300 bg-slate-100 text-slate-800",
    dot: "bg-slate-500",
  },
  BROWSING: {
    label: "BROWSING",
    classes: "border-blue-200 bg-blue-50 text-blue-800",
    dot: "bg-blue-600",
  },
  AWAITING_APPROVAL: {
    label: "AWAITING_APPROVAL",
    classes: "border-amber-300 bg-amber-50 text-amber-900",
    dot: "bg-amber-600",
  },
  COMPLETED: {
    label: "COMPLETED",
    classes: "border-emerald-200 bg-emerald-50 text-emerald-800",
    dot: "bg-emerald-600",
  },
  CANCELLED: {
    label: "CANCELLED",
    classes: "border-slate-200 bg-slate-50 text-slate-600",
    dot: "bg-slate-400",
  },
  FAILED: {
    label: "FAILED",
    classes: "border-rose-200 bg-rose-50 text-rose-800",
    dot: "bg-rose-600",
  },
};

const APPROVAL_STATUS_STYLES: Record<ApprovalStatus, { label: string; classes: string }> = {
  NOT_REQUESTED: {
    label: "NOT REQUESTED",
    classes: "border-slate-200 bg-slate-50 text-slate-600",
  },
  PENDING: {
    label: "PENDING",
    classes: "border-amber-300 bg-amber-50 text-amber-900",
  },
  APPROVED: {
    label: "APPROVED",
    classes: "border-emerald-200 bg-emerald-50 text-emerald-800",
  },
  REJECTED: {
    label: "REJECTED",
    classes: "border-rose-200 bg-rose-50 text-rose-800",
  },
};

export function TaskStatusBadge({ status }: { status: ErrandTaskStatus }) {
  const style = TASK_STATUS_STYLES[status];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] font-medium ${style.classes}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${style.dot}`} />
      {style.label}
    </span>
  );
}

export function ApprovalStatusBadge({ status }: { status: ApprovalStatus }) {
  const style = APPROVAL_STATUS_STYLES[status];
  return (
    <span
      className={`inline-flex items-center rounded border px-2 py-0.5 font-mono text-[11px] font-medium ${style.classes}`}
    >
      {style.label}
    </span>
  );
}
