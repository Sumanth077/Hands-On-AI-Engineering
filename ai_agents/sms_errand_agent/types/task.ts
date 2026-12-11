/**
 * Shared contract between `agent/` (Telnyx Edge Compute / ACP) and `web/` (React Dashboard + Demo Portal).
 *
 * Defines the canonical `ErrandTask` state persisted in Telnyx Stateful Actor / KV storage
 * and served over the read-only HTTP API (`GET /api/tasks` and `GET /api/tasks/:id`).
 */

/** Lifecycle states shown as real-time status badges on the Live Errand Dashboard. */
export type ErrandTaskStatus =
  | "RECEIVED"
  | "BROWSING"
  | "AWAITING_APPROVAL"
  | "COMPLETED"
  | "CANCELLED"
  | "FAILED";

/** Category of travel errand parsed from the inbound SMS. */
export type ErrandCategory = "flight" | "hotel" | "bundle";

/** Raw inbound SMS payload captured from Telnyx Messaging webhooks. */
export interface IncomingSms {
  telnyxMessageId: string;
  messagingProfileId?: string;
  /** Sender phone number in E.164 format (the user requesting the errand). */
  from: string;
  /** Recipient phone number in E.164 format (the agent's Telnyx number). */
  to: string;
  /** Original SMS text sent by the user. */
  text: string;
  /** ISO-8601 timestamp when the webhook was received. */
  receivedAt: string;
}

/** Structured booking intent extracted by the LLM from the inbound SMS. */
export interface ParsedErrandIntent {
  category: ErrandCategory;
  origin?: string;
  destination: string;
  /** ISO date string (YYYY-MM-DD) for flights. */
  departDate?: string;
  /** ISO date string (YYYY-MM-DD) for return flights. */
  returnDate?: string;
  /** ISO date string (YYYY-MM-DD) for hotel check-in. */
  checkInDate?: string;
  /** ISO date string (YYYY-MM-DD) for hotel check-out. */
  checkOutDate?: string;
  travelers: number;
  maxPriceUsd?: number;
  refundableOnly?: boolean;
  /** Preferred traveler details or special constraints mentioned in the SMS. */
  notes?: string;
}

/** Selected flight or hotel inventory item from the Horizon Stays & Flights portal. */
export interface BookingOption {
  id: string;
  kind: "flight" | "hotel";
  provider: string;
  title: string;
  subtitle?: string;
  refundable: boolean;
  cancellationPolicy: string;
  priceUsd: number;
  currency: "USD";
  /** Display-friendly key-value metadata (e.g. flight number, cabin, room type, dates). */
  details: Record<string, string>;
}

/** Passenger / guest information submitted on the booking checkout form. */
export interface TravelerFormDetails {
  firstName: string;
  lastName: string;
  email: string;
  phone: string;
  specialRequests?: string;
}

/**
 * Full deterministic form payload saved before pausing for user approval.
 * Enables seamless replay in a fresh Telnyx Agent Browser session if the original
 * session hits the 5-minute idle timeout before the user replies `YES`.
 */
export interface BookingFormData {
  portalUrl: string;
  optionId: string;
  searchQuery: {
    category: "flight" | "hotel";
    origin?: string;
    destination: string;
    startDate: string;
    endDate?: string;
    travelers: number;
    refundableOnly?: boolean;
  };
  traveler: TravelerFormDetails;
  /** Masked demo billing label (never stores real payment credentials). */
  paymentMethodLabel: string;
  promoCode?: string;
}

/** Tracks the isolated Telnyx Agent Browser session (`/v2/browser_sessions`) and replay state. */
export interface BrowserSessionState {
  sessionId: string;
  status: "active" | "idle_expired" | "replayed" | "closed";
  startedAt: string;
  lastActivityAt: string;
  /** Expected idle expiry timestamp (typically `lastActivityAt + 5 minutes`). */
  idleExpiresAt: string;
  endedAt?: string;
  /** Previous session ID if a fresh session was spawned to replay saved form data. */
  replayedFromSessionId?: string;
  replayCount: number;
  /** Cumulative active browser execution time in milliseconds across sessions for this task. */
  activeDurationMs: number;
}

/** Screenshot evidence captured during browser execution and displayed on the dashboard. */
export interface TaskScreenshot {
  id: string;
  stage:
    | "search_results"
    | "checkout_prefilled"
    | "confirmation_review"
    | "booking_confirmed"
    | "error";
  caption: string;
  /** Hosted URL or inline data URI (`data:image/png;base64,...`). */
  url: string;
  pageUrl?: string;
  capturedAt: string;
  width?: number;
  height?: number;
}

/** Human-in-the-loop SMS approval status (`YES` to submit, `NO` to cancel). */
export type ApprovalStatus = "NOT_REQUESTED" | "PENDING" | "APPROVED" | "REJECTED";

export interface ApprovalState {
  status: ApprovalStatus;
  requestedAt?: string;
  respondedAt?: string;
  promptSmsId?: string;
  promptText?: string;
  replySmsId?: string;
  replyText?: string;
}

/** Final confirmation details extracted after clicking submit on the booking portal. */
export interface BookingConfirmation {
  confirmationCode: string;
  confirmedAt: string;
  totalChargedUsd: number;
  summary: string;
}

/** Append-only audit timeline entry for live progress visibility. */
export interface TaskEvent {
  id: string;
  timestamp: string;
  type:
    | "sms_received"
    | "intent_parsed"
    | "browser_started"
    | "option_selected"
    | "form_filled"
    | "screenshot_captured"
    | "approval_requested"
    | "approval_received"
    | "session_replayed"
    | "booking_submitted"
    | "task_cancelled"
    | "error";
  message: string;
  metadata?: Record<string, string | number | boolean>;
}

/** Estimated Telnyx platform usage cost across Messaging, Inference, and Agent Browser. */
export interface TelnyxCostBreakdown {
  currency: "USD";
  sms: {
    inboundCount: number;
    outboundCount: number;
    unitCostUsd: number;
    totalUsd: number;
  };
  inference: {
    model: string;
    promptTokens: number;
    completionTokens: number;
    totalTokens: number;
    totalUsd: number;
  };
  browser: {
    sessionCount: number;
    durationMs: number;
    billedMinutes: number;
    ratePerMinuteUsd: number;
    totalUsd: number;
  };
  totalUsd: number;
}

/** Canonical persisted errand task record. */
export interface ErrandTask {
  /** Unique task identifier (e.g. `errand-<timestamp>-<shortId>`). */
  id: string;
  /** Durable actor / conversation identifier associated with this sender. */
  conversationId: string;
  status: ErrandTaskStatus;
  incomingSms: IncomingSms;
  parsedIntent?: ParsedErrandIntent;
  selectedOption?: BookingOption;
  formData?: BookingFormData;
  browserSession?: BrowserSessionState;
  screenshots: TaskScreenshot[];
  approval: ApprovalState;
  confirmation?: BookingConfirmation;
  events: TaskEvent[];
  /** ISO-8601 timestamps. */
  createdAt: string;
  updatedAt: string;
  completedAt?: string;
  /** Elapsed time in milliseconds from receipt to completion (or last update while active). */
  elapsedMs: number;
  cost: TelnyxCostBreakdown;
  error?: {
    code: string;
    message: string;
    at: string;
  };
}

/** Response envelope for `GET /api/tasks`. */
export interface TaskListResponse {
  tasks: ErrandTask[];
  total?: number;
  updatedAt: string;
}

/** Response envelope for `GET /api/tasks/:id`. */
export interface TaskDetailResponse {
  task: ErrandTask;
}
