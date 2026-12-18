import type { TelnyxCostBreakdown } from "@shared/task";
import type { AgentBindings } from "../env.ts";

export interface TelnyxPricingRates {
  /** Cost per SMS segment (inbound or outbound). Default: $0.004. */
  smsUnitUsd: number;
  /** Cost per 1M prompt tokens for Telnyx Inference. Default: $0.59. */
  inferencePromptPer1MUsd: number;
  /** Cost per 1M completion tokens for Telnyx Inference. Default: $0.79. */
  inferenceCompletionPer1MUsd: number;
  /** Cost per active Agent Browser minute. Default: $0.015. */
  browserPerMinuteUsd: number;
}

const DEFAULT_RATES: TelnyxPricingRates = {
  smsUnitUsd: 0.004,
  inferencePromptPer1MUsd: 0.59,
  inferenceCompletionPer1MUsd: 0.79,
  browserPerMinuteUsd: 0.015,
};

function parseRate(
  env: AgentBindings | undefined,
  key: keyof AgentBindings,
  fallback: number,
): number {
  const proc = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  const raw = (env?.[key] as string | undefined) ?? proc?.env?.[key as string];
  if (!raw) return fallback;
  const parsed = Number.parseFloat(raw);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : fallback;
}

export function resolvePricingRates(env?: AgentBindings): TelnyxPricingRates {
  return {
    smsUnitUsd: parseRate(env, "COST_SMS_UNIT_USD", DEFAULT_RATES.smsUnitUsd),
    inferencePromptPer1MUsd: parseRate(
      env,
      "COST_INFERENCE_PROMPT_PER_1M_USD",
      DEFAULT_RATES.inferencePromptPer1MUsd,
    ),
    inferenceCompletionPer1MUsd: parseRate(
      env,
      "COST_INFERENCE_COMPLETION_PER_1M_USD",
      DEFAULT_RATES.inferenceCompletionPer1MUsd,
    ),
    browserPerMinuteUsd: parseRate(
      env,
      "COST_BROWSER_PER_MINUTE_USD",
      DEFAULT_RATES.browserPerMinuteUsd,
    ),
  };
}

function roundUsd(value: number): number {
  return Math.round(value * 1_000_000) / 1_000_000;
}

export function estimateSmsSegments(text: string): number {
  const len = text.trim().length;
  if (len === 0) return 1;
  return Math.max(1, Math.ceil(len / 160));
}

export function createInitialCost(
  model: string,
  rates: TelnyxPricingRates = DEFAULT_RATES,
): TelnyxCostBreakdown {
  return {
    currency: "USD",
    sms: {
      inboundCount: 0,
      outboundCount: 0,
      unitCostUsd: rates.smsUnitUsd,
      totalUsd: 0,
    },
    inference: {
      model,
      promptTokens: 0,
      completionTokens: 0,
      totalTokens: 0,
      totalUsd: 0,
    },
    browser: {
      sessionCount: 0,
      durationMs: 0,
      billedMinutes: 0,
      ratePerMinuteUsd: rates.browserPerMinuteUsd,
      totalUsd: 0,
    },
    totalUsd: 0,
  };
}

export function recomputeCostTotals(
  cost: TelnyxCostBreakdown,
  rates: TelnyxPricingRates = DEFAULT_RATES,
): TelnyxCostBreakdown {
  const smsTotal = roundUsd((cost.sms.inboundCount + cost.sms.outboundCount) * rates.smsUnitUsd);
  const inferenceTotal = roundUsd(
    (cost.inference.promptTokens / 1_000_000) * rates.inferencePromptPer1MUsd +
      (cost.inference.completionTokens / 1_000_000) * rates.inferenceCompletionPer1MUsd,
  );
  const billedMinutes =
    cost.browser.durationMs > 0
      ? Math.max(0.01, Math.ceil((cost.browser.durationMs / 60_000) * 100) / 100)
      : 0;
  const browserTotal = roundUsd(billedMinutes * rates.browserPerMinuteUsd);
  const grandTotal = roundUsd(smsTotal + inferenceTotal + browserTotal);

  return {
    currency: "USD",
    sms: {
      ...cost.sms,
      unitCostUsd: rates.smsUnitUsd,
      totalUsd: smsTotal,
    },
    inference: {
      ...cost.inference,
      totalTokens: cost.inference.promptTokens + cost.inference.completionTokens,
      totalUsd: inferenceTotal,
    },
    browser: {
      ...cost.browser,
      billedMinutes,
      ratePerMinuteUsd: rates.browserPerMinuteUsd,
      totalUsd: browserTotal,
    },
    totalUsd: grandTotal,
  };
}

export function addSmsUsage(
  cost: TelnyxCostBreakdown,
  direction: "inbound" | "outbound",
  segments = 1,
  rates: TelnyxPricingRates = DEFAULT_RATES,
): TelnyxCostBreakdown {
  const next: TelnyxCostBreakdown = {
    ...cost,
    sms: {
      ...cost.sms,
      inboundCount: cost.sms.inboundCount + (direction === "inbound" ? segments : 0),
      outboundCount: cost.sms.outboundCount + (direction === "outbound" ? segments : 0),
    },
  };
  return recomputeCostTotals(next, rates);
}

export function addInferenceUsage(
  cost: TelnyxCostBreakdown,
  usage: { promptTokens: number; completionTokens: number; model?: string },
  rates: TelnyxPricingRates = DEFAULT_RATES,
): TelnyxCostBreakdown {
  const next: TelnyxCostBreakdown = {
    ...cost,
    inference: {
      ...cost.inference,
      model: usage.model ?? cost.inference.model,
      promptTokens: cost.inference.promptTokens + Math.max(0, usage.promptTokens),
      completionTokens: cost.inference.completionTokens + Math.max(0, usage.completionTokens),
    },
  };
  return recomputeCostTotals(next, rates);
}

export function setBrowserUsage(
  cost: TelnyxCostBreakdown,
  sessionCount: number,
  durationMs: number,
  rates: TelnyxPricingRates = DEFAULT_RATES,
): TelnyxCostBreakdown {
  const next: TelnyxCostBreakdown = {
    ...cost,
    browser: {
      ...cost.browser,
      sessionCount: Math.max(cost.browser.sessionCount, sessionCount),
      durationMs: Math.max(0, Math.round(durationMs)),
    },
  };
  return recomputeCostTotals(next, rates);
}
