import type { ErrandTask } from "@shared/task";

/**
 * Renders crisp inline SVG mock browser captures so Preview Mode immediately demonstrates
 * the screenshot gallery even before the live Telnyx Agent Browser backend is connected.
 */
function makeMockBrowserSvg(options: {
  url: string;
  heading: string;
  badge: string;
  badgeColor: string;
  lines: string[];
  buttonLabel: string;
}): string {
  const esc = (s: string) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  const rows = options.lines
    .map(
      (line, idx) =>
        `<text x="36" y="${132 + idx * 24}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="13" fill="#334155">${esc(line)}</text>`,
    )
    .join("");

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450" viewBox="0 0 800 450">
  <rect width="800" height="450" fill="#f8fafc"/>
  <rect x="0" y="0" width="800" height="40" fill="#ffffff"/>
  <line x1="0" y1="40" x2="800" y2="40" stroke="#e2e8f0" stroke-width="1"/>
  <circle cx="20" cy="20" r="5" fill="#cbd5e1"/>
  <circle cx="36" cy="20" r="5" fill="#cbd5e1"/>
  <circle cx="52" cy="20" r="5" fill="#cbd5e1"/>
  <rect x="76" y="10" width="540" height="20" rx="4" fill="#f1f5f9" stroke="#e2e8f0"/>
  <text x="86" y="24" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11" fill="#475569">${esc(options.url)}</text>
  <rect x="24" y="60" width="752" height="366" rx="6" fill="#ffffff" stroke="#e2e8f0"/>
  <text x="36" y="92" font-family="Inter, system-ui, sans-serif" font-size="18" font-weight="600" fill="#0f172a">${esc(options.heading)}</text>
  <rect x="590" y="74" width="170" height="26" rx="4" fill="${options.badgeColor}"/>
  <text x="675" y="91" text-anchor="middle" font-family="Inter, system-ui, sans-serif" font-size="11" font-weight="600" fill="#0f172a">${esc(options.badge)}</text>
  <line x1="36" y1="108" x2="764" y2="108" stroke="#e2e8f0" stroke-width="1"/>
  ${rows}
  <rect x="36" y="362" width="240" height="40" rx="6" fill="#0f172a"/>
  <text x="156" y="387" text-anchor="middle" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="600" fill="#ffffff">${esc(options.buttonLabel)}</text>
</svg>`;

  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

export const MOCK_ERRAND_TASKS: ErrandTask[] = [
  {
    id: "errand-20261211-9a4f",
    conversationId: "conv-+14155550192",
    status: "AWAITING_APPROVAL",
    incomingSms: {
      telnyxMessageId: "40319420-8a11-4d8c-b91e-102938475601",
      messagingProfileId: "mp-horizon-demo",
      from: "+14155550192",
      to: "+18885550100",
      text: "Book a refundable nonstop flight from SFO to JFK on Dec 18 for Alex Rivera (alex@acme.io). Keep it under $450.",
      receivedAt: "2026-12-11T10:18:04.000Z",
    },
    parsedIntent: {
      category: "flight",
      origin: "SFO",
      destination: "JFK",
      departDate: "2026-12-18",
      travelers: 1,
      maxPriceUsd: 450,
      refundableOnly: true,
      notes: "Nonstop preferred; traveler Alex Rivera (alex@acme.io)",
    },
    selectedOption: {
      id: "flt-sfo-jfk-flex",
      kind: "flight",
      provider: "Horizon Air",
      title: "Horizon Air HA-402 · SFO → JFK",
      subtitle: "San Francisco to New York (JFK) · Main Cabin Flex",
      refundable: true,
      cancellationPolicy: "100% Refundable — Free cancellation up to 2 hours before departure.",
      priceUsd: 420,
      currency: "USD",
      details: {
        "Flight Number": "HA-402",
        Route: "SFO → JFK (Nonstop)",
        Departure: "08:15 AM PST",
        Arrival: "04:40 PM EST",
        Cabin: "Main Cabin Flex",
      },
    },
    formData: {
      portalUrl: "http://localhost:5173/book",
      optionId: "flt-sfo-jfk-flex",
      searchQuery: {
        category: "flight",
        origin: "SFO",
        destination: "JFK",
        startDate: "2026-12-18",
        travelers: 1,
        refundableOnly: true,
      },
      traveler: {
        firstName: "Alex",
        lastName: "Rivera",
        email: "alex@acme.io",
        phone: "+14155550192",
        specialRequests: "Aisle seat if available",
      },
      paymentMethodLabel: "Corporate Virtual Card •••• 4242",
    },
    browserSession: {
      sessionId: "bsess_01JFQ7X29B8T5R",
      status: "active",
      startedAt: "2026-12-11T10:18:06.100Z",
      lastActivityAt: "2026-12-11T10:18:24.800Z",
      idleExpiresAt: "2026-12-11T10:23:24.800Z",
      replayCount: 0,
      activeDurationMs: 18700,
    },
    screenshots: [
      {
        id: "shot-1",
        stage: "search_results",
        caption: "Filtered Flights SFO → JFK (Refundable Only enabled) — 1 match under $450",
        url: makeMockBrowserSvg({
          url: "http://localhost:5173/book?category=flight&origin=SFO&destination=JFK&refundableOnly=true",
          heading: "Horizon Stays & Flights — Search Results",
          badge: "100% Refundable",
          badgeColor: "#d1fae5",
          lines: [
            "Filter: Flights | SFO -> JFK | 2026-12-18 | Refundable Only: ON",
            "Result 1: Horizon Air HA-402 · SFO -> JFK (Nonstop, 5h 25m)",
            "Fare: $420 USD ($358 base + $62 taxes & fees)",
            "Policy: Free cancellation up to 2 hours before departure",
          ],
          buttonLabel: "Select Option",
        }),
        pageUrl: "http://localhost:5173/book?category=flight&origin=SFO&destination=JFK&refundableOnly=true",
        capturedAt: "2026-12-11T10:18:13.400Z",
        width: 800,
        height: 450,
      },
      {
        id: "shot-2",
        stage: "checkout_prefilled",
        caption: "Step 2 Traveler Details filled for Alex Rivera",
        url: makeMockBrowserSvg({
          url: "http://localhost:5173/book#step-2-details",
          heading: "Step 2 of 3 — Traveler Details",
          badge: "Form Filled",
          badgeColor: "#dbeafe",
          lines: [
            "First Name: Alex                  Last Name: Rivera",
            "Email: alex@acme.io               Phone: +14155550192",
            "Payment Method: Corporate Virtual Card •••• 4242",
            "Special Requests: Aisle seat if available",
          ],
          buttonLabel: "Continue to Review",
        }),
        pageUrl: "http://localhost:5173/book",
        capturedAt: "2026-12-11T10:18:19.200Z",
        width: 800,
        height: 450,
      },
      {
        id: "shot-3",
        stage: "confirmation_review",
        caption: "Paused at Step 3 Final Review — awaiting user SMS YES/NO confirmation",
        url: makeMockBrowserSvg({
          url: "http://localhost:5173/book#step-3-review",
          heading: "Step 3 of 3 — Final Review & Confirmation",
          badge: "PAUSED FOR SMS YES",
          badgeColor: "#fef3c7",
          lines: [
            "Trip: Horizon Air HA-402 · SFO -> JFK · 2026-12-18 (1 traveler)",
            "Refundability: 100% Refundable (Main Cabin Flex)",
            "Traveler: Alex Rivera <alex@acme.io> · Corporate Card •••• 4242",
            "Total Due: $420.00 USD (Base $358 + Taxes $62)",
          ],
          buttonLabel: "Confirm & Submit Booking",
        }),
        pageUrl: "http://localhost:5173/book",
        capturedAt: "2026-12-11T10:18:24.800Z",
        width: 800,
        height: 450,
      },
    ],
    approval: {
      status: "PENDING",
      requestedAt: "2026-12-11T10:18:25.300Z",
      promptSmsId: "40319420-8a11-4d8c-b91e-102938475602",
      promptText:
        "Ready to book Horizon Air HA-402 (SFO→JFK, Dec 18, 100% Refundable) for Alex Rivera at $420.00 on Corporate Virtual Card •••• 4242. Reply YES to submit or NO to stop.",
    },
    events: [
      {
        id: "evt-1",
        timestamp: "2026-12-11T10:18:04.000Z",
        type: "sms_received",
        message: "Inbound SMS received from +14155550192.",
      },
      {
        id: "evt-2",
        timestamp: "2026-12-11T10:18:05.600Z",
        type: "intent_parsed",
        message: "Parsed flight request: SFO → JFK on 2026-12-18, refundable only, max $450.",
      },
      {
        id: "evt-3",
        timestamp: "2026-12-11T10:18:06.100Z",
        type: "browser_started",
        message: "Started Telnyx Agent Browser session bsess_01JFQ7X29B8T5R.",
      },
      {
        id: "evt-4",
        timestamp: "2026-12-11T10:18:14.200Z",
        type: "option_selected",
        message: "Selected Horizon Air HA-402 ($420, 100% Refundable).",
      },
      {
        id: "evt-5",
        timestamp: "2026-12-11T10:18:20.000Z",
        type: "form_filled",
        message: "Filled traveler details and saved deterministic form payload for timeout replay.",
      },
      {
        id: "evt-6",
        timestamp: "2026-12-11T10:18:24.800Z",
        type: "screenshot_captured",
        message: "Captured Step 3 confirmation review screenshot and paused before submission.",
      },
      {
        id: "evt-7",
        timestamp: "2026-12-11T10:18:25.300Z",
        type: "approval_requested",
        message: "Sent outbound SMS requesting YES/NO approval.",
      },
    ],
    createdAt: "2026-12-11T10:18:04.000Z",
    updatedAt: "2026-12-11T10:18:25.300Z",
    elapsedMs: 21300,
    cost: {
      currency: "USD",
      sms: {
        inboundCount: 1,
        outboundCount: 1,
        unitCostUsd: 0.004,
        totalUsd: 0.008,
      },
      inference: {
        model: "meta-llama/Llama-3.3-70B-Instruct",
        promptTokens: 1480,
        completionTokens: 290,
        totalTokens: 1770,
        totalUsd: 0.0014,
      },
      browser: {
        sessionCount: 1,
        durationMs: 18700,
        billedMinutes: 0.32,
        ratePerMinuteUsd: 0.015,
        totalUsd: 0.0048,
      },
      totalUsd: 0.0142,
    },
  },
  {
    id: "errand-20261211-4c2b",
    conversationId: "conv-+15125550148",
    status: "COMPLETED",
    incomingSms: {
      telnyxMessageId: "40319420-8a11-4d8c-b91e-202938475711",
      messagingProfileId: "mp-horizon-demo",
      from: "+15125550148",
      to: "+18885550100",
      text: "Need a refundable hotel in Downtown Austin checking in Dec 20 for Jordan Kim (jordan@northstar.dev).",
      receivedAt: "2026-12-11T09:42:10.000Z",
    },
    parsedIntent: {
      category: "hotel",
      destination: "Austin",
      checkInDate: "2026-12-20",
      checkOutDate: "2026-12-22",
      travelers: 1,
      refundableOnly: true,
    },
    selectedOption: {
      id: "htl-aus-downtown-flex",
      kind: "hotel",
      provider: "Horizon Stays",
      title: "Congress Avenue Grand · Downtown Austin",
      subtitle: "Austin, TX · Executive King Suite (Flexible Rate)",
      refundable: true,
      cancellationPolicy: "100% Refundable — Free cancellation up to 24 hours before arrival.",
      priceUsd: 245,
      currency: "USD",
      details: {
        Property: "Congress Avenue Grand",
        Neighborhood: "Downtown, Austin",
        "Room Type": "Executive King Suite",
        CheckIn: "3:00 PM",
      },
    },
    formData: {
      portalUrl: "http://localhost:5173/book",
      optionId: "htl-aus-downtown-flex",
      searchQuery: {
        category: "hotel",
        destination: "Austin",
        startDate: "2026-12-20",
        endDate: "2026-12-22",
        travelers: 1,
        refundableOnly: true,
      },
      traveler: {
        firstName: "Jordan",
        lastName: "Kim",
        email: "jordan@northstar.dev",
        phone: "+15125550148",
      },
      paymentMethodLabel: "Corporate Virtual Card •••• 4242",
    },
    browserSession: {
      sessionId: "bsess_01JFQ6REPLAY02",
      status: "replayed",
      startedAt: "2026-12-11T09:49:16.000Z",
      lastActivityAt: "2026-12-11T09:49:30.200Z",
      idleExpiresAt: "2026-12-11T09:54:30.200Z",
      endedAt: "2026-12-11T09:49:31.000Z",
      replayedFromSessionId: "bsess_01JFQ6INIT0001",
      replayCount: 1,
      activeDurationMs: 31400,
    },
    screenshots: [
      {
        id: "shot-aus-1",
        stage: "confirmation_review",
        caption: "Initial session paused at Final Review (expired after 5m idle wait)",
        url: makeMockBrowserSvg({
          url: "http://localhost:5173/book#step-3-review",
          heading: "Step 3 of 3 — Final Review (Austin Hotel)",
          badge: "100% Refundable",
          badgeColor: "#d1fae5",
          lines: [
            "Stay: Congress Avenue Grand · Downtown Austin",
            "Dates: 2026-12-20 to 2026-12-22 · Executive King Suite",
            "Guest: Jordan Kim <jordan@northstar.dev>",
            "Total Due: $245.00 USD (Base $210 + Taxes $35)",
          ],
          buttonLabel: "Confirm & Submit Booking",
        }),
        pageUrl: "http://localhost:5173/book",
        capturedAt: "2026-12-11T09:42:28.100Z",
        width: 800,
        height: 450,
      },
      {
        id: "shot-aus-2",
        stage: "booking_confirmed",
        caption: "Replayed in fresh session after 7m wait & confirmed (HRZ-518904)",
        url: makeMockBrowserSvg({
          url: "http://localhost:5173/book#confirmed",
          heading: "Booking Confirmed — Horizon Stays & Flights",
          badge: "CONFIRMED · HRZ-518904",
          badgeColor: "#d1fae5",
          lines: [
            "Confirmation Code: HRZ-518904",
            "Property: Congress Avenue Grand · Downtown Austin",
            "Guest: Jordan Kim · Corporate Virtual Card •••• 4242",
            "Total Charged: $245.00 USD · Confirmed 2026-12-11T09:49:30Z",
          ],
          buttonLabel: "Receipt Saved",
        }),
        pageUrl: "http://localhost:5173/book",
        capturedAt: "2026-12-11T09:49:30.200Z",
        width: 800,
        height: 450,
      },
    ],
    approval: {
      status: "APPROVED",
      requestedAt: "2026-12-11T09:42:29.000Z",
      respondedAt: "2026-12-11T09:49:15.100Z",
      promptSmsId: "sms-aus-prompt",
      promptText:
        "Ready to book Congress Avenue Grand (Austin, Dec 20–22, 100% Refundable) for Jordan Kim at $245.00. Reply YES to submit or NO to stop.",
      replySmsId: "sms-aus-reply",
      replyText: "YES",
    },
    confirmation: {
      confirmationCode: "HRZ-518904",
      confirmedAt: "2026-12-11T09:49:30.200Z",
      totalChargedUsd: 245,
      summary: "Congress Avenue Grand · Executive King Suite (2026-12-20 → 2026-12-22)",
    },
    events: [
      {
        id: "evt-a1",
        timestamp: "2026-12-11T09:42:10.000Z",
        type: "sms_received",
        message: "Inbound SMS received from +15125550148.",
      },
      {
        id: "evt-a2",
        timestamp: "2026-12-11T09:42:28.100Z",
        type: "approval_requested",
        message: "Paused at final confirmation and texted approval prompt.",
      },
      {
        id: "evt-a3",
        timestamp: "2026-12-11T09:49:15.100Z",
        type: "approval_received",
        message: "User replied YES (6m 46s later — original browser session idle-expired).",
      },
      {
        id: "evt-a4",
        timestamp: "2026-12-11T09:49:16.000Z",
        type: "session_replayed",
        message:
          "Spun up fresh session bsess_01JFQ6REPLAY02 and replayed saved formData payload.",
      },
      {
        id: "evt-a5",
        timestamp: "2026-12-11T09:49:30.200Z",
        type: "booking_submitted",
        message: "Clicked Confirm & Submit Booking. Confirmation HRZ-518904 texted to user.",
      },
    ],
    createdAt: "2026-12-11T09:42:10.000Z",
    updatedAt: "2026-12-11T09:49:31.000Z",
    completedAt: "2026-12-11T09:49:31.000Z",
    elapsedMs: 36800,
    cost: {
      currency: "USD",
      sms: {
        inboundCount: 2,
        outboundCount: 2,
        unitCostUsd: 0.004,
        totalUsd: 0.016,
      },
      inference: {
        model: "meta-llama/Llama-3.3-70B-Instruct",
        promptTokens: 1920,
        completionTokens: 340,
        totalTokens: 2260,
        totalUsd: 0.0018,
      },
      browser: {
        sessionCount: 2,
        durationMs: 31400,
        billedMinutes: 0.53,
        ratePerMinuteUsd: 0.015,
        totalUsd: 0.008,
      },
      totalUsd: 0.0258,
    },
  },
  {
    id: "errand-20261211-1e7d",
    conversationId: "conv-+13125550177",
    status: "CANCELLED",
    incomingSms: {
      telnyxMessageId: "40319420-8a11-4d8c-b91e-302938475899",
      messagingProfileId: "mp-horizon-demo",
      from: "+13125550177",
      to: "+18885550100",
      text: "Find me a cheap flight from Chicago to Miami next Friday for Sam Patel.",
      receivedAt: "2026-12-11T09:10:02.000Z",
    },
    parsedIntent: {
      category: "flight",
      origin: "ORD",
      destination: "MIA",
      departDate: "2026-12-18",
      travelers: 1,
      refundableOnly: false,
    },
    selectedOption: {
      id: "flt-ord-mia-basic",
      kind: "flight",
      provider: "Horizon Air",
      title: "Horizon Air HA-541 · ORD → MIA",
      subtitle: "Chicago to Miami (MIA) · Basic Economy",
      refundable: false,
      cancellationPolicy: "Non-refundable — No cancellations or seat selection.",
      priceUsd: 199,
      currency: "USD",
      details: {
        "Flight Number": "HA-541",
        Route: "ORD → MIA (Nonstop)",
        Cabin: "Basic Economy",
      },
    },
    browserSession: {
      sessionId: "bsess_01JFQ5CANCEL09",
      status: "closed",
      startedAt: "2026-12-11T09:10:04.200Z",
      lastActivityAt: "2026-12-11T09:10:19.000Z",
      idleExpiresAt: "2026-12-11T09:15:19.000Z",
      endedAt: "2026-12-11T09:10:52.000Z",
      replayCount: 0,
      activeDurationMs: 14800,
    },
    screenshots: [
      {
        id: "shot-mia-1",
        stage: "confirmation_review",
        caption: "Paused at Step 3 — User rejected because fare was Non-refundable",
        url: makeMockBrowserSvg({
          url: "http://localhost:5173/book#step-3-review",
          heading: "Step 3 of 3 — Final Review (ORD → MIA)",
          badge: "Non-refundable",
          badgeColor: "#fee2e2",
          lines: [
            "Trip: Horizon Air HA-541 · ORD -> MIA · 2026-12-18",
            "Policy: Non-refundable Basic Economy",
            "Traveler: Sam Patel · Total Due: $199.00 USD",
            "Status: Cancelled by user reply NO",
          ],
          buttonLabel: "Submission Aborted",
        }),
        pageUrl: "http://localhost:5173/book",
        capturedAt: "2026-12-11T09:10:19.000Z",
        width: 800,
        height: 450,
      },
    ],
    approval: {
      status: "REJECTED",
      requestedAt: "2026-12-11T09:10:19.500Z",
      respondedAt: "2026-12-11T09:10:51.000Z",
      promptSmsId: "sms-mia-prompt",
      promptText:
        "Ready to book Horizon Air HA-541 (ORD→MIA, Dec 18, Non-refundable) for Sam Patel at $199.00. Reply YES to submit or NO to stop.",
      replySmsId: "sms-mia-reply",
      replyText: "NO",
    },
    events: [
      {
        id: "evt-c1",
        timestamp: "2026-12-11T09:10:02.000Z",
        type: "sms_received",
        message: "Inbound SMS received from +13125550177.",
      },
      {
        id: "evt-c2",
        timestamp: "2026-12-11T09:10:19.500Z",
        type: "approval_requested",
        message: "Paused before checkout submission and requested SMS confirmation.",
      },
      {
        id: "evt-c3",
        timestamp: "2026-12-11T09:10:51.000Z",
        type: "task_cancelled",
        message: "User replied NO. Closed browser session without submitting booking.",
      },
    ],
    createdAt: "2026-12-11T09:10:02.000Z",
    updatedAt: "2026-12-11T09:10:52.000Z",
    completedAt: "2026-12-11T09:10:52.000Z",
    elapsedMs: 17500,
    cost: {
      currency: "USD",
      sms: {
        inboundCount: 2,
        outboundCount: 2,
        unitCostUsd: 0.004,
        totalUsd: 0.016,
      },
      inference: {
        model: "meta-llama/Llama-3.3-70B-Instruct",
        promptTokens: 1210,
        completionTokens: 210,
        totalTokens: 1420,
        totalUsd: 0.0011,
      },
      browser: {
        sessionCount: 1,
        durationMs: 14800,
        billedMinutes: 0.25,
        ratePerMinuteUsd: 0.015,
        totalUsd: 0.0038,
      },
      totalUsd: 0.0209,
    },
  },
];
