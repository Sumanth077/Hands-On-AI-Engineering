import type { BookingOption } from "@shared/task";

export interface CatalogItem extends BookingOption {
  originCode?: string;
  originCity?: string;
  destinationCode: string;
  destinationCity: string;
  /** Aliases matched during case-insensitive search (e.g. NYC, Manhattan, JFK). */
  searchAliases: string[];
  basePriceUsd: number;
  taxesAndFeesUsd: number;
  /** Short badge summary shown in search cards (e.g. "Nonstop · 5h 25m" or "King Room · Breakfast incl."). */
  highlight: string;
}

export const PAYMENT_METHODS = [
  "Corporate Virtual Card •••• 4242",
  "Personal Travel Card •••• 8819",
  "Executive Amex •••• 1004",
] as const;

export const CATALOG_ITEMS: readonly CatalogItem[] = [
  // =========================================================================
  // FLIGHTS (8 deterministic options across refundable & non-refundable tiers)
  // =========================================================================
  {
    id: "flt-sfo-jfk-flex",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-402 · SFO → JFK",
    subtitle: "San Francisco to New York (JFK) · Main Cabin Flex",
    originCode: "SFO",
    originCity: "San Francisco",
    destinationCode: "JFK",
    destinationCity: "New York",
    searchAliases: ["sfo", "san francisco", "jfk", "nyc", "new york", "manhattan"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation up to 2 hours before departure.",
    basePriceUsd: 358,
    taxesAndFeesUsd: 62,
    priceUsd: 420,
    currency: "USD",
    highlight: "Nonstop · 5h 25m · Departs 08:15 AM",
    details: {
      "Flight Number": "HA-402",
      Route: "SFO → JFK (Nonstop)",
      Departure: "08:15 AM PST",
      Arrival: "04:40 PM EST",
      Duration: "5h 25m",
      Cabin: "Main Cabin Flex",
      Baggage: "Carry-on + 1 checked bag included",
    },
  },
  {
    id: "flt-sfo-jfk-basic",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-118 · SFO → JFK",
    subtitle: "San Francisco to New York (JFK) · Basic Economy",
    originCode: "SFO",
    originCity: "San Francisco",
    destinationCode: "JFK",
    destinationCity: "New York",
    searchAliases: ["sfo", "san francisco", "jfk", "nyc", "new york", "manhattan"],
    refundable: false,
    cancellationPolicy: "Non-refundable — No refunds or changes after 24 hours.",
    basePriceUsd: 245,
    taxesAndFeesUsd: 54,
    priceUsd: 299,
    currency: "USD",
    highlight: "Nonstop · 5h 30m · Departs 06:30 AM",
    details: {
      "Flight Number": "HA-118",
      Route: "SFO → JFK (Nonstop)",
      Departure: "06:30 AM PST",
      Arrival: "03:00 PM EST",
      Duration: "5h 30m",
      Cabin: "Basic Economy",
      Baggage: "Personal item only",
    },
  },
  {
    id: "flt-sfo-aus-flex",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-214 · SFO → AUS",
    subtitle: "San Francisco to Austin (AUS) · Main Cabin Flex",
    originCode: "SFO",
    originCity: "San Francisco",
    destinationCode: "AUS",
    destinationCity: "Austin",
    searchAliases: ["sfo", "san francisco", "aus", "austin", "texas"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Full cash refund anytime before boarding.",
    basePriceUsd: 268,
    taxesAndFeesUsd: 47,
    priceUsd: 315,
    currency: "USD",
    highlight: "Nonstop · 3h 35m · Departs 09:40 AM",
    details: {
      "Flight Number": "HA-214",
      Route: "SFO → AUS (Nonstop)",
      Departure: "09:40 AM PST",
      Arrival: "03:15 PM CST",
      Duration: "3h 35m",
      Cabin: "Main Cabin Flex",
      Baggage: "Carry-on + 1 checked bag included",
    },
  },
  {
    id: "flt-sfo-aus-saver",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-209 · SFO → AUS",
    subtitle: "San Francisco to Austin (AUS) · Economy Saver",
    originCode: "SFO",
    originCity: "San Francisco",
    destinationCode: "AUS",
    destinationCity: "Austin",
    searchAliases: ["sfo", "san francisco", "aus", "austin", "texas"],
    refundable: false,
    cancellationPolicy: "Non-refundable — Credit only minus $75 change fee.",
    basePriceUsd: 179,
    taxesAndFeesUsd: 40,
    priceUsd: 219,
    currency: "USD",
    highlight: "Nonstop · 3h 40m · Departs 01:50 PM",
    details: {
      "Flight Number": "HA-209",
      Route: "SFO → AUS (Nonstop)",
      Departure: "01:50 PM PST",
      Arrival: "07:30 PM CST",
      Duration: "3h 40m",
      Cabin: "Economy Saver",
      Baggage: "Carry-on included",
    },
  },
  {
    id: "flt-ord-mia-flex",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-550 · ORD → MIA",
    subtitle: "Chicago to Miami (MIA) · Main Cabin Flex",
    originCode: "ORD",
    originCity: "Chicago",
    destinationCode: "MIA",
    destinationCity: "Miami",
    searchAliases: ["ord", "chicago", "mia", "miami", "florida"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation up to 2 hours before departure.",
    basePriceUsd: 292,
    taxesAndFeesUsd: 48,
    priceUsd: 340,
    currency: "USD",
    highlight: "Nonstop · 3h 10m · Departs 10:05 AM",
    details: {
      "Flight Number": "HA-550",
      Route: "ORD → MIA (Nonstop)",
      Departure: "10:05 AM CST",
      Arrival: "02:15 PM EST",
      Duration: "3h 10m",
      Cabin: "Main Cabin Flex",
      Baggage: "Carry-on + 1 checked bag included",
    },
  },
  {
    id: "flt-ord-mia-basic",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-541 · ORD → MIA",
    subtitle: "Chicago to Miami (MIA) · Basic Economy",
    originCode: "ORD",
    originCity: "Chicago",
    destinationCode: "MIA",
    destinationCity: "Miami",
    searchAliases: ["ord", "chicago", "mia", "miami", "florida"],
    refundable: false,
    cancellationPolicy: "Non-refundable — No cancellations or seat selection.",
    basePriceUsd: 164,
    taxesAndFeesUsd: 35,
    priceUsd: 199,
    currency: "USD",
    highlight: "Nonstop · 3h 15m · Departs 07:10 AM",
    details: {
      "Flight Number": "HA-541",
      Route: "ORD → MIA (Nonstop)",
      Departure: "07:10 AM CST",
      Arrival: "11:25 AM EST",
      Duration: "3h 15m",
      Cabin: "Basic Economy",
      Baggage: "Personal item only",
    },
  },
  {
    id: "flt-lax-sea-flex",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-712 · LAX → SEA",
    subtitle: "Los Angeles to Seattle (SEA) · Main Cabin Flex",
    originCode: "LAX",
    originCity: "Los Angeles",
    destinationCode: "SEA",
    destinationCity: "Seattle",
    searchAliases: ["lax", "los angeles", "sea", "seattle", "washington"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation and same-day standby.",
    basePriceUsd: 214,
    taxesAndFeesUsd: 36,
    priceUsd: 250,
    currency: "USD",
    highlight: "Nonstop · 2h 45m · Departs 11:20 AM",
    details: {
      "Flight Number": "HA-712",
      Route: "LAX → SEA (Nonstop)",
      Departure: "11:20 AM PST",
      Arrival: "02:05 PM PST",
      Duration: "2h 45m",
      Cabin: "Main Cabin Flex",
      Baggage: "Carry-on + 1 checked bag included",
    },
  },
  {
    id: "flt-jfk-bos-basic",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-308 · JFK → BOS",
    subtitle: "New York to Boston (BOS) · Economy Saver",
    originCode: "JFK",
    originCity: "New York",
    destinationCode: "BOS",
    destinationCity: "Boston",
    searchAliases: ["jfk", "nyc", "new york", "bos", "boston"],
    refundable: false,
    cancellationPolicy: "Non-refundable — Fare forfeited on cancellation.",
    basePriceUsd: 118,
    taxesAndFeesUsd: 31,
    priceUsd: 149,
    currency: "USD",
    highlight: "Nonstop · 1h 15m · Departs 04:00 PM",
    details: {
      "Flight Number": "HA-308",
      Route: "JFK → BOS (Nonstop)",
      Departure: "04:00 PM EST",
      Arrival: "05:15 PM EST",
      Duration: "1h 15m",
      Cabin: "Economy Saver",
      Baggage: "Carry-on included",
    },
  },

  // =========================================================================
  // HOTELS (8 deterministic options across refundable & non-refundable tiers)
  // =========================================================================
  {
    id: "htl-nyc-midtown-flex",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "The Mercer Row Hotel · Midtown Manhattan",
    subtitle: "New York, NY · Deluxe King Room (Flexible Rate)",
    destinationCode: "NYC",
    destinationCity: "New York",
    searchAliases: ["nyc", "new york", "manhattan", "jfk", "midtown"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation until 6:00 PM day prior to check-in.",
    basePriceUsd: 265,
    taxesAndFeesUsd: 45,
    priceUsd: 310,
    currency: "USD",
    highlight: "4.7 ★ · King Room · Wi-Fi & Breakfast",
    details: {
      Property: "The Mercer Row Hotel",
      Neighborhood: "Midtown West, New York",
      "Room Type": "Deluxe King Room",
      Amenities: "High-speed Wi-Fi, Workspace, Breakfast included",
      CheckIn: "3:00 PM",
      CheckOut: "12:00 PM",
    },
  },
  {
    id: "htl-nyc-soho-nonref",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Canal Street Loft Suites · SoHo",
    subtitle: "New York, NY · Compact Queen Studio (Prepay Saver)",
    destinationCode: "NYC",
    destinationCity: "New York",
    searchAliases: ["nyc", "new york", "manhattan", "jfk", "soho"],
    refundable: false,
    cancellationPolicy: "Non-refundable — Prepaid rate cannot be cancelled or modified.",
    basePriceUsd: 198,
    taxesAndFeesUsd: 37,
    priceUsd: 235,
    currency: "USD",
    highlight: "4.4 ★ · Queen Studio · Express Check-in",
    details: {
      Property: "Canal Street Loft Suites",
      Neighborhood: "SoHo, New York",
      "Room Type": "Compact Queen Studio",
      Amenities: "Wi-Fi, Fitness Center",
      CheckIn: "4:00 PM",
      CheckOut: "11:00 AM",
    },
  },
  {
    id: "htl-aus-downtown-flex",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Congress Avenue Grand · Downtown Austin",
    subtitle: "Austin, TX · Executive King Suite (Flexible Rate)",
    destinationCode: "AUS",
    destinationCity: "Austin",
    searchAliases: ["aus", "austin", "texas", "downtown"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation up to 24 hours before arrival.",
    basePriceUsd: 210,
    taxesAndFeesUsd: 35,
    priceUsd: 245,
    currency: "USD",
    highlight: "4.8 ★ · King Suite · Rooftop Pool & Wi-Fi",
    details: {
      Property: "Congress Avenue Grand",
      Neighborhood: "Downtown, Austin",
      "Room Type": "Executive King Suite",
      Amenities: "Fast Wi-Fi, Dedicated Desk, Rooftop Pool",
      CheckIn: "3:00 PM",
      CheckOut: "12:00 PM",
    },
  },
  {
    id: "htl-aus-east-nonref",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Eastside Foundry Inn · Austin",
    subtitle: "Austin, TX · Standard Queen Room (Prepay Saver)",
    destinationCode: "AUS",
    destinationCity: "Austin",
    searchAliases: ["aus", "austin", "texas", "eastside"],
    refundable: false,
    cancellationPolicy: "Non-refundable — Charged immediately at booking.",
    basePriceUsd: 142,
    taxesAndFeesUsd: 27,
    priceUsd: 169,
    currency: "USD",
    highlight: "4.3 ★ · Queen Room · Coffee Bar",
    details: {
      Property: "Eastside Foundry Inn",
      Neighborhood: "East Austin, TX",
      "Room Type": "Standard Queen Room",
      Amenities: "Wi-Fi, Lobby Coffee Bar",
      CheckIn: "3:00 PM",
      CheckOut: "11:00 AM",
    },
  },
  {
    id: "htl-sfo-embarcadero-flex",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Embarcadero Bayfront Hotel · San Francisco",
    subtitle: "San Francisco, CA · Bay View King (Flexible Rate)",
    destinationCode: "SFO",
    destinationCity: "San Francisco",
    searchAliases: ["sfo", "san francisco", "bay area", "embarcadero"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation until 24 hours prior to check-in.",
    basePriceUsd: 252,
    taxesAndFeesUsd: 43,
    priceUsd: 295,
    currency: "USD",
    highlight: "4.7 ★ · Bay View King · Walk to Ferry Bldg",
    details: {
      Property: "Embarcadero Bayfront Hotel",
      Neighborhood: "Financial District, San Francisco",
      "Room Type": "Bay View King",
      Amenities: "High-speed Wi-Fi, Gym, Breakfast credit",
      CheckIn: "3:00 PM",
      CheckOut: "12:00 PM",
    },
  },
  {
    id: "htl-chi-loop-flex",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Riverwalk Conservatory Hotel · Chicago Loop",
    subtitle: "Chicago, IL · River View King (Flexible Rate)",
    destinationCode: "ORD",
    destinationCity: "Chicago",
    searchAliases: ["ord", "chi", "chicago", "loop"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Cancel free up to 6:00 PM on arrival day.",
    basePriceUsd: 205,
    taxesAndFeesUsd: 35,
    priceUsd: 240,
    currency: "USD",
    highlight: "4.6 ★ · River View King · Business Lounge",
    details: {
      Property: "Riverwalk Conservatory Hotel",
      Neighborhood: "The Loop, Chicago",
      "Room Type": "River View King",
      Amenities: "Wi-Fi, Business Lounge, Fitness Center",
      CheckIn: "3:00 PM",
      CheckOut: "12:00 PM",
    },
  },
  {
    id: "htl-mia-brickell-flex",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Brickell Harbor Residences · Miami",
    subtitle: "Miami, FL · Corner Balcony King (Flexible Rate)",
    destinationCode: "MIA",
    destinationCity: "Miami",
    searchAliases: ["mia", "miami", "brickell", "florida"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation up to 48 hours before arrival.",
    basePriceUsd: 238,
    taxesAndFeesUsd: 42,
    priceUsd: 280,
    currency: "USD",
    highlight: "4.8 ★ · Balcony King · Pool & Workspace",
    details: {
      Property: "Brickell Harbor Residences",
      Neighborhood: "Brickell, Miami",
      "Room Type": "Corner Balcony King",
      Amenities: "Wi-Fi, Pool, Workspace, Valet available",
      CheckIn: "3:00 PM",
      CheckOut: "11:00 AM",
    },
  },
  {
    id: "htl-sea-belltown-nonref",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Belltown Cedar Hotel · Seattle",
    subtitle: "Seattle, WA · Urban Queen Room (Prepay Saver)",
    destinationCode: "SEA",
    destinationCity: "Seattle",
    searchAliases: ["sea", "seattle", "belltown", "washington"],
    refundable: false,
    cancellationPolicy: "Non-refundable — No changes or cancellations permitted.",
    basePriceUsd: 155,
    taxesAndFeesUsd: 29,
    priceUsd: 184,
    currency: "USD",
    highlight: "4.5 ★ · Urban Queen · Central Location",
    details: {
      Property: "Belltown Cedar Hotel",
      Neighborhood: "Belltown, Seattle",
      "Room Type": "Urban Queen Room",
      Amenities: "Wi-Fi, Espresso Bar",
      CheckIn: "3:00 PM",
      CheckOut: "11:00 AM",
    },
  },
];

export interface SearchFilterParams {
  category: "flight" | "hotel";
  origin: string;
  destination: string;
  refundableOnly: boolean;
  maxPriceUsd?: number;
}

function normalizeQuery(value: string): string {
  return value.trim().toLowerCase();
}

export function filterCatalog(params: SearchFilterParams): CatalogItem[] {
  const originQ = normalizeQuery(params.origin);
  const destQ = normalizeQuery(params.destination);

  return CATALOG_ITEMS.filter((item) => {
    if (item.kind !== params.category) return false;
    if (params.refundableOnly && !item.refundable) return false;
    if (
      params.maxPriceUsd !== undefined &&
      !Number.isNaN(params.maxPriceUsd) &&
      params.maxPriceUsd > 0 &&
      item.priceUsd > params.maxPriceUsd
    ) {
      return false;
    }

    if (params.category === "flight" && originQ) {
      const originHaystack = `${item.originCode ?? ""} ${item.originCity ?? ""}`.toLowerCase();
      if (!originHaystack.includes(originQ)) return false;
    }

    if (destQ) {
      const destHaystack = [
        item.destinationCode,
        item.destinationCity,
        item.title,
        item.subtitle ?? "",
        ...item.searchAliases,
      ]
        .join(" ")
        .toLowerCase();
      if (!destHaystack.includes(destQ)) return false;
    }

    return true;
  });
}

export function getCatalogItemById(id: string): CatalogItem | undefined {
  return CATALOG_ITEMS.find((item) => item.id === id);
}

/**
 * Generates a deterministic confirmation code (e.g. `HRZ-849201`) from booking inputs
 * so end-to-end automated demos and replay verifications produce repeatable identifiers.
 */
export function generateConfirmationCode(
  optionId: string,
  email: string,
  startDate: string,
): string {
  const seed = `${optionId}|${email.trim().toLowerCase()}|${startDate}`;
  let hash = 2166136261;
  for (let i = 0; i < seed.length; i += 1) {
    hash ^= seed.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const numeric = (Math.abs(hash) % 900000) + 100000;
  return `HRZ-${numeric}`;
}
