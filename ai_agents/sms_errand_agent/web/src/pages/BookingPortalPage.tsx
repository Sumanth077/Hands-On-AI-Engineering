import { useMemo, useState, type FormEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  ArrowLeft,
  Building2,
  Check,
  CheckCircle2,
  CreditCard,
  Plane,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
import {
  filterCatalog,
  generateConfirmationCode,
  getCatalogItemById,
  PAYMENT_METHODS,
  type CatalogItem,
} from "../lib/catalog";

type CheckoutStep = "search" | "details" | "review" | "confirmed";

interface TravelerFormState {
  firstName: string;
  lastName: string;
  email: string;
  phone: string;
  specialRequests: string;
  paymentMethod: string;
  promoCode: string;
}

interface ConfirmedReceipt {
  confirmationCode: string;
  confirmedAt: string;
  totalChargedUsd: number;
  option: CatalogItem;
  traveler: TravelerFormState;
  startDate: string;
  endDate: string;
  travelers: number;
}

function getDefaultDate(offsetDays: number): string {
  const d = new Date("2026-12-11T12:00:00Z");
  d.setUTCDate(d.getUTCDate() + offsetDays);
  return d.toISOString().slice(0, 10);
}

export function BookingPortalPage() {
  const [searchParams, setSearchParams] = useSearchParams();

  const initialCategory = searchParams.get("category") === "hotel" ? "hotel" : "flight";
  const initialOptionId = searchParams.get("optionId");
  const initialOption = initialOptionId ? getCatalogItemById(initialOptionId) : undefined;

  const [category, setCategory] = useState<"flight" | "hotel">(
    initialOption ? initialOption.kind : initialCategory,
  );
  const [origin, setOrigin] = useState<string>(searchParams.get("origin") ?? "");
  const [destination, setDestination] = useState<string>(searchParams.get("destination") ?? "");
  const [startDate, setStartDate] = useState<string>(
    searchParams.get("startDate") ?? getDefaultDate(7),
  );
  const [endDate, setEndDate] = useState<string>(
    searchParams.get("endDate") ?? getDefaultDate(9),
  );
  const [travelers, setTravelers] = useState<number>(() => {
    const parsed = Number.parseInt(searchParams.get("travelers") ?? "1", 10);
    return Number.isFinite(parsed) && parsed >= 1 && parsed <= 6 ? parsed : 1;
  });
  const [refundableOnly, setRefundableOnly] = useState<boolean>(
    searchParams.get("refundableOnly") === "true" || searchParams.get("refundableOnly") === "1",
  );
  const [maxPrice, setMaxPrice] = useState<string>(searchParams.get("maxPrice") ?? "");

  const [step, setStep] = useState<CheckoutStep>(initialOption ? "details" : "search");
  const [selectedOption, setSelectedOption] = useState<CatalogItem | null>(initialOption ?? null);
  const [formError, setFormError] = useState<string | null>(null);
  const [receipt, setReceipt] = useState<ConfirmedReceipt | null>(null);

  const [traveler, setTraveler] = useState<TravelerFormState>({
    firstName: "",
    lastName: "",
    email: "",
    phone: "",
    specialRequests: "",
    paymentMethod: PAYMENT_METHODS[0],
    promoCode: "",
  });

  const maxPriceNumber = useMemo(() => {
    const parsed = Number.parseFloat(maxPrice);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
  }, [maxPrice]);

  const filteredOptions = useMemo(
    () =>
      filterCatalog({
        category,
        origin,
        destination,
        refundableOnly,
        maxPriceUsd: maxPriceNumber,
      }),
    [category, origin, destination, refundableOnly, maxPriceNumber],
  );

  function syncUrlParams(next: {
    category: "flight" | "hotel";
    origin: string;
    destination: string;
    startDate: string;
    endDate: string;
    travelers: number;
    refundableOnly: boolean;
    maxPrice: string;
  }) {
    const params = new URLSearchParams();
    params.set("category", next.category);
    if (next.category === "flight" && next.origin.trim()) {
      params.set("origin", next.origin.trim());
    }
    if (next.destination.trim()) {
      params.set("destination", next.destination.trim());
    }
    if (next.startDate) params.set("startDate", next.startDate);
    if (next.endDate) params.set("endDate", next.endDate);
    params.set("travelers", String(next.travelers));
    if (next.refundableOnly) params.set("refundableOnly", "true");
    if (next.maxPrice.trim()) params.set("maxPrice", next.maxPrice.trim());
    setSearchParams(params, { replace: true });
  }

  function handleCategorySwitch(nextCategory: "flight" | "hotel") {
    setCategory(nextCategory);
    setSelectedOption(null);
    setStep("search");
    syncUrlParams({
      category: nextCategory,
      origin,
      destination,
      startDate,
      endDate,
      travelers,
      refundableOnly,
      maxPrice,
    });
  }

  function handleSearchSubmit(e: FormEvent) {
    e.preventDefault();
    syncUrlParams({
      category,
      origin,
      destination,
      startDate,
      endDate,
      travelers,
      refundableOnly,
      maxPrice,
    });
  }

  function handleResetFilters() {
    setOrigin("");
    setDestination("");
    setRefundableOnly(false);
    setMaxPrice("");
    setTravelers(1);
    syncUrlParams({
      category,
      origin: "",
      destination: "",
      startDate,
      endDate,
      travelers: 1,
      refundableOnly: false,
      maxPrice: "",
    });
  }

  function handleSelectOption(option: CatalogItem) {
    setSelectedOption(option);
    setFormError(null);
    setStep("details");
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function handleDetailsSubmit(e: FormEvent) {
    e.preventDefault();
    if (
      !traveler.firstName.trim() ||
      !traveler.lastName.trim() ||
      !traveler.email.trim() ||
      !traveler.phone.trim()
    ) {
      setFormError("Please complete First Name, Last Name, Email, and Phone Number.");
      return;
    }
    setFormError(null);
    setStep("review");
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function handleConfirmAndSubmit() {
    if (!selectedOption) return;
    const multiplier = selectedOption.kind === "flight" ? travelers : 1;
    const totalChargedUsd = selectedOption.priceUsd * multiplier;
    const confirmationCode = generateConfirmationCode(
      selectedOption.id,
      traveler.email,
      startDate,
    );
    setReceipt({
      confirmationCode,
      confirmedAt: new Date().toISOString(),
      totalChargedUsd,
      option: selectedOption,
      traveler: { ...traveler },
      startDate,
      endDate,
      travelers,
    });
    setStep("confirmed");
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function handleStartNewBooking() {
    setSelectedOption(null);
    setReceipt(null);
    setFormError(null);
    setTraveler({
      firstName: "",
      lastName: "",
      email: "",
      phone: "",
      specialRequests: "",
      paymentMethod: PAYMENT_METHODS[0],
      promoCode: "",
    });
    setStep("search");
  }

  const priceMultiplier = selectedOption?.kind === "flight" ? travelers : 1;
  const baseSubtotal = (selectedOption?.basePriceUsd ?? 0) * priceMultiplier;
  const taxesSubtotal = (selectedOption?.taxesAndFeesUsd ?? 0) * priceMultiplier;
  const grandTotal = (selectedOption?.priceUsd ?? 0) * priceMultiplier;

  const steps: { key: CheckoutStep; number: string; label: string }[] = [
    { key: "search", number: "1", label: "Search & Select" },
    { key: "details", number: "2", label: "Traveler Details" },
    { key: "review", number: "3", label: "Final Review" },
  ];

  const activeStepIndex =
    step === "search" ? 0 : step === "details" ? 1 : step === "review" ? 2 : 3;

  return (
    <div className="min-h-screen bg-white text-slate-900">
      {/* Top Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded border border-slate-900 bg-slate-900 text-xs font-semibold text-white">
              HS
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-900">
                Horizon Stays &amp; Flights
              </h1>
              <p className="text-xs text-slate-500">
                Deterministic Travel Booking Portal · Demo Environment
              </p>
            </div>
          </div>

          <nav aria-label="Portal Navigation" className="flex items-center gap-3">
            <Link
              to="/"
              className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-slate-300 hover:bg-slate-50"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Live Errand Dashboard
            </Link>
          </nav>
        </div>
      </header>

      {/* Stepper Bar */}
      <div className="border-b border-slate-200 bg-slate-50">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-3">
          <ol aria-label="Checkout Steps" className="flex flex-wrap items-center gap-4 text-xs">
            {steps.map((s, idx) => {
              const isCompleted = activeStepIndex > idx;
              const isCurrent = activeStepIndex === idx;
              return (
                <li key={s.key} className="flex items-center gap-2">
                  <span
                    className={`flex h-5 w-5 items-center justify-center rounded-full border text-[11px] font-semibold ${
                      isCompleted
                        ? "border-emerald-600 bg-emerald-600 text-white"
                        : isCurrent
                          ? "border-slate-900 bg-slate-900 text-white"
                          : "border-slate-300 bg-white text-slate-500"
                    }`}
                  >
                    {isCompleted ? <Check className="h-3 w-3" /> : s.number}
                  </span>
                  <span
                    className={
                      isCurrent
                        ? "font-semibold text-slate-900"
                        : isCompleted
                          ? "font-medium text-emerald-700"
                          : "text-slate-500"
                    }
                  >
                    {s.label}
                  </span>
                  {idx < steps.length - 1 && <span className="ml-2 text-slate-300">/</span>}
                </li>
              );
            })}
          </ol>

          <span className="hidden font-mono text-[11px] text-slate-500 sm:inline">
            No CAPTCHA · Semantic HTML Checkout
          </span>
        </div>
      </div>

      {/* Main Content */}
      <main className="mx-auto max-w-6xl px-6 py-8">
        {/* ================================================================ */}
        {/* STEP 1: SEARCH & SELECT                                          */}
        {/* ================================================================ */}
        {step === "search" && (
          <div className="space-y-6">
            {/* Search & Filter Form */}
            <section
              aria-labelledby="search-heading"
              className="rounded border border-slate-200 bg-white p-5"
            >
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-4">
                <div>
                  <h2 id="search-heading" className="text-sm font-semibold text-slate-900">
                    Search Flights &amp; Hotels
                  </h2>
                  <p className="text-xs text-slate-500">
                    Filter deterministic inventory by route, city, dates, price, and refundability.
                  </p>
                </div>

                {/* Category Toggle */}
                <div role="group" aria-label="Travel Category" className="inline-flex rounded border border-slate-200 p-0.5">
                  <button
                    type="button"
                    aria-pressed={category === "flight"}
                    onClick={() => handleCategorySwitch("flight")}
                    className={`inline-flex items-center gap-1.5 rounded px-3 py-1.5 text-xs font-medium ${
                      category === "flight"
                        ? "bg-slate-900 text-white"
                        : "bg-white text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    <Plane className="h-3.5 w-3.5" />
                    Flights
                  </button>
                  <button
                    type="button"
                    aria-pressed={category === "hotel"}
                    onClick={() => handleCategorySwitch("hotel")}
                    className={`inline-flex items-center gap-1.5 rounded px-3 py-1.5 text-xs font-medium ${
                      category === "hotel"
                        ? "bg-slate-900 text-white"
                        : "bg-white text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    <Building2 className="h-3.5 w-3.5" />
                    Hotels
                  </button>
                </div>
              </div>

              <form onSubmit={handleSearchSubmit} className="space-y-4">
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-6">
                  {category === "flight" && (
                    <div>
                      <label
                        htmlFor="search-origin"
                        className="mb-1 block text-xs font-medium text-slate-700"
                      >
                        Origin
                      </label>
                      <input
                        id="search-origin"
                        name="origin"
                        type="text"
                        value={origin}
                        onChange={(e) => setOrigin(e.target.value)}
                        placeholder="e.g. SFO, ORD, LAX"
                        className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none"
                      />
                    </div>
                  )}

                  <div className={category === "hotel" ? "lg:col-span-2" : ""}>
                    <label
                      htmlFor="search-destination"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      Destination
                    </label>
                    <input
                      id="search-destination"
                      name="destination"
                      type="text"
                      value={destination}
                      onChange={(e) => setDestination(e.target.value)}
                      placeholder={
                        category === "flight"
                          ? "e.g. JFK, AUS, MIA, SEA"
                          : "e.g. New York, Austin, Chicago"
                      }
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="search-start-date"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      {category === "flight" ? "Departure Date" : "Check-in Date"}
                    </label>
                    <input
                      id="search-start-date"
                      name="startDate"
                      type="date"
                      value={startDate}
                      onChange={(e) => setStartDate(e.target.value)}
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="search-end-date"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      {category === "flight" ? "Return Date" : "Check-out Date"}
                    </label>
                    <input
                      id="search-end-date"
                      name="endDate"
                      type="date"
                      value={endDate}
                      onChange={(e) => setEndDate(e.target.value)}
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="search-travelers"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      {category === "flight" ? "Travelers" : "Guests"}
                    </label>
                    <select
                      id="search-travelers"
                      name="travelers"
                      value={travelers}
                      onChange={(e) => setTravelers(Number.parseInt(e.target.value, 10))}
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                    >
                      {[1, 2, 3, 4].map((count) => (
                        <option key={count} value={count}>
                          {count} {count === 1 ? "Person" : "People"}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="search-max-price"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      Max Price (USD)
                    </label>
                    <input
                      id="search-max-price"
                      name="maxPrice"
                      type="number"
                      min={50}
                      step={10}
                      value={maxPrice}
                      onChange={(e) => setMaxPrice(e.target.value)}
                      placeholder="Any"
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-200 pt-4">
                  <div className="flex items-center gap-2.5">
                    <input
                      id="search-refundable-only"
                      name="refundableOnly"
                      type="checkbox"
                      checked={refundableOnly}
                      onChange={(e) => {
                        const checked = e.target.checked;
                        setRefundableOnly(checked);
                        syncUrlParams({
                          category,
                          origin,
                          destination,
                          startDate,
                          endDate,
                          travelers,
                          refundableOnly: checked,
                          maxPrice,
                        });
                      }}
                      className="h-4 w-4 rounded border-slate-300 text-emerald-600 focus:ring-emerald-600"
                    />
                    <label
                      htmlFor="search-refundable-only"
                      className="flex items-center gap-1.5 text-sm font-medium text-slate-800"
                    >
                      <ShieldCheck className="h-4 w-4 text-emerald-600" />
                      Refundable Only
                    </label>
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={handleResetFilters}
                      className="rounded border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      Reset Filters
                    </button>
                    <button
                      type="submit"
                      className="inline-flex items-center gap-1.5 rounded border border-slate-900 bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800"
                    >
                      <SlidersHorizontal className="h-3.5 w-3.5" />
                      Search
                    </button>
                  </div>
                </div>
              </form>
            </section>

            {/* Results List */}
            <section aria-labelledby="results-heading" className="space-y-3">
              <div className="flex items-center justify-between">
                <h2 id="results-heading" className="text-sm font-semibold text-slate-900">
                  Available {category === "flight" ? "Flights" : "Hotels"} (
                  {filteredOptions.length})
                </h2>
                <span className="text-xs text-slate-500">
                  {refundableOnly
                    ? "Showing 100% Refundable options only"
                    : "Showing Refundable and Non-refundable tiers"}
                </span>
              </div>

              {filteredOptions.length === 0 ? (
                <div className="rounded border border-slate-200 bg-slate-50 p-8 text-center">
                  <p className="text-sm font-medium text-slate-900">
                    No matching {category === "flight" ? "flights" : "hotels"} found.
                  </p>
                  <p className="mt-1 text-xs text-slate-500">
                    Try clearing origin/destination filters or increasing your max price.
                  </p>
                  <button
                    type="button"
                    onClick={handleResetFilters}
                    className="mt-4 rounded border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    Reset Filters
                  </button>
                </div>
              ) : (
                <div className="grid grid-cols-1 gap-3">
                  {filteredOptions.map((item) => (
                    <article
                      key={item.id}
                      data-option-id={item.id}
                      aria-label={item.title}
                      className="flex flex-col justify-between gap-4 rounded border border-slate-200 bg-white p-5 sm:flex-row sm:items-center"
                    >
                      <div className="space-y-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-mono text-[11px] uppercase tracking-wider text-slate-500">
                            {item.provider}
                          </span>
                          <span
                            className={`inline-flex items-center rounded border px-2 py-0.5 text-[11px] font-medium ${
                              item.refundable
                                ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                                : "border-slate-200 bg-slate-100 text-slate-700"
                            }`}
                          >
                            {item.refundable ? "100% Refundable" : "Non-refundable"}
                          </span>
                        </div>

                        <div>
                          <h3 className="text-base font-semibold text-slate-900">{item.title}</h3>
                          <p className="text-xs text-slate-600">{item.subtitle}</p>
                        </div>

                        <p className="font-mono text-xs text-slate-700">{item.highlight}</p>
                        <p className="text-xs text-slate-500">{item.cancellationPolicy}</p>
                      </div>

                      <div className="flex flex-row items-center justify-between gap-4 border-t border-slate-100 pt-3 sm:flex-col sm:items-end sm:border-t-0 sm:pt-0">
                        <div className="text-left sm:text-right">
                          <p className="font-mono text-xl font-semibold text-slate-900">
                            ${item.priceUsd}
                          </p>
                          <p className="text-[11px] text-slate-500">
                            {item.kind === "flight"
                              ? "per traveler · taxes incl."
                              : "total stay · taxes incl."}
                          </p>
                        </div>

                        <button
                          type="button"
                          id={`select-${item.id}`}
                          data-testid={`select-option-${item.id}`}
                          onClick={() => handleSelectOption(item)}
                          className="rounded border border-blue-700 bg-blue-700 px-4 py-2 text-xs font-medium text-white hover:bg-blue-800"
                        >
                          Select Option
                        </button>
                      </div>
                    </article>
                  ))}
                </div>
              )}
            </section>
          </div>
        )}

        {/* ================================================================ */}
        {/* STEP 2: TRAVELER / GUEST DETAILS                                 */}
        {/* ================================================================ */}
        {step === "details" && selectedOption && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <section
              aria-labelledby="details-heading"
              className="rounded border border-slate-200 bg-white p-6 lg:col-span-2"
            >
              <div className="mb-5 border-b border-slate-200 pb-4">
                <h2 id="details-heading" className="text-base font-semibold text-slate-900">
                  Step 2: {selectedOption.kind === "flight" ? "Passenger" : "Guest"} Details
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Enter traveler contact details and select a payment method to proceed to final
                  review.
                </p>
              </div>

              {formError && (
                <div
                  role="alert"
                  className="mb-4 rounded border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800"
                >
                  {formError}
                </div>
              )}

              <form onSubmit={handleDetailsSubmit} className="space-y-4">
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="traveler-first-name"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      First Name *
                    </label>
                    <input
                      id="traveler-first-name"
                      name="firstName"
                      type="text"
                      required
                      value={traveler.firstName}
                      onChange={(e) =>
                        setTraveler((prev) => ({ ...prev, firstName: e.target.value }))
                      }
                      placeholder="Alex"
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="traveler-last-name"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      Last Name *
                    </label>
                    <input
                      id="traveler-last-name"
                      name="lastName"
                      type="text"
                      required
                      value={traveler.lastName}
                      onChange={(e) =>
                        setTraveler((prev) => ({ ...prev, lastName: e.target.value }))
                      }
                      placeholder="Rivera"
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="traveler-email"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      Email *
                    </label>
                    <input
                      id="traveler-email"
                      name="email"
                      type="email"
                      required
                      value={traveler.email}
                      onChange={(e) =>
                        setTraveler((prev) => ({ ...prev, email: e.target.value }))
                      }
                      placeholder="alex@acme.io"
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="traveler-phone"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      Phone Number *
                    </label>
                    <input
                      id="traveler-phone"
                      name="phone"
                      type="tel"
                      required
                      value={traveler.phone}
                      onChange={(e) =>
                        setTraveler((prev) => ({ ...prev, phone: e.target.value }))
                      }
                      placeholder="+14155550192"
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="payment-method"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      Payment Method
                    </label>
                    <select
                      id="payment-method"
                      name="paymentMethod"
                      value={traveler.paymentMethod}
                      onChange={(e) =>
                        setTraveler((prev) => ({ ...prev, paymentMethod: e.target.value }))
                      }
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                    >
                      {PAYMENT_METHODS.map((method) => (
                        <option key={method} value={method}>
                          {method}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="promo-code"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      Promo Code (Optional)
                    </label>
                    <input
                      id="promo-code"
                      name="promoCode"
                      type="text"
                      value={traveler.promoCode}
                      onChange={(e) =>
                        setTraveler((prev) => ({ ...prev, promoCode: e.target.value }))
                      }
                      placeholder="Optional"
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="special-requests"
                    className="mb-1 block text-xs font-medium text-slate-700"
                  >
                    Special Requests (Optional)
                  </label>
                  <textarea
                    id="special-requests"
                    name="specialRequests"
                    rows={3}
                    value={traveler.specialRequests}
                    onChange={(e) =>
                      setTraveler((prev) => ({ ...prev, specialRequests: e.target.value }))
                    }
                    placeholder="Seat preference, late check-in, accessibility notes..."
                    className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-4">
                  <button
                    type="button"
                    onClick={() => setStep("search")}
                    className="rounded border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    Back to Search
                  </button>
                  <button
                    type="submit"
                    id="continue-to-review"
                    className="rounded border border-slate-900 bg-slate-900 px-5 py-2.5 text-xs font-semibold text-white hover:bg-slate-800"
                  >
                    Continue to Review
                  </button>
                </div>
              </form>
            </section>

            {/* Compact Trip Summary Sidebar */}
            <aside className="h-fit rounded border border-slate-200 bg-slate-50 p-5">
              <p className="font-mono text-[11px] uppercase tracking-wider text-slate-500">
                Selected Option
              </p>
              <h3 className="mt-1 text-sm font-semibold text-slate-900">{selectedOption.title}</h3>
              <p className="mt-0.5 text-xs text-slate-600">{selectedOption.subtitle}</p>

              <div className="mt-3">
                <span
                  className={`inline-flex rounded border px-2 py-0.5 text-[11px] font-medium ${
                    selectedOption.refundable
                      ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                      : "border-slate-200 bg-white text-slate-700"
                  }`}
                >
                  {selectedOption.refundable ? "100% Refundable" : "Non-refundable"}
                </span>
              </div>

              <dl className="mt-4 space-y-2 border-t border-slate-200 pt-4 text-xs">
                <div className="flex justify-between">
                  <dt className="text-slate-500">Dates</dt>
                  <dd className="font-mono text-slate-900">
                    {startDate}
                    {endDate ? ` → ${endDate}` : ""}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">
                    {selectedOption.kind === "flight" ? "Travelers" : "Guests"}
                  </dt>
                  <dd className="font-mono text-slate-900">{travelers}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">Base Rate</dt>
                  <dd className="font-mono text-slate-900">${baseSubtotal.toFixed(2)}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">Taxes &amp; Fees</dt>
                  <dd className="font-mono text-slate-900">${taxesSubtotal.toFixed(2)}</dd>
                </div>
                <div className="flex justify-between border-t border-slate-200 pt-2 font-semibold text-slate-900">
                  <dt>Total Due</dt>
                  <dd className="font-mono">${grandTotal.toFixed(2)} USD</dd>
                </div>
              </dl>
            </aside>
          </div>
        )}

        {/* ================================================================ */}
        {/* STEP 3: FINAL REVIEW & CONFIRMATION GATE                         */}
        {/* ================================================================ */}
        {step === "review" && selectedOption && (
          <section
            aria-labelledby="review-heading"
            data-testid="final-review-step"
            className="mx-auto max-w-3xl space-y-5"
          >
            <div className="rounded border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-900">
              <strong className="font-semibold">Final Confirmation Gate:</strong> Please verify all
              trip, refundability, and traveler details below before submitting this booking.
            </div>

            <div className="rounded border border-slate-200 bg-white p-6">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-200 pb-4">
                <div>
                  <p className="font-mono text-[11px] uppercase tracking-wider text-slate-500">
                    Step 3 of 3 · Review Before Submitting
                  </p>
                  <h2 id="review-heading" className="mt-1 text-lg font-semibold text-slate-900">
                    {selectedOption.title}
                  </h2>
                  <p className="text-xs text-slate-600">{selectedOption.subtitle}</p>
                </div>

                <span
                  className={`inline-flex rounded border px-2.5 py-1 text-xs font-semibold ${
                    selectedOption.refundable
                      ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                      : "border-rose-200 bg-rose-50 text-rose-800"
                  }`}
                >
                  {selectedOption.refundable ? "100% Refundable" : "Non-refundable"}
                </span>
              </div>

              {/* Trip Details Grid */}
              <div className="grid grid-cols-1 gap-6 border-b border-slate-200 py-5 sm:grid-cols-2">
                <div>
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Itinerary Details
                  </h3>
                  <dl className="space-y-1.5 text-xs">
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">
                        {selectedOption.kind === "flight" ? "Departure" : "Check-in"}
                      </dt>
                      <dd className="font-mono text-slate-900">{startDate}</dd>
                    </div>
                    {endDate && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-slate-500">
                          {selectedOption.kind === "flight" ? "Return" : "Check-out"}
                        </dt>
                        <dd className="font-mono text-slate-900">{endDate}</dd>
                      </div>
                    )}
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">
                        {selectedOption.kind === "flight" ? "Travelers" : "Guests"}
                      </dt>
                      <dd className="font-mono text-slate-900">{travelers}</dd>
                    </div>
                    {Object.entries(selectedOption.details).map(([k, v]) => (
                      <div key={k} className="flex justify-between gap-2">
                        <dt className="text-slate-500">{k}</dt>
                        <dd className="text-right text-slate-900">{v}</dd>
                      </div>
                    ))}
                  </dl>
                  <p className="mt-3 rounded border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-600">
                    {selectedOption.cancellationPolicy}
                  </p>
                </div>

                <div>
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Traveler &amp; Billing
                  </h3>
                  <dl className="space-y-1.5 text-xs">
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Name</dt>
                      <dd className="font-medium text-slate-900">
                        {traveler.firstName} {traveler.lastName}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Email</dt>
                      <dd className="font-mono text-slate-900">{traveler.email}</dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Phone</dt>
                      <dd className="font-mono text-slate-900">{traveler.phone}</dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Payment</dt>
                      <dd className="inline-flex items-center gap-1 text-slate-900">
                        <CreditCard className="h-3.5 w-3.5 text-slate-500" />
                        {traveler.paymentMethod}
                      </dd>
                    </div>
                    {traveler.promoCode.trim() && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-slate-500">Promo Code</dt>
                        <dd className="font-mono text-slate-900">{traveler.promoCode.trim()}</dd>
                      </div>
                    )}
                    {traveler.specialRequests.trim() && (
                      <div className="pt-1">
                        <dt className="text-slate-500">Special Requests</dt>
                        <dd className="mt-1 rounded border border-slate-200 bg-slate-50 p-2 text-slate-800">
                          {traveler.specialRequests.trim()}
                        </dd>
                      </div>
                    )}
                  </dl>
                </div>
              </div>

              {/* Itemized Price Breakdown */}
              <div className="py-5">
                <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Itemized Price Breakdown
                </h3>
                <dl className="space-y-2 text-sm">
                  <div className="flex justify-between">
                    <dt className="text-slate-600">
                      Base {selectedOption.kind === "flight" ? "Fare" : "Room Rate"}
                      {priceMultiplier > 1 ? ` (×${priceMultiplier})` : ""}
                    </dt>
                    <dd className="font-mono text-slate-900">${baseSubtotal.toFixed(2)}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-600">Taxes &amp; Carrier/Property Fees</dt>
                    <dd className="font-mono text-slate-900">${taxesSubtotal.toFixed(2)}</dd>
                  </div>
                  <div className="flex justify-between border-t border-slate-200 pt-3 text-base font-semibold text-slate-900">
                    <dt>Total Due Today</dt>
                    <dd data-testid="review-total-price" className="font-mono">
                      ${grandTotal.toFixed(2)} USD
                    </dd>
                  </div>
                </dl>
              </div>

              {/* Actions */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-5">
                <button
                  type="button"
                  onClick={() => setStep("details")}
                  className="rounded border border-slate-200 bg-white px-4 py-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  Edit Details
                </button>
                <button
                  type="button"
                  id="confirm-submit-booking"
                  data-testid="confirm-submit-booking"
                  onClick={handleConfirmAndSubmit}
                  className="rounded border border-emerald-700 bg-emerald-700 px-6 py-2.5 text-sm font-semibold text-white hover:bg-emerald-800"
                >
                  Confirm &amp; Submit Booking
                </button>
              </div>
            </div>
          </section>
        )}

        {/* ================================================================ */}
        {/* CONFIRMED RECEIPT SCREEN                                         */}
        {/* ================================================================ */}
        {step === "confirmed" && receipt && (
          <section
            aria-labelledby="confirmed-heading"
            data-testid="booking-confirmed-screen"
            className="mx-auto max-w-2xl rounded border border-emerald-200 bg-white p-6"
          >
            <div className="flex items-start gap-3 border-b border-slate-200 pb-5">
              <CheckCircle2 className="mt-0.5 h-6 w-6 shrink-0 text-emerald-600" />
              <div>
                <p className="font-mono text-xs font-semibold uppercase tracking-wider text-emerald-700">
                  Booking Confirmed
                </p>
                <h2 id="confirmed-heading" className="mt-1 text-xl font-semibold text-slate-900">
                  Reservation Complete
                </h2>
                <p className="mt-1 text-xs text-slate-600">
                  Your Horizon Stays &amp; Flights reservation has been confirmed and ticketed.
                </p>
              </div>
            </div>

            <div className="my-5 flex flex-wrap items-center justify-between gap-4 rounded border border-slate-200 bg-slate-50 p-4">
              <div>
                <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                  Confirmation Code
                </p>
                <p
                  data-testid="confirmation-code"
                  className="mt-0.5 font-mono text-2xl font-bold tracking-tight text-slate-900"
                >
                  {receipt.confirmationCode}
                </p>
              </div>
              <div className="text-left sm:text-right">
                <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                  Total Charged
                </p>
                <p
                  data-testid="confirmed-total"
                  className="mt-0.5 font-mono text-xl font-semibold text-slate-900"
                >
                  ${receipt.totalChargedUsd.toFixed(2)} USD
                </p>
              </div>
            </div>

            <dl className="space-y-2 border-b border-slate-200 pb-5 text-xs">
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Booking</dt>
                <dd className="text-right font-medium text-slate-900">{receipt.option.title}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Policy</dt>
                <dd className="text-right text-slate-900">
                  {receipt.option.refundable ? "100% Refundable" : "Non-refundable"}
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Traveler</dt>
                <dd className="text-right text-slate-900">
                  {receipt.traveler.firstName} {receipt.traveler.lastName} ({receipt.traveler.email}
                  )
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Dates</dt>
                <dd className="font-mono text-slate-900">
                  {receipt.startDate}
                  {receipt.endDate ? ` → ${receipt.endDate}` : ""}
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Payment Method</dt>
                <dd className="text-slate-900">{receipt.traveler.paymentMethod}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-500">Confirmed Timestamp</dt>
                <dd data-testid="confirmed-timestamp" className="font-mono text-slate-900">
                  {receipt.confirmedAt}
                </dd>
              </div>
            </dl>

            <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
              <button
                type="button"
                onClick={handleStartNewBooking}
                className="rounded border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Start New Booking
              </button>
              <Link
                to="/"
                className="rounded border border-slate-900 bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800"
              >
                Return to Live Dashboard
              </Link>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
