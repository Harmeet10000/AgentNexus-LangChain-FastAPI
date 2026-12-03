import {
  useCallback,
  useEffect,
  useReducer,
  useRef,
  useState,
  type FormEvent,
} from "react";
import { Link } from "@tanstack/react-router";
import { fetchConsole } from "../../../lib/http/consoleApi";
import { useTenantIdentity } from "../../account/components/TenantSelector";
import { subscribeToTenantChanged } from "../../../lib/http/tenantContext";
import {
  initialReviewConflictState,
  reviewConflictReducer,
} from "../state/reviewConflict";

type QueueItem = {
  signal_id: string;
  kind: "accepted" | "rejected" | "citation_clicked";
  query: string;
  served_chunk_ids: string[];
  served_document_ids: string[];
  evidence_policy: "mechanically_verified" | "graph_indexed_only";
  captured_at: string;
  status: "pending" | "reviewed";
};

type QueuePage = {
  items: QueueItem[];
  nextCursor: string | null;
  hasMore: boolean;
};

type ServedResult = {
  chunk_id: string;
  document_id: string;
  title: string;
  content: string;
  rank: number;
  feedback_capture_token: string | null;
};

type CaptureKind = "accepted" | "rejected" | "citation_clicked";
type CaptureState = {
  idempotencyKey: string;
  state: "sending" | "retryable" | "success" | "terminal";
  message: string;
};

type ReviewReceipt = {
  signal_id: string;
  decision: "promote" | "reject";
  status: "promoted" | "rejected";
  reviewer_id: string;
};

type Envelope<T> = {
  success?: boolean;
  data?: T;
  payload?: T;
  error?: { message?: string; code?: string };
};

class FeedbackRequestError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export async function feedbackRequest<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetchConsole(path, {
    ...init,
    cache: "no-store",
  });
  const body = (await response.json().catch(() => ({}))) as Envelope<T>;
  if (!response.ok || body.success === false) {
    if (response.status === 401)
      window.dispatchEvent(new Event("auth:expired"));
    if (response.status === 403)
      window.dispatchEvent(new Event("auth:forbidden"));
    throw new FeedbackRequestError(
      body.error?.message ?? `Request failed (${response.status})`,
      response.status,
    );
  }
  const result = body.data ?? body.payload;
  if (result === undefined)
    throw new FeedbackRequestError(
      "The server returned an empty response",
      response.status,
    );
  return result;
}

function splitIds(value: string): string[] {
  return value
    .split(/[\n,]/)
    .map((part) => part.trim())
    .filter(Boolean);
}

function localDayBoundary(value: string, end: boolean): string | undefined {
  if (!value) return undefined;
  const date = new Date(`${value}T${end ? "23:59:59.999" : "00:00:00.000"}`);
  return date.toISOString();
}

export default function FeedbackApp() {
  const { tenantId } = useTenantIdentity();
  const identityGeneration = useRef(0);
  const searchGeneration = useRef(0);
  const captureKeys = useRef(new Map<string, string>());
  const captureInFlight = useRef(new Set<string>());
  const [searchQuery, setSearchQuery] = useState("");
  const [servedResults, setServedResults] = useState<ServedResult[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [captureStates, setCaptureStates] = useState<
    Record<string, CaptureState>
  >({});
  const [items, setItems] = useState<QueueItem[]>([]);
  const [identityRefresh, setIdentityRefresh] = useState(0);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [status, setStatus] = useState<"pending" | "reviewed">("pending");
  const [kind, setKind] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [reviewConflict, dispatchReviewConflict] = useReducer(
    reviewConflictReducer,
    initialReviewConflictState,
  );
  const reviewConflictRef = useRef<HTMLDivElement>(null);
  const [disabled, setDisabled] = useState(false);
  const [selected, setSelected] = useState<QueueItem | null>(null);
  const [decision, setDecision] = useState<"promote" | "reject">("reject");
  const [reason, setReason] = useState("");
  const [expectedChunks, setExpectedChunks] = useState("");
  const [expectedDocuments, setExpectedDocuments] = useState("");
  const [documentKind, setDocumentKind] = useState("judgments");
  const [difficulty, setDifficulty] = useState("medium");
  const [notes, setNotes] = useState("");
  const [jurisdiction, setJurisdiction] = useState("");
  const [receipt, setReceipt] = useState<ReviewReceipt | null>(null);
  const [uncertainId, setUncertainId] = useState("");
  const [reconciling, setReconciling] = useState(false);

  useEffect(() => {
    if (reviewConflict.active) reviewConflictRef.current?.focus();
  }, [reviewConflict.active]);

  const queryPage = useCallback(
    async (next: string | null = null) => {
      const params = new URLSearchParams({ limit: "50", status });
      if (kind) params.set("kind", kind);
      const dateFrom = localDayBoundary(from, false);
      const dateTo = localDayBoundary(to, true);
      if (dateFrom) params.set("captured_from", dateFrom);
      if (dateTo) params.set("captured_to", dateTo);
      if (next) params.set("cursor", next);
      return feedbackRequest<QueuePage>(
        `/api/v2/search/feedback/queue?${params}`,
      );
    },
    [from, kind, status, to],
  );

  const refresh = useCallback(
    async (next: string | null = null) => {
      if (!tenantId) {
        setItems([]);
        setNextCursor(null);
        setLoading(false);
        return;
      }
      const generation = identityGeneration.current;
      setLoading(true);
      setError("");
      setNotice("");
      try {
        const page = await queryPage(next);
        if (generation !== identityGeneration.current) return;
        setItems((current) =>
          next ? [...current, ...page.items] : page.items,
        );
        setNextCursor(page.nextCursor);
        setDisabled(false);
        setNotice(
          page.items.length
            ? "Queue loaded."
            : "No signals match these filters.",
        );
      } catch (cause) {
        if (generation !== identityGeneration.current) return;
        if (cause instanceof FeedbackRequestError && cause.status === 404) {
          setDisabled(true);
          setItems([]);
          setNextCursor(null);
          setError("Retrieval feedback review is disabled on this server.");
        } else if (
          cause instanceof FeedbackRequestError &&
          cause.status === 403
        ) {
          setItems([]);
          setError("Reviewer access is unavailable for the current account.");
        } else {
          setError(
            "The reviewer queue is unavailable. Retry when the service reconnects.",
          );
        }
      } finally {
        if (generation === identityGeneration.current) setLoading(false);
      }
    },
    [queryPage, tenantId],
  );

  useEffect(() => {
    if (!tenantId) {
      setLoading(false);
      return;
    }
    void refresh();
  }, [identityRefresh, refresh, tenantId]);

  useEffect(() => {
    setItems([]);
    setNextCursor(null);
    setSelected(null);
    setReceipt(null);
    setUncertainId("");
  }, [from, kind, status, to]);

  useEffect(() => {
    const clearTenantState = () => {
      identityGeneration.current += 1;
      captureKeys.current.clear();
      captureInFlight.current.clear();
      setServedResults([]);
      setCaptureStates({});
      setSearchQuery("");
      setSearchError("");
      setSearching(false);
      setItems([]);
      setNextCursor(null);
      setSelected(null);
      setReason("");
      setExpectedChunks("");
      setExpectedDocuments("");
      setNotes("");
      setJurisdiction("");
      setDecision("reject");
      setReceipt(null);
      setUncertainId("");
      dispatchReviewConflict({ type: "identity-changed" });
      setBusy(false);
      setReconciling(false);
      setLoading(false);
      setStatus("pending");
      setKind("");
      setFrom("");
      setTo("");
      setError("");
      setNotice("Authorized context changed. Reloading the feedback queue.");
      setIdentityRefresh((current) => current + 1);
    };
    const logout = () => {
      clearTenantState();
    };
    const forbidden = () => {
      identityGeneration.current += 1;
      captureKeys.current.clear();
      captureInFlight.current.clear();
      setServedResults([]);
      setCaptureStates({});
      setSearchQuery("");
      setSearchError("");
      setSearching(false);
      setItems([]);
      setNextCursor(null);
      setSelected(null);
      setReason("");
      setExpectedChunks("");
      setExpectedDocuments("");
      setNotes("");
      setJurisdiction("");
      setDecision("reject");
      setReceipt(null);
      setUncertainId("");
      dispatchReviewConflict({ type: "identity-changed" });
      setBusy(false);
      setReconciling(false);
      setLoading(false);
      setError("Reviewer access is unavailable for the current account.");
      setNotice("");
    };
    const unsubscribeTenantChanged = subscribeToTenantChanged(clearTenantState);
    window.addEventListener("auth:logout", logout);
    window.addEventListener("auth:expired", logout);
    window.addEventListener("auth:forbidden", forbidden);
    return () => {
      unsubscribeTenantChanged();
      window.removeEventListener("auth:logout", logout);
      window.removeEventListener("auth:expired", logout);
      window.removeEventListener("auth:forbidden", forbidden);
    };
  }, [refresh]);

  async function searchServedResults(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!tenantId) return;
    const generation = identityGeneration.current;
    const requestGeneration = ++searchGeneration.current;
    const query = searchQuery.trim();
    if (!query) return;
    setSearching(true);
    setSearchError("");
    setServedResults([]);
    setCaptureStates({});
    captureKeys.current.clear();
    try {
      const result = await feedbackRequest<{ items: ServedResult[] }>(
        "/api/v2/search",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query, limit: 10 }),
        },
      );
      if (
        generation !== identityGeneration.current ||
        requestGeneration !== searchGeneration.current
      )
        return;
      setServedResults(result.items);
      if (!result.items.length)
        setSearchError("No search results were served.");
    } catch {
      if (
        generation !== identityGeneration.current ||
        requestGeneration !== searchGeneration.current
      )
        return;
      setSearchError(
        "Search is unavailable. Retry when the service reconnects.",
      );
    } finally {
      if (requestGeneration === searchGeneration.current) setSearching(false);
    }
  }

  async function captureServedResult(
    item: ServedResult,
    kind: CaptureKind,
    retry = false,
  ) {
    if (!item.feedback_capture_token) return;
    const generation = identityGeneration.current;
    const requestGeneration = searchGeneration.current;
    const actionKey = `${item.feedback_capture_token}:${kind}`;
    if (captureInFlight.current.has(actionKey)) return;
    if (captureStates[actionKey]?.state === "success") return;
    const idempotencyKey =
      captureKeys.current.get(actionKey) ?? crypto.randomUUID();
    captureKeys.current.set(actionKey, idempotencyKey);
    captureInFlight.current.add(actionKey);
    setCaptureStates((current) => ({
      ...current,
      [actionKey]: {
        idempotencyKey,
        state: "sending",
        message: retry ? "Retrying the same capture…" : "Sending feedback…",
      },
    }));
    try {
      await feedbackRequest("/api/v2/search/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          capture_token: item.feedback_capture_token,
          kind,
          idempotency_key: idempotencyKey,
        }),
      });
      if (
        generation !== identityGeneration.current ||
        requestGeneration !== searchGeneration.current
      )
        return;
      setCaptureStates((current) => ({
        ...current,
        [actionKey]: {
          idempotencyKey,
          state: "success",
          message: "Feedback recorded.",
        },
      }));
    } catch (cause) {
      if (
        generation !== identityGeneration.current ||
        requestGeneration !== searchGeneration.current
      )
        return;
      const terminal =
        cause instanceof FeedbackRequestError &&
        cause.status >= 400 &&
        cause.status < 500;
      setCaptureStates((current) => ({
        ...current,
        [actionKey]: {
          idempotencyKey,
          state: terminal ? "terminal" : "retryable",
          message: terminal
            ? "This capture was refused. Search again for a fresh served result."
            : "The response is uncertain. Retry safely with the same action key.",
        },
      }));
    } finally {
      captureInFlight.current.delete(actionKey);
    }
  }

  function clearDraft() {
    setSelected(null);
    setReason("");
    setExpectedChunks("");
    setExpectedDocuments("");
    setNotes("");
    setJurisdiction("");
  }

  async function submitDecision(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selected || busy || !reason.trim()) return;
    const target = selected;
    const generation = identityGeneration.current;
    const payload: Record<string, unknown> = {
      signal_id: target.signal_id,
      decision,
      reason: reason.trim(),
    };
    if (decision === "promote") {
      payload["expected_chunk_ids"] = splitIds(expectedChunks);
      payload["expected_document_ids"] = splitIds(expectedDocuments);
      payload["document_kind"] = documentKind;
      payload["difficulty"] = difficulty;
      payload["notes"] = notes.trim();
      if (jurisdiction.trim()) payload["jurisdiction"] = jurisdiction.trim();
      if (
        !splitIds(expectedChunks).length ||
        !splitIds(expectedDocuments).length ||
        !notes.trim()
      ) {
        setError(
          "Promotion requires expected chunk IDs, document IDs, and reviewer notes.",
        );
        return;
      }
    }
    setBusy(true);
    setError("");
    setNotice("");
    setReceipt(null);
    try {
      const result = await feedbackRequest<ReviewReceipt>(
        "/api/v2/search/feedback/review",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
      );
      if (generation !== identityGeneration.current) return;
      dispatchReviewConflict({ type: "decision-succeeded" });
      setReceipt(result);
      setNotice(`Decision recorded for signal ${result.signal_id}.`);
      clearDraft();
      await refresh();
    } catch (cause) {
      if (generation !== identityGeneration.current) return;
      if (cause instanceof FeedbackRequestError && cause.status === 409) {
        dispatchReviewConflict({ type: "conflict" });
        setSelected(null);
        await refresh();
      } else if (
        cause instanceof FeedbackRequestError &&
        cause.status >= 400 &&
        cause.status < 500
      ) {
        setError(
          "The decision was rejected. Review the reason and required fields before trying again.",
        );
      } else {
        setUncertainId(target.signal_id);
        setError(
          "The response was lost or unavailable. The decision outcome is unknown; check its status before any further action.",
        );
      }
    } finally {
      if (generation === identityGeneration.current) setBusy(false);
    }
  }

  async function reconcileUncertainDecision() {
    if (!selected || !uncertainId || reconciling) return;
    setReconciling(true);
    const generation = identityGeneration.current;
    setError("");
    try {
      const params = new URLSearchParams({
        limit: "100",
        status: "reviewed",
        captured_from: selected.captured_at,
        captured_to: selected.captured_at,
      });
      if (kind) params.set("kind", kind);
      const page = await feedbackRequest<QueuePage>(
        `/api/v2/search/feedback/queue?${params}`,
      );
      if (generation !== identityGeneration.current) return;
      if (page.items.some((item) => item.signal_id === uncertainId)) {
        setNotice(
          `Signal ${uncertainId} is already reviewed. Its pending form is locked; no second decision was submitted.`,
        );
        setSelected(null);
        setUncertainId("");
        await refresh();
      } else {
        setNotice(
          `Signal ${uncertainId} was not found in the reviewed items at its capture timestamp. Outcome remains uncertain; do not submit another decision until an operator verifies the audit record.`,
        );
        await refresh();
      }
    } catch {
      if (generation !== identityGeneration.current) return;
      setError(
        "Status reconciliation could not complete. Keep this decision draft unchanged and retry the status check later.",
      );
    } finally {
      if (generation === identityGeneration.current) setReconciling(false);
    }
  }

  function applyFilters(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setItems([]);
    setSelected(null);
    setReceipt(null);
    setUncertainId("");
    void refresh();
  }

  return (
    <main
      id="workspace-content"
      tabIndex={-1}
      className="min-h-screen bg-paper px-4 py-6 text-ink sm:px-6 lg:px-10"
    >
      <div className="mx-auto max-w-7xl">
        <header className="mb-6 rounded-2xl border border-line bg-white p-5 shadow-panel md:flex md:items-center md:justify-between md:gap-5 md:p-7">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-forest">
              Retrieval quality · reviewer workspace
            </p>
            <h1 className="mt-2 font-display text-2xl md:text-3xl">
              Feedback review queue
            </h1>
            <p className="mt-2 max-w-3xl text-sm leading-6 text-muted">
              Review signal metadata only. Promoted cases are evaluation
              candidates and remain pending legal SME review; this workspace
              does not change production gates.
            </p>
          </div>
          <Link
            to="/"
            className="mt-4 inline-flex min-h-11 items-center rounded-lg border border-line px-4 text-sm font-semibold md:mt-0"
          >
            Agent workspace
          </Link>
        </header>

        <section
          className="mb-6 rounded-2xl border border-line bg-white p-4 shadow-panel md:p-6"
          aria-labelledby="capture-heading"
        >
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.14em] text-forest">
              Search user · authorized results
            </p>
            <h2 id="capture-heading" className="mt-1 font-display text-xl">
              Search and capture feedback
            </h2>
            <p className="mt-1 text-sm leading-6 text-muted">
              Search runs under your current account. Feedback context is issued
              by the server for each result and expires after 30 minutes.
            </p>
          </div>
          <form
            onSubmit={(event) => void searchServedResults(event)}
            className="mt-4 flex flex-col gap-3 sm:flex-row"
          >
            <label className="sr-only" htmlFor="served-search-query">
              Search query
            </label>
            <input
              id="served-search-query"
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
              maxLength={8192}
              required
              className="min-h-11 min-w-0 flex-1 rounded-lg border border-line px-3 text-sm"
              placeholder="Search authorized documents"
            />
            <button
              type="submit"
              disabled={searching || !tenantId || !searchQuery.trim()}
              className="min-h-11 rounded-lg bg-forest px-5 text-sm font-semibold text-white disabled:opacity-50"
            >
              {searching ? "Searching…" : "Search"}
            </button>
          </form>
          {searchError && (
            <p className="mt-3 text-sm text-red-700" role="status">
              {searchError}
            </p>
          )}
          {servedResults.length > 0 && (
            <div className="mt-4 grid gap-3" aria-label="Served search results">
              {servedResults.map((item) => (
                <article
                  key={item.chunk_id}
                  className="rounded-xl border border-line p-4"
                >
                  <p className="font-semibold">
                    {item.title || `Result ${item.rank}`}
                  </p>
                  <p className="mt-1 break-all font-mono text-xs text-muted">
                    Document {item.document_id} · Chunk {item.chunk_id}
                  </p>
                  <details className="mt-3 rounded-lg bg-[#f8f8f5] p-3">
                    <summary
                      className="min-h-8 cursor-pointer text-sm font-semibold"
                      onClick={() => {
                        if (item.feedback_capture_token)
                          void captureServedResult(item, "citation_clicked");
                      }}
                    >
                      Open cited result
                    </summary>
                    <p className="mt-2 whitespace-pre-wrap text-sm leading-6">
                      {item.content}
                    </p>
                  </details>
                  <div className="mt-3 flex flex-wrap gap-2">
                    {(["accepted", "rejected"] as const).map((captureKind) => {
                      const key = `${item.feedback_capture_token}:${captureKind}`;
                      const capture = captureStates[key];
                      return (
                        <button
                          key={captureKind}
                          type="button"
                          disabled={
                            !item.feedback_capture_token ||
                            capture?.state === "sending" ||
                            capture?.state === "success" ||
                            capture?.state === "terminal"
                          }
                          onClick={() =>
                            void captureServedResult(
                              item,
                              captureKind,
                              capture?.state === "retryable",
                            )
                          }
                          className="min-h-10 rounded-lg border border-line px-3 text-sm font-semibold disabled:opacity-50"
                        >
                          {capture
                            ? capture.message
                            : captureKind === "accepted"
                              ? "Accept result"
                              : "Reject result"}
                        </button>
                      );
                    })}
                    {(
                      ["accepted", "rejected", "citation_clicked"] as const
                    ).map((captureKind) => {
                      const capture =
                        captureStates[
                          `${item.feedback_capture_token}:${captureKind}`
                        ];
                      return capture?.state === "retryable" ? (
                        <button
                          key={`retry-${captureKind}`}
                          type="button"
                          onClick={() =>
                            void captureServedResult(item, captureKind, true)
                          }
                          className="min-h-10 rounded-lg border border-amber-600 px-3 text-sm font-semibold text-amber-800"
                        >
                          Retry {captureKind.replaceAll("_", " ")}
                        </button>
                      ) : null;
                    })}
                  </div>
                  <div className="mt-2 grid gap-1 text-xs" aria-live="polite">
                    {(
                      ["accepted", "rejected", "citation_clicked"] as const
                    ).map((captureKind) => {
                      const capture =
                        captureStates[
                          `${item.feedback_capture_token}:${captureKind}`
                        ];
                      return capture ? (
                        <p key={captureKind}>
                          {captureKind.replaceAll("_", " ")}: {capture.message}
                        </p>
                      ) : null;
                    })}
                  </div>
                  {!item.feedback_capture_token && (
                    <p className="mt-2 text-xs text-muted" role="status">
                      Feedback capture is disabled or this query is outside the
                      capture bounds.
                    </p>
                  )}
                </article>
              ))}
            </div>
          )}
        </section>

        <section
          className="rounded-2xl border border-line bg-white p-4 shadow-panel md:p-6"
          aria-labelledby="queue-heading"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 id="queue-heading" className="font-display text-xl">
                Tenant-scoped signals
              </h2>
              <p className="mt-1 text-xs text-muted">
                Tenant identity comes from the authenticated server session.
              </p>
            </div>
            <button
              type="button"
              onClick={() => void refresh()}
              disabled={loading || disabled}
              className="min-h-10 rounded-lg border border-line px-3 text-sm font-semibold disabled:opacity-50"
            >
              Refresh queue
            </button>
          </div>

          <form
            onSubmit={applyFilters}
            className="mt-5 grid gap-3 rounded-xl bg-[#f8f8f5] p-4 sm:grid-cols-2 lg:grid-cols-5"
          >
            <label className="text-xs font-semibold">
              Status
              <select
                value={status}
                onChange={(event) =>
                  setStatus(event.target.value as "pending" | "reviewed")
                }
                className="mt-1 min-h-10 w-full rounded-lg border-line text-sm"
              >
                <option value="pending">Pending</option>
                <option value="reviewed">Reviewed</option>
              </select>
            </label>
            <label className="text-xs font-semibold">
              Signal kind
              <select
                value={kind}
                onChange={(event) => setKind(event.target.value)}
                className="mt-1 min-h-10 w-full rounded-lg border-line text-sm"
              >
                <option value="">All kinds</option>
                <option value="accepted">Accepted</option>
                <option value="rejected">Rejected</option>
                <option value="citation_clicked">Citation clicked</option>
              </select>
            </label>
            <label className="text-xs font-semibold">
              Captured from
              <input
                type="date"
                value={from}
                onChange={(event) => setFrom(event.target.value)}
                className="mt-1 min-h-10 w-full rounded-lg border-line text-sm"
              />
            </label>
            <label className="text-xs font-semibold">
              Captured to
              <input
                type="date"
                value={to}
                onChange={(event) => setTo(event.target.value)}
                className="mt-1 min-h-10 w-full rounded-lg border-line text-sm"
              />
            </label>
            <button
              type="submit"
              className="min-h-10 self-end rounded-lg bg-forest px-4 text-sm font-semibold text-white"
            >
              Apply filters
            </button>
          </form>

          <p
            role={error ? "alert" : "status"}
            aria-live="polite"
            className="mt-4 min-h-5 text-sm text-muted"
          >
            {error || notice || (loading ? "Loading feedback queue…" : "")}
          </p>
          {reviewConflict.active && (
            <div
              ref={reviewConflictRef}
              role="alert"
              aria-live="assertive"
              aria-atomic="true"
              tabIndex={-1}
              className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-500 bg-amber-50 p-3 text-sm text-amber-950"
            >
              <span>
                Another reviewer already recorded a decision for this signal.
                The queue was reconciled with the server; your submitted
                decision was not applied.
              </span>
              <button
                type="button"
                onClick={() => dispatchReviewConflict({ type: "dismiss" })}
                className="min-h-10 rounded-lg border border-amber-700 px-3 font-semibold"
              >
                Dismiss conflict message
              </button>
            </div>
          )}
          {disabled && (
            <p className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm">
              This read surface is disabled by the server rollout flag.
            </p>
          )}
          {loading && (
            <div
              role="status"
              aria-live="polite"
              aria-busy="true"
              aria-label="Loading queue"
              className="flex min-h-8 items-center gap-2 text-sm text-muted"
            >
              <span
                aria-hidden="true"
                className="h-1.5 w-1.5 animate-pulse rounded-full bg-forest"
              />
              Updating review queue
            </div>
          )}

          <div className="mt-4 grid gap-3">
            {!loading && !error && items.length === 0 && (
              <p className="rounded-xl border border-dashed border-line p-8 text-center text-sm text-muted">
                No signals match the selected filters.
              </p>
            )}
            {items.map((item) => (
              <article
                key={item.signal_id}
                className={`ws-motion-enter rounded-xl border p-4 ${selected?.signal_id === item.signal_id ? "border-forest ring-2 ring-forest/20" : "border-line"}`}
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <p className="font-mono text-xs break-all">
                      {item.signal_id}
                    </p>
                    <p className="mt-1 text-xs text-muted">
                      {item.kind.replaceAll("_", " ")} ·{" "}
                      {new Date(item.captured_at).toLocaleString()} ·{" "}
                      {item.status}
                    </p>
                  </div>
                  {item.status === "pending" && (
                    <button
                      type="button"
                      onClick={() => {
                        setSelected(item);
                        setReceipt(null);
                        setError("");
                        setDecision("reject");
                        setUncertainId("");
                      }}
                      className="min-h-10 rounded-lg border border-line px-3 text-sm font-semibold"
                    >
                      Review this signal
                    </button>
                  )}
                </div>
                <p className="mt-3 whitespace-pre-wrap break-words rounded-lg bg-[#f8f8f5] p-3 text-sm leading-6">
                  {item.query}
                </p>
                <dl className="mt-3 grid gap-2 text-xs sm:grid-cols-2">
                  <div>
                    <dt className="font-semibold">Served chunk IDs</dt>
                    <dd className="mt-1 break-all font-mono text-muted">
                      {item.served_chunk_ids.join(", ") || "None recorded"}
                    </dd>
                  </div>
                  <div>
                    <dt className="font-semibold">Served document IDs</dt>
                    <dd className="mt-1 break-all font-mono text-muted">
                      {item.served_document_ids.join(", ") || "None recorded"}
                    </dd>
                  </div>
                  <div>
                    <dt className="font-semibold">Evidence policy</dt>
                    <dd className="mt-1 text-muted">
                      {item.evidence_policy.replaceAll("_", " ")}
                    </dd>
                  </div>
                </dl>
              </article>
            ))}
          </div>
          {nextCursor && (
            <button
              type="button"
              onClick={() => void refresh(nextCursor)}
              disabled={loading}
              className="mt-4 min-h-11 w-full rounded-lg border border-line text-sm font-semibold disabled:opacity-50"
            >
              Load next page
            </button>
          )}
        </section>

        {selected && (
          <section
            className="mt-6 rounded-2xl border border-line bg-white p-4 shadow-panel md:p-6"
            aria-labelledby="decision-heading"
          >
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-xs font-semibold uppercase tracking-[0.14em] text-forest">
                  Decision target
                </p>
                <h2 id="decision-heading" className="mt-1 font-display text-xl">
                  Signal {selected.signal_id}
                </h2>
              </div>
              <button
                type="button"
                onClick={clearDraft}
                disabled={busy}
                className="min-h-10 rounded-lg border border-line px-3 text-sm font-semibold"
              >
                Close review
              </button>
            </div>
            <form
              className="mt-5 grid gap-4"
              onSubmit={(event) => void submitDecision(event)}
            >
              <label className="text-sm font-semibold">
                Decision
                <select
                  value={decision}
                  onChange={(event) =>
                    setDecision(event.target.value as "promote" | "reject")
                  }
                  disabled={busy || Boolean(uncertainId)}
                  className="mt-1 min-h-11 w-full rounded-lg border-line"
                >
                  <option value="reject">Reject signal</option>
                  <option value="promote">
                    Promote as evaluation candidate
                  </option>
                </select>
              </label>
              {decision === "promote" && (
                <>
                  <div className="grid gap-4 md:grid-cols-2">
                    <label className="text-sm font-semibold">
                      Expected chunk IDs
                      <textarea
                        value={expectedChunks}
                        onChange={(event) =>
                          setExpectedChunks(event.target.value)
                        }
                        required
                        maxLength={8000}
                        rows={3}
                        placeholder="One identifier per line or comma-separated"
                        className="mt-1 w-full rounded-lg border-line text-sm"
                      />
                    </label>
                    <label className="text-sm font-semibold">
                      Expected document IDs
                      <textarea
                        value={expectedDocuments}
                        onChange={(event) =>
                          setExpectedDocuments(event.target.value)
                        }
                        required
                        maxLength={4000}
                        rows={3}
                        placeholder="One identifier per line or comma-separated"
                        className="mt-1 w-full rounded-lg border-line text-sm"
                      />
                    </label>
                  </div>
                  <div className="grid gap-4 sm:grid-cols-3">
                    <label className="text-sm font-semibold">
                      Document kind
                      <select
                        value={documentKind}
                        onChange={(event) =>
                          setDocumentKind(event.target.value)
                        }
                        className="mt-1 min-h-11 w-full rounded-lg border-line"
                      >
                        <option value="contracts">Contracts</option>
                        <option value="filings">Filings</option>
                        <option value="judgments">Judgments</option>
                        <option value="statutes">Statutes</option>
                      </select>
                    </label>
                    <label className="text-sm font-semibold">
                      Difficulty
                      <select
                        value={difficulty}
                        onChange={(event) => setDifficulty(event.target.value)}
                        className="mt-1 min-h-11 w-full rounded-lg border-line"
                      >
                        <option value="easy">Easy</option>
                        <option value="medium">Medium</option>
                        <option value="hard">Hard</option>
                      </select>
                    </label>
                    <label className="text-sm font-semibold">
                      Jurisdiction
                      <input
                        value={jurisdiction}
                        onChange={(event) =>
                          setJurisdiction(event.target.value)
                        }
                        maxLength={128}
                        className="mt-1 min-h-11 w-full rounded-lg border-line"
                      />
                    </label>
                  </div>
                  <label className="text-sm font-semibold">
                    Reviewer notes
                    <textarea
                      value={notes}
                      onChange={(event) => setNotes(event.target.value)}
                      required
                      maxLength={4096}
                      rows={3}
                      className="mt-1 w-full rounded-lg border-line text-sm"
                    />
                  </label>
                  <p className="text-xs text-amber">
                    Promotion creates a frozen evaluation candidate. Legal SME
                    status stays pending and no production gate changes.
                  </p>
                </>
              )}
              <label className="text-sm font-semibold">
                Decision reason
                <textarea
                  value={reason}
                  onChange={(event) => setReason(event.target.value)}
                  required
                  maxLength={4096}
                  rows={3}
                  className="mt-1 w-full rounded-lg border-line text-sm"
                />
              </label>
              {uncertainId && (
                <div className="rounded-xl border border-amber-300 bg-amber-50 p-4">
                  <p className="text-sm font-semibold">
                    Outcome unknown for {uncertainId}
                  </p>
                  <p className="mt-1 text-sm">
                    Check the reviewed queue for this exact signal before making
                    any further change.
                  </p>
                  <button
                    type="button"
                    onClick={() => void reconcileUncertainDecision()}
                    disabled={reconciling}
                    className="mt-3 min-h-10 rounded-lg border border-amber-500 px-3 text-sm font-semibold"
                  >
                    {reconciling ? "Checking status…" : "Check decision status"}
                  </button>
                </div>
              )}
              <button
                type="submit"
                disabled={busy || Boolean(uncertainId) || !reason.trim()}
                className="min-h-12 rounded-xl bg-forest px-4 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50"
              >
                {busy
                  ? "Submitting decision…"
                  : `Confirm ${decision} for ${selected.signal_id}`}
              </button>
            </form>
          </section>
        )}

        {receipt && (
          <section
            className="mt-6 rounded-xl border border-forest bg-white p-4"
            aria-labelledby="receipt-title"
          >
            <h2 id="receipt-title" className="font-semibold">
              Immutable decision receipt
            </h2>
            <dl className="mt-2 grid gap-2 text-sm sm:grid-cols-3">
              <div>
                <dt className="text-muted">Signal</dt>
                <dd className="break-all font-mono">{receipt.signal_id}</dd>
              </div>
              <div>
                <dt className="text-muted">Decision</dt>
                <dd>
                  {receipt.decision} · {receipt.status}
                </dd>
              </div>
              <div>
                <dt className="text-muted">Reviewer</dt>
                <dd className="break-all font-mono">{receipt.reviewer_id}</dd>
              </div>
            </dl>
          </section>
        )}
      </div>
    </main>
  );
}
