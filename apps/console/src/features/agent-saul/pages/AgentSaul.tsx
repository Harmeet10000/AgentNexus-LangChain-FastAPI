import {
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type CSSProperties,
} from "react";
import { useNavigate } from "@tanstack/react-router";
import {
  checkDocumentStatus,
  exportTranscript,
  isRunReady,
  loadConsoleBootstrap,
  listSessions,
  preflightSession,
  readCurrentInterrupts,
  readTranscript,
  readinessLabel,
  type AuthorizedDocument,
  type DocumentReadinessStatus,
  type SessionSummary,
  type TranscriptRow,
} from "../api/agentApi";
import { setActiveTenantId } from "../../../lib/http/consoleApi";
import { notifyAgentPhaseOutcome } from "../../../lib/notifications";
import { safeStageLabel, safeStatusLabel } from "../state/progress";
import { useRunConsole } from "../components/RunProvider";
import { DecisionGate } from "../components/DecisionGate";
import {
  ActiveReviewCard,
  EvidencePanel,
  FinalReportPanel,
} from "../components/ReviewSurfaces";
import { Message } from "../components/Message";
import { MessageScroller } from "../components/MessageScroller";
import { PromptInput } from "../components/PromptInput";
import { MessageScrollerItem } from "../../../components/ui/message-scroller";
import {
  Sheet,
  SheetContent,
  SheetTitle,
  SheetTrigger,
} from "../../../components/ui/sheet";
import { SafeMarkdown } from "../components/SafeMarkdown";
import type { DecisionPayload } from "../api/runClient";
import { useTenantIdentity } from "../../account/components/TenantSelector";
import {
  LiveAnnouncement,
  TerminalRunError,
} from "../../../components/common/LiveAnnouncement";
import { clearNotifications } from "../../../lib/notifications";
import type { Outcome } from "../../../lib/http/outcome";

function sessionStageLabel(
  status: SessionSummary["status"] | undefined,
): string {
  switch (status) {
    case "active":
    case "resumed":
      return "Session status: active";
    case "clarifying":
      return "Session status: waiting for clarification";
    case "completed":
      return "Session status: completed";
    case "abandoned_expired":
      return "Session status: expired";
    case "failed":
      return "Session status: failed";
    case "cancelled":
      return "Session status: cancelled";
    default:
      return "Current stage unavailable";
  }
}

function interruptReasonLabel(reason: string | null): string | null {
  if (!reason) return null;
  const labels: Record<string, string> = {
    clarification_needed: "Clarification needed",
    plan_approval: "Plan approval needed",
    ocr_reupload: "Document re-upload needed",
    human_review_required: "Human review needed",
  };
  return labels[reason] ?? "Review attention required";
}

const START_REQUEST_TIMEOUT_MS = 20_000;
const SAFE_READ_RETRY_LIMIT = 2;
const SAFE_READ_RETRY_BUDGET_MS = 10_000;

function retryDelayMs(retryAfter: string | undefined, retry: number): number {
  if (retryAfter) {
    const seconds = Number(retryAfter);
    const requested = Number.isFinite(seconds)
      ? seconds * 1000
      : Date.parse(retryAfter) - Date.now();
    if (Number.isFinite(requested)) {
      return Math.max(0, requested);
    }
  }
  return 250 * 2 ** retry;
}

function isRetryableSafeReadFailure(error: {
  kind: string;
  status?: number;
}): boolean {
  return (
    error.kind === "transport" ||
    error.status === 408 ||
    error.status === 429 ||
    (error.status !== undefined && error.status >= 500)
  );
}

async function readWithRetry<T>(
  read: (signal: AbortSignal) => Promise<Outcome<T>>,
  signal: AbortSignal,
): Promise<Outcome<T>> {
  let retryWaitMs = 0;
  for (let retry = 0; ; retry += 1) {
    const outcome = await read(signal);
    if (
      outcome.kind === "success" ||
      retry >= SAFE_READ_RETRY_LIMIT ||
      !isRetryableSafeReadFailure(outcome.error) ||
      signal.aborted
    )
      return outcome;

    const delay = retryDelayMs(outcome.error.retryAfter, retry);
    if (retryWaitMs + delay > SAFE_READ_RETRY_BUDGET_MS) return outcome;
    retryWaitMs += delay;
    await new Promise<void>((resolve) => {
      let timer: number;
      const finish = () => {
        window.clearTimeout(timer);
        signal.removeEventListener("abort", finish);
        resolve();
      };
      timer = window.setTimeout(finish, delay);
      signal.addEventListener("abort", finish, { once: true });
      if (signal.aborted) finish();
    });
    if (signal.aborted)
      return {
        kind: "failure",
        error: { kind: "cancelled", message: "Request cancelled." },
      };
  }
}

function useCompactLayout(): boolean {
  const [isCompact, setIsCompact] = useState(
    () => window.matchMedia("(max-width: 1023px)").matches,
  );

  useEffect(() => {
    const media = window.matchMedia("(max-width: 1023px)");
    const update = () => setIsCompact(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  return isCompact;
}

export default function App({
  initialSessionId,
}: { initialSessionId?: string } = {}) {
  const navigate = useNavigate();
  const {
    progress,
    beginRun,
    resumeRun,
    restoreInterrupts,
    cancelRun,
    clearTransient,
    interrupts,
    running,
    threadId,
    errorCode,
    retryable,
  } = useRunConsole();
  const {
    tenantId,
    loading: tenantOptionsLoading,
    error: tenantOptionsError,
  } = useTenantIdentity();
  const [documentId, setDocumentId] = useState("");
  const [documents, setDocuments] = useState<AuthorizedDocument[]>([]);
  const [query, setQuery] = useState("");
  const [assistantText, setAssistantText] = useState("");
  const [activePrompt, setActivePrompt] = useState("");
  const [previousOutput, setPreviousOutput] = useState<string[]>([]);
  const [decisionDrafts, setDecisionDrafts] = useState(
    new Map<string, DecisionPayload>(),
  );
  const [submittedDecision, setSubmittedDecision] = useState<{
    identityEpoch: string;
    sessionId: string;
    interruptIds: readonly string[];
    answers: readonly { interruptId: string; payload: DecisionPayload }[];
    state: "checking" | "unconfirmed" | "resolved-elsewhere";
  } | null>(null);
  const [pending, setPending] = useState(false);
  const [message, setMessage] = useState("");
  const [stageAnnouncement, setStageAnnouncement] = useState("");
  const [sessionStarted, setSessionStarted] = useState(false);
  const [selected, setSelected] = useState<string[]>([]);
  const [sessions, setSessions] = useState<readonly SessionSummary[]>([]);
  const [sessionsCursor, setSessionsCursor] = useState<string | null>(null);
  const [sessionsHaveMore, setSessionsHaveMore] = useState(false);
  const [historyStatus, setHistoryStatus] = useState("");
  const [historyError, setHistoryError] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [documentFilter, setDocumentFilter] = useState("");
  const [activeSession, setActiveSession] = useState<string | null>(null);
  const [sessionView, setSessionView] = useState<"attention" | "recent">(
    "attention",
  );
  const [activeDocumentProjection, setActiveDocumentProjection] = useState<{
    sessionId: string;
    documentId: string;
    document: AuthorizedDocument | null;
    readinessStatus: DocumentReadinessStatus | "unavailable" | null;
  } | null>(null);
  const [confirmedScope, setConfirmedScope] = useState<{
    threadId: string;
    allowedDocIds: readonly string[];
  } | null>(null);
  const [sessionCheck, setSessionCheck] = useState<
    "idle" | "checking" | "resolved" | "unavailable"
  >("idle");
  const [transcript, setTranscript] = useState<readonly TranscriptRow[]>([]);
  const [transcriptCursor, setTranscriptCursor] = useState<string | null>(null);
  const [transcriptHaveMore, setTranscriptHaveMore] = useState(false);
  const [transcriptStatus, setTranscriptStatus] = useState("");
  const [exportStatus, setExportStatus] = useState<
    "idle" | "pending" | "complete" | "failed"
  >("idle");
  const [bootstrapReady, setBootstrapReady] = useState(false);
  const [bootstrapError, setBootstrapError] = useState("");
  const [apiReachability, setApiReachability] = useState<
    "unknown" | "available" | "unavailable"
  >("unknown");
  const [newReviewsAvailable, setNewReviewsAvailable] = useState<
    boolean | undefined
  >();
  const [onlineHint, setOnlineHint] = useState(() => navigator.onLine);
  const [mobileDrawer, setMobileDrawer] = useState<
    "progress" | "history" | null
  >(null);
  const isCompactLayout = useCompactLayout();
  const [theme, setTheme] = useState<"system" | "light" | "dark">("system");
  const [reducedMotion, setReducedMotion] = useState(false);
  const [sidebarWidth, setSidebarWidth] = useState(320);
  const [preferencesLoaded, setPreferencesLoaded] = useState(false);
  const transcriptHeading = useRef<HTMLHeadingElement>(null);
  const transcriptList = useRef<HTMLOListElement>(null);
  const transcriptAnchor = useRef<{ rowId: string; offset: number } | null>(
    null,
  );
  const hadInterrupts = useRef(false);
  const identityEpoch = useRef<string | null>(null);
  const identityGeneration = useRef(0);
  const bootstrapGeneration = useRef(0);
  const retryBootstrapRef = useRef<() => void>(() => {});
  const previousTenantId = useRef<string | null>(null);
  const pendingTenantTransition = useRef(false);
  const transcriptRequest = useRef<AbortController | null>(null);
  const historyRequest = useRef<AbortController | null>(null);
  const exportRequest = useRef<AbortController | null>(null);
  const preflightRequest = useRef<AbortController | null>(null);
  const selectionGeneration = useRef(0);
  const historyGeneration = useRef(0);
  const preflightInFlight = useRef(false);
  const decisionInFlight = useRef(false);
  const phaseGeneration = useRef(0);
  const announcedStage = useRef("");

  useEffect(
    () => () => {
      transcriptRequest.current?.abort();
      historyRequest.current?.abort();
      exportRequest.current?.abort();
      preflightRequest.current?.abort();
    },
    [],
  );

  useEffect(() => {
    const preferenceKey = "agent-console-presentation-v1";
    try {
      const raw = window.localStorage.getItem(preferenceKey);
      if (raw) {
        const preferences: unknown = JSON.parse(raw);
        if (preferences && typeof preferences === "object") {
          const value = preferences as Record<string, unknown>;
          if (["system", "light", "dark"].includes(String(value["theme"])))
            setTheme(value["theme"] as "system" | "light" | "dark");
          if (typeof value["reducedMotion"] === "boolean")
            setReducedMotion(value["reducedMotion"]);
          if (
            typeof value["sidebarWidth"] === "number" &&
            Number.isFinite(value["sidebarWidth"])
          )
            setSidebarWidth(
              Math.min(480, Math.max(260, value["sidebarWidth"])),
            );
        }
      }
    } catch {
      // Preferences are optional; a blocked storage API falls back to defaults.
    } finally {
      setPreferencesLoaded(true);
    }
  }, []);

  useEffect(() => {
    document.documentElement.dataset["theme"] = theme;
    document.documentElement.dataset["reducedMotion"] = String(reducedMotion);
    if (!preferencesLoaded) return;
    try {
      window.localStorage.setItem(
        "agent-console-presentation-v1",
        JSON.stringify({ theme, reducedMotion, sidebarWidth }),
      );
    } catch {
      // A storage quota or privacy restriction must not affect the workspace.
    }
  }, [preferencesLoaded, reducedMotion, sidebarWidth, theme]);

  useEffect(() => {
    if (!isCompactLayout) setMobileDrawer(null);
  }, [isCompactLayout]);

  useEffect(() => {
    const list = transcriptList.current;
    if (!list || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      const anchor = transcriptAnchor.current;
      if (!anchor) return;
      requestAnimationFrame(() => {
        const currentList = transcriptList.current;
        const currentItem = currentList
          ? Array.from(currentList.children).find(
              (child) =>
                (child as HTMLElement).dataset["transcriptRowId"] ===
                anchor.rowId,
            )
          : undefined;
        if (!currentList || !(currentItem instanceof HTMLElement)) return;
        const nextOffset =
          currentItem.getBoundingClientRect().top -
          currentList.getBoundingClientRect().top;
        currentList.scrollTop += nextOffset - anchor.offset;
      });
    });
    observer.observe(list);
    for (const row of list.children) observer.observe(row);
    return () => observer.disconnect();
  }, [activeSession, transcript.length]);

  useEffect(() => {
    const updateOnlineHint = () => setOnlineHint(navigator.onLine);
    window.addEventListener("online", updateOnlineHint);
    window.addEventListener("offline", updateOnlineHint);
    return () => {
      window.removeEventListener("online", updateOnlineHint);
      window.removeEventListener("offline", updateOnlineHint);
    };
  }, []);

  useEffect(() => {
    const hasInterrupts = interrupts.length > 0;
    if (hasInterrupts && !hadInterrupts.current) {
      setMobileDrawer(null);
      requestAnimationFrame(() =>
        document.querySelector<HTMLElement>("[data-decision-heading]")?.focus(),
      );
    } else if (!hasInterrupts && hadInterrupts.current) {
      transcriptHeading.current?.focus();
    }
    hadInterrupts.current = hasInterrupts;
  }, [interrupts]);

  useEffect(() => {
    let disposed = false;
    let refreshRunning = false;
    let refreshRequested = false;
    let hideUntilResolvedRequested = false;
    let refreshTimer: number | undefined;
    let activeBootstrapRequest: AbortController | null = null;
    const abortActiveBootstrapRequest = () => {
      bootstrapGeneration.current += 1;
      activeBootstrapRequest?.abort();
      activeBootstrapRequest = null;
    };
    const clearIdentityState = (notice: string) => {
      identityEpoch.current = null;
      identityGeneration.current += 1;
      selectionGeneration.current += 1;
      historyGeneration.current += 1;
      phaseGeneration.current += 1;
      transcriptRequest.current?.abort();
      exportRequest.current?.abort();
      preflightRequest.current?.abort();
      preflightRequest.current = null;
      exportRequest.current = null;
      preflightInFlight.current = false;
      decisionInFlight.current = false;
      clearTransient();
      setAssistantText("");
      setPreviousOutput([]);
      setDecisionDrafts(new Map());
      setSubmittedDecision(null);
      setSessionStarted(false);
      setActiveSession(null);
      setActiveDocumentProjection(null);
      setConfirmedScope(null);
      setSessionCheck("idle");
      setTranscript([]);
      setTranscriptCursor(null);
      setTranscriptHaveMore(false);
      setTranscriptStatus("");
      setExportStatus("idle");
      setActivePrompt("");
      setDocuments([]);
      setSelected([]);
      setSessions([]);
      setSessionsCursor(null);
      setSessionsHaveMore(false);
      setHistoryStatus("");
      setHistoryError("");
      setStatusFilter("");
      setDocumentFilter("");
      setDocumentId("");
      setQuery("");
      setPending(false);
      setMessage(notice);
      setMobileDrawer(null);
      setNewReviewsAvailable(undefined);
      setApiReachability("unknown");
    };
    const expireIdentity = () => {
      abortActiveBootstrapRequest();
      clearIdentityState(
        "Your session expired. The workspace will check whether you can continue.",
      );
      identityEpoch.current = null;
      setBootstrapReady(false);
    };
    const forbiddenIdentity = () => {
      abortActiveBootstrapRequest();
      clearIdentityState(
        "Your access changed. Reload the console after checking your access.",
      );
      identityEpoch.current = null;
      setBootstrapReady(false);
      setBootstrapError("The authenticated context is no longer authorized.");
    };
    const refreshBootstrap = async (
      hideUntilResolved: boolean,
      signal: AbortSignal,
    ) => {
      const requestGeneration = ++bootstrapGeneration.current;
      if (hideUntilResolved) {
        clearIdentityState("Refreshing authorized console context…");
        setBootstrapReady(false);
        setBootstrapError("");
      }
      const outcome = await readWithRetry(
        (readSignal) => loadConsoleBootstrap(readSignal),
        signal,
      );
      if (
        signal.aborted ||
        disposed ||
        requestGeneration !== bootstrapGeneration.current
      )
        return;
      if (outcome.kind === "failure") {
        if (outcome.error.status === 401 || outcome.error.status === 403)
          return;
        setApiReachability("unavailable");
        setBootstrapError(
          "The API could not be reached to refresh run availability. Existing authorized reads remain available independently.",
        );
        // An ordinary refresh failure says nothing about the safe read paths,
        // so retain the already authorized workspace while reporting it.
        setBootstrapReady(!hideUntilResolved);
        return;
      }
      const bootstrap = outcome.data;
      let identityChanged = false;
      if (
        identityEpoch.current &&
        identityEpoch.current !== bootstrap.identity_epoch
      ) {
        clearNotifications();
        clearIdentityState("");
        identityChanged = true;
      }
      identityEpoch.current = bootstrap.identity_epoch;
      setApiReachability("available");
      setNewReviewsAvailable(bootstrap.new_reviews_available);
      setBootstrapError("");
      setBootstrapReady(true);
      if (
        hideUntilResolved ||
        identityChanged ||
        pendingTenantTransition.current
      ) {
        pendingTenantTransition.current = false;
        setMessage("");
      }
    };
    const drainBootstrapRefreshes = async () => {
      if (refreshRunning || disposed) return;
      refreshRunning = true;
      if (refreshTimer !== undefined) {
        window.clearTimeout(refreshTimer);
        refreshTimer = undefined;
      }
      try {
        while (refreshRequested && !disposed) {
          const hideUntilResolved = hideUntilResolvedRequested;
          refreshRequested = false;
          hideUntilResolvedRequested = false;
          const requestController = new AbortController();
          activeBootstrapRequest = requestController;
          try {
            await refreshBootstrap(hideUntilResolved, requestController.signal);
          } finally {
            if (activeBootstrapRequest === requestController)
              activeBootstrapRequest = null;
          }
        }
      } finally {
        refreshRunning = false;
        if (!disposed) {
          if (refreshRequested) {
            void drainBootstrapRefreshes();
          } else {
            refreshTimer = window.setTimeout(
              () => requestBootstrapRefresh(false),
              30_000,
            );
          }
        }
      }
    };
    const requestBootstrapRefresh = (hideUntilResolved: boolean) => {
      if (disposed) return;
      refreshRequested = true;
      hideUntilResolvedRequested ||= hideUntilResolved;
      if (refreshTimer !== undefined) {
        window.clearTimeout(refreshTimer);
        refreshTimer = undefined;
      }
      void drainBootstrapRefreshes();
    };
    retryBootstrapRef.current = () => requestBootstrapRefresh(false);
    const logoutIdentity = () => {
      abortActiveBootstrapRequest();
      clearIdentityState("Signed out. Sign in again to open the console.");
      identityEpoch.current = null;
      setBootstrapReady(false);
    };
    const tenantIdentityChanged = (event: Event) => {
      const requestedTenantId = (event as CustomEvent<{ tenantId?: string }>)
        .detail?.tenantId;
      if (requestedTenantId) {
        pendingTenantTransition.current = true;
        abortActiveBootstrapRequest();
        clearIdentityState(
          "Authorized workspace changed. Refreshing tenant-scoped console state…",
        );
        setBootstrapReady(false);
        setBootstrapError("");
        return;
      }
      requestBootstrapRefresh(true);
    };
    window.addEventListener("auth:logout", logoutIdentity);
    window.addEventListener("tenant:changed", tenantIdentityChanged);
    window.addEventListener("auth:expired", expireIdentity);
    window.addEventListener("auth:forbidden", forbiddenIdentity);
    if (!tenantId) {
      setActiveTenantId(null);
      setBootstrapReady(false);
      return () => {
        disposed = true;
        abortActiveBootstrapRequest();
        window.removeEventListener("auth:logout", logoutIdentity);
        window.removeEventListener("tenant:changed", tenantIdentityChanged);
        window.removeEventListener("auth:expired", expireIdentity);
        window.removeEventListener("auth:forbidden", forbiddenIdentity);
      };
    }
    setActiveTenantId(tenantId);
    const switchingTenant =
      previousTenantId.current !== null &&
      previousTenantId.current !== tenantId;
    previousTenantId.current = tenantId;
    requestBootstrapRefresh(switchingTenant);
    return () => {
      disposed = true;
      retryBootstrapRef.current = () => {};
      bootstrapGeneration.current += 1;
      activeBootstrapRequest?.abort();
      activeBootstrapRequest = null;
      if (refreshTimer !== undefined) window.clearTimeout(refreshTimer);
      window.removeEventListener("auth:logout", logoutIdentity);
      window.removeEventListener("tenant:changed", tenantIdentityChanged);
      window.removeEventListener("auth:expired", expireIdentity);
      window.removeEventListener("auth:forbidden", forbiddenIdentity);
    };
  }, [clearTransient, tenantId]);

  useEffect(() => {
    if (!bootstrapReady) return;
    historyRequest.current?.abort();
    const controller = new AbortController();
    historyRequest.current = controller;
    const generation = identityGeneration.current;
    const lookup = ++historyGeneration.current;
    setHistoryError("");
    setHistoryStatus("Loading session history…");
    void readWithRetry(
      (signal) =>
        listSessions(
          {
            status: statusFilter || undefined,
            attentionRequired: sessionView === "attention",
            documentId: documentFilter || undefined,
          },
          signal,
        ),
      controller.signal,
    ).then((outcome) => {
      if (
        lookup !== historyGeneration.current ||
        generation !== identityGeneration.current ||
        controller.signal.aborted
      )
        return;
      if (outcome.kind === "failure") {
        setHistoryStatus("");
        setHistoryError(
          outcome.error.status === 401
            ? "Sign in again to load session history."
            : "Session history is unavailable. Retry when the service is online.",
        );
        return;
      }
      const page = outcome.data;
      setSessions(page.sessions);
      setSessionsCursor(page.nextCursor);
      setSessionsHaveMore(page.hasMore);
      setHistoryStatus(
        page.sessions.length
          ? "Session history loaded."
          : "No sessions match these filters.",
      );
    });
    return () => {
      historyGeneration.current += 1;
      controller.abort();
      if (historyRequest.current === controller) historyRequest.current = null;
    };
  }, [bootstrapReady, documentFilter, sessionView, statusFilter]);

  const selectedDocuments = documents.filter((document) =>
    selected.includes(document.doc_id),
  );
  const ready = isRunReady(selectedDocuments);
  const validDecisionCount = interrupts.filter((interrupt) =>
    decisionDrafts.has(interrupt.id),
  ).length;
  const scopedSubmittedDecision =
    submittedDecision &&
    submittedDecision.identityEpoch === identityEpoch.current &&
    submittedDecision.sessionId === (activeSession ?? threadId)
      ? submittedDecision
      : null;
  const decisionsBlocked =
    sessionCheck === "checking" ||
    sessionCheck === "unavailable" ||
    (scopedSubmittedDecision !== null &&
      scopedSubmittedDecision.state !== "resolved-elsewhere");
  const selectedSessionSummary = sessions.find(
    (session) => session.sessionId === activeSession,
  );
  const activeReviewDocument =
    activeDocumentProjection?.sessionId === activeSession
      ? activeDocumentProjection
      : null;
  const currentStage =
    activeSession && threadId === activeSession && progress.status !== "ready"
      ? safeStageLabel(progress.activeStage)
      : sessionStageLabel(selectedSessionSummary?.status);
  const announcesActiveStage =
    progress.status === "running" || progress.status === "starting";
  useEffect(() => {
    if (!announcesActiveStage) {
      announcedStage.current = "";
      setStageAnnouncement("");
      return;
    }
    const lifecycle = `${activeSession ?? ""}:${threadId ?? ""}:${progress.activeStage}`;
    if (lifecycle === announcedStage.current) return;
    announcedStage.current = lifecycle;
    setStageAnnouncement(safeStageLabel(progress.activeStage));
  }, [activeSession, announcesActiveStage, progress.activeStage, threadId]);
  const scopeConfirmedForSelection = Boolean(
    confirmedScope &&
    confirmedScope.threadId === threadId &&
    selectedDocuments.length > 0 &&
    selectedDocuments.every((document) =>
      confirmedScope.allowedDocIds.includes(document.doc_id),
    ),
  );

  function focusCurrentPrompt() {
    const prompt = document.querySelector<HTMLElement>(
      "[data-decision-heading]",
    );
    prompt?.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth" });
    prompt?.focus({ preventScroll: true });
  }

  async function addDocument(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const requestedId = documentId.trim();
    if (
      !requestedId ||
      documents.some((document) => document.doc_id === requestedId)
    )
      return;
    setPending(true);
    setMessage("");
    const generation = identityGeneration.current;
    try {
      const outcome = await checkDocumentStatus(requestedId);
      if (generation !== identityGeneration.current) return;
      if (outcome.kind === "failure") {
        setMessage(
          outcome.error.status === 401
            ? "Your session has expired. Sign in again before selecting documents."
            : "That document could not be authorized. Check the ID and your access, then try again.",
        );
        return;
      }
      const document = outcome.data;
      setDocuments((current) => [...current, document]);
      setSelected((current) => [...current, document.doc_id]);
      setDocumentId("");
      setMessage(`${document.title} added to the authorized scope.`);
    } finally {
      if (generation === identityGeneration.current) setPending(false);
    }
  }

  async function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (
      !ready ||
      newReviewsAvailable === false ||
      !query.trim() ||
      pending ||
      running ||
      interrupts.length > 0 ||
      preflightInFlight.current
    )
      return;
    const primaryDocument = selectedDocuments[0];
    if (!primaryDocument) return;
    preflightInFlight.current = true;
    phaseGeneration.current += 1;
    setPending(true);
    setMessage("Confirming scope with the server…");
    setAssistantText("");
    setPreviousOutput([]);
    setDecisionDrafts(new Map());
    const generation = identityGeneration.current;
    const selection = selectionGeneration.current;
    const controller = new AbortController();
    preflightRequest.current = controller;
    const signal = AbortSignal.any([
      controller.signal,
      AbortSignal.timeout(START_REQUEST_TIMEOUT_MS),
    ]);
    const isCurrentAttempt = () =>
      generation === identityGeneration.current &&
      selection === selectionGeneration.current &&
      !controller.signal.aborted;
    try {
      const preflightOutcome = await preflightSession(
        {
          user_query: query.trim(),
          allowed_doc_ids: selectedDocuments.map((document) => document.doc_id),
          primary_doc_id: primaryDocument.doc_id,
        },
        signal,
      );
      if (generation !== identityGeneration.current) return;
      if (preflightOutcome.kind === "failure") {
        if (preflightOutcome.error.status === 401) {
          clearTransient();
          setAssistantText("");
          setSessions([]);
          setTranscript([]);
          setActiveSession(null);
          return;
        }
        setMessage(
          preflightOutcome.error.kind === "ambiguous"
            ? "The server did not confirm whether this review session was created. Do not submit another review yet; refresh Recent history to check for the session."
            : `The server could not confirm this review${preflightOutcome.error.code ? ` (${preflightOutcome.error.code})` : ""}. Check the service and document readiness before trying again.`,
        );
        if (preflightOutcome.error.kind === "ambiguous") {
          setHistoryStatus("");
          setHistoryError(
            "Review creation is unconfirmed. Refresh authorized history before starting another review.",
          );
        }
        return;
      }
      if (!isCurrentAttempt()) {
        if (generation === identityGeneration.current) {
          setHistoryStatus("");
          setHistoryError(
            "A session may have been created for the prior document selection. Refresh authorized history before starting another review.",
          );
          setMessage(
            "The document selection changed before the review could start. Check Recent history for the confirmed session before starting another review.",
          );
        }
        return;
      }
      const preflight = preflightOutcome.data;
      setConfirmedScope({
        threadId: preflight.thread_id,
        allowedDocIds: [...preflight.allowed_doc_ids],
      });
      setActiveSession(preflight.thread_id);
      setActiveDocumentProjection({
        sessionId: preflight.thread_id,
        documentId: preflight.primary_doc_id,
        document: null,
        readinessStatus: null,
      });
      setSessionCheck("idle");
      const readinessSignal = AbortSignal.any([
        controller.signal,
        AbortSignal.timeout(START_REQUEST_TIMEOUT_MS),
      ]);
      const readinessOutcome = await readWithRetry(
        (signal) => checkDocumentStatus(preflight.primary_doc_id, signal),
        readinessSignal,
      );
      if (generation !== identityGeneration.current) return;
      if (
        selection !== selectionGeneration.current ||
        controller.signal.aborted
      ) {
        setSessionCheck("unavailable");
        setHistoryStatus("");
        setHistoryError(
          "The confirmed session could not be reconciled against the current document selection. Refresh authorized history before continuing.",
        );
        setMessage(
          "The confirmed session is available, but the document selection changed before readiness could be confirmed. The run was not started; check Recent history before continuing.",
        );
        return;
      }
      if (readinessOutcome.kind === "success") {
        const currentDocument = readinessOutcome.data;
        setActiveDocumentProjection({
          sessionId: preflight.thread_id,
          documentId: preflight.primary_doc_id,
          document: currentDocument,
          readinessStatus: currentDocument.status,
        });
        if (
          currentDocument.status !== "completed" &&
          currentDocument.status !== "completed_with_warnings"
        ) {
          setHistoryStatus("");
          setHistoryError(
            "A session was created but the document is no longer ready. Refresh authorized history before starting another review.",
          );
          setMessage(
            "Document readiness changed after preflight. The run was not started; check the document status before trying again.",
          );
          return;
        }
      } else {
        setSessionCheck("unavailable");
        setActiveDocumentProjection({
          sessionId: preflight.thread_id,
          documentId: preflight.primary_doc_id,
          document: null,
          readinessStatus: "unavailable",
        });
        setMessage(
          "Document readiness could not be confirmed after preflight. The run was not started; check Recent history and verify document status before continuing.",
        );
        setHistoryStatus("");
        setHistoryError(
          "The confirmed session exists, but document readiness is unavailable. Refresh authorized history after verifying document status.",
        );
        return;
      }
      if (!isCurrentAttempt()) return;
      setActivePrompt(query.trim());
      setSessionStarted(true);
      setMessage("The server accepted this scope. Agent Saul is reviewing.");
      const attemptId = crypto.randomUUID();
      const outcome = await beginRun(
        preflight.thread_id,
        [...preflight.allowed_doc_ids],
        preflight.primary_doc_id,
        query.trim(),
        (delta) => {
          setAssistantText((current) => current + delta);
        },
      );
      if (generation !== identityGeneration.current || !outcome) return;
      notifyAgentPhaseOutcome(attemptId, outcome);
      if (outcome.kind === "unconfirmed") {
        setMessage(
          "The connection ended before the server confirmed the outcome. Checking this session…",
        );
        if (selection === selectionGeneration.current)
          await openSession(preflight.thread_id, true);
      } else {
        setMessage(
          "The progress rail shows the outcome reported by the server.",
        );
      }
    } catch {
      if (generation === identityGeneration.current) {
        setHistoryStatus("");
        setHistoryError(
          "Review start is unconfirmed. Refresh authorized history before starting another review.",
        );
        setMessage(
          "The review start could not be confirmed. Check Recent history before starting another review.",
        );
      }
    } finally {
      if (preflightRequest.current === controller)
        preflightRequest.current = null;
      if (generation === identityGeneration.current) {
        preflightInFlight.current = false;
        setPending(false);
      }
    }
  }

  async function decide(interruptId: string, value: DecisionPayload) {
    if (decisionsBlocked) return;
    const drafts = new Map(decisionDrafts).set(interruptId, value);
    setDecisionDrafts(drafts);
    if (interrupts.length === 1) await submitDecisions(drafts);
  }

  async function submitDecisions(drafts: ReadonlyMap<string, DecisionPayload>) {
    if (
      !threadId ||
      running ||
      decisionInFlight.current ||
      decisionsBlocked ||
      !interrupts.length ||
      drafts.size !== interrupts.length ||
      !interrupts.every((item) => drafts.has(item.id))
    )
      return;
    const boundedAnswers = interrupts.map((item) => ({
      interruptId: item.id,
      payload: drafts.get(item.id)!,
    }));
    if (JSON.stringify(boundedAnswers).length > 65_536) {
      setMessage(
        "These answers exceed the in-memory safety limit and were not submitted. Shorten the response and try again.",
      );
      return;
    }
    decisionInFlight.current = true;
    phaseGeneration.current += 1;
    const attemptId = crypto.randomUUID();
    const generation = identityGeneration.current;
    const selection = selectionGeneration.current;
    const submitted: NonNullable<typeof submittedDecision> = {
      identityEpoch: identityEpoch.current ?? "",
      sessionId: threadId,
      interruptIds: interrupts.map((item) => item.id),
      answers: boundedAnswers,
      state: "checking",
    };
    setSubmittedDecision(submitted);
    if (assistantText)
      setPreviousOutput((current) => [...current, assistantText]);
    setAssistantText("");
    setMessage(
      "Sending your decision. The session stays pending until the server resumes it.",
    );
    try {
      const outcome = await resumeRun(drafts, (delta) =>
        setAssistantText((current) => current + delta),
      );
      if (generation !== identityGeneration.current) return;
      if (!outcome) {
        setSubmittedDecision({ ...submitted, state: "unconfirmed" });
        setMessage(
          "The decision response did not confirm an outcome. Its answer remains in memory while authorized session reads check the result.",
        );
        if (selection === selectionGeneration.current)
          await openSession(threadId, true, {
            ...submitted,
            state: "unconfirmed",
          });
        return;
      }
      notifyAgentPhaseOutcome(attemptId, outcome);
      if (
        outcome.kind === "unconfirmed" ||
        (outcome.kind === "failed" &&
          outcome.code === "INTERRUPT_RESUME_INVALID")
      ) {
        setSubmittedDecision({ ...submitted, state: "unconfirmed" });
        setMessage(
          "The decision outcome is unconfirmed. Checking the current session before offering another action…",
        );
        if (selection === selectionGeneration.current)
          await openSession(threadId, true, {
            ...submitted,
            state: "unconfirmed",
          });
      } else {
        setSubmittedDecision(null);
        setDecisionDrafts(new Map());
        setMessage(
          "The progress rail shows the outcome reported by the server.",
        );
      }
    } catch {
      if (generation !== identityGeneration.current) return;
      setSubmittedDecision({ ...submitted, state: "unconfirmed" });
      setMessage(
        "The decision response was lost. Its answer remains in memory while authorized session reads check the outcome; it will not be resent automatically.",
      );
      if (selection === selectionGeneration.current)
        await openSession(threadId, true, {
          ...submitted,
          state: "unconfirmed",
        });
    } finally {
      if (generation === identityGeneration.current)
        decisionInFlight.current = false;
    }
  }

  function onComposerKeyDown(event: ReactKeyboardEvent<HTMLTextAreaElement>) {
    if (
      (event.ctrlKey || event.metaKey) &&
      event.key === "Enter" &&
      !event.nativeEvent.isComposing &&
      event.nativeEvent.keyCode !== 229
    ) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  async function copyPlainText() {
    const text = assistantText
      .replace(/```[\w-]*\n?/g, "")
      .replace(/```/g, "")
      .replace(/^#{1,3}\s+/gm, "")
      .replace(/^[-*]\s+/gm, "• ")
      .replace(/\*\*(.*?)\*\*/g, "$1")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/\[([^\]]+)\]\(https?:\/\/[^)]+\)/g, "$1")
      .replace(/<[^>]*>/g, "");
    const clipped = text.slice(0, 100_000);
    try {
      await navigator.clipboard.writeText(clipped);
      setMessage(
        text.length > clipped.length
          ? "Copied the first 100,000 characters as plain text."
          : "Answer copied as plain text.",
      );
    } catch {
      setMessage(
        "Clipboard access is unavailable. Select the visible answer to copy it.",
      );
    }
  }

  useEffect(() => {
    if (initialSessionId && bootstrapReady && tenantId)
      void openSession(initialSessionId);
    // The keyed route owner remounts when the session or authority changes.
  }, [initialSessionId, bootstrapReady, tenantId]);

  async function openSession(
    sessionId: string,
    preserveVisibleState = false,
    submittedDecisionSnapshot?: NonNullable<typeof submittedDecision>,
  ) {
    const decisionToReconcile = submittedDecisionSnapshot ?? submittedDecision;
    const generation = identityGeneration.current;
    const selection = ++selectionGeneration.current;
    const phaseAtSelection = phaseGeneration.current;
    transcriptRequest.current?.abort();
    exportRequest.current?.abort();
    exportRequest.current = null;
    const controller = new AbortController();
    transcriptRequest.current = controller;
    const isCurrent = () =>
      selection === selectionGeneration.current &&
      generation === identityGeneration.current &&
      !controller.signal.aborted;
    setActiveSession(sessionId);
    if (activeDocumentProjection?.sessionId !== sessionId)
      setActiveDocumentProjection(null);
    if (confirmedScope?.threadId !== sessionId) setConfirmedScope(null);
    setSessionCheck("checking");
    setMessage("Checking run status against the authorized session reads…");
    if (!preserveVisibleState) {
      setTranscript([]);
      setTranscriptCursor(null);
      setTranscriptHaveMore(false);
    }
    setExportStatus("idle");
    if (!preserveVisibleState) {
      setDecisionDrafts(new Map());
      if (submittedDecision?.sessionId !== sessionId)
        setSubmittedDecision(null);
      setTranscriptStatus("Loading transcript…");
      restoreInterrupts(sessionId, []);
    }
    try {
      const [transcriptResult, interruptResult] = await Promise.all([
        readWithRetry(
          (signal) => readTranscript(sessionId, null, signal),
          controller.signal,
        ),
        readWithRetry(
          (signal) => readCurrentInterrupts(sessionId, signal),
          controller.signal,
        ),
      ]);
      if (!isCurrent()) return;
      if (
        transcriptResult.kind === "failure" ||
        interruptResult.kind === "failure"
      ) {
        setSessionCheck("unavailable");
        setMessage(
          "Authorized session state could not be fully read. The visible response remains unconfirmed; check again before taking another action.",
        );
        setTranscriptStatus(
          "Session state is unavailable. Check again to reconcile this session.",
        );
        return;
      }
      const page = transcriptResult.data;
      if (preserveVisibleState && transcript.length > 0)
        preserveTranscriptPosition();
      setTranscript((current) => {
        if (!preserveVisibleState) return page.rows;
        const rows = new Map(current.map((row) => [row.row_id, row]));
        for (const row of page.rows) rows.set(row.row_id, row);
        return [...rows.values()].sort(
          (left, right) =>
            left.turn_seq - right.turn_seq ||
            left.ordinal - right.ordinal ||
            left.row_id - right.row_id,
        );
      });
      if (!preserveVisibleState || transcript.length === 0) {
        setTranscriptCursor(page.nextCursor);
        setTranscriptHaveMore(page.hasMore);
      }
      let decisionStatus = "";
      if (
        interruptResult.kind === "success" &&
        phaseAtSelection === phaseGeneration.current
      ) {
        if (
          interruptResult.data.interrupts.length &&
          !preserveVisibleState &&
          !running &&
          threadId !== sessionId
        ) {
          setAssistantText("");
          setPreviousOutput([]);
        }
        restoreInterrupts(sessionId, interruptResult.data.interrupts);
        if (
          decisionToReconcile?.sessionId === sessionId &&
          decisionToReconcile.identityEpoch === identityEpoch.current
        ) {
          const stillOpen = decisionToReconcile.interruptIds.some((id) =>
            interruptResult.data.interrupts.some((item) => item.id === id),
          );
          setSubmittedDecision({
            ...decisionToReconcile,
            state: stillOpen ? "unconfirmed" : "resolved-elsewhere",
          });
        }
        const primaryDocument = interruptResult.data.primaryDocument;
        setActiveDocumentProjection(
          primaryDocument
            ? {
                sessionId,
                documentId: primaryDocument.documentId,
                document: null,
                readinessStatus: primaryDocument.readinessStatus,
              }
            : null,
        );
        if (interruptResult.data.interrupts.length)
          decisionStatus = " Current review decisions are available.";
        const outcomeStillUnconfirmed =
          preserveVisibleState &&
          progress.status === "unconfirmed" &&
          interruptResult.data.interrupts.length === 0;
        setSessionCheck(outcomeStillUnconfirmed ? "unavailable" : "resolved");
        setMessage(
          outcomeStillUnconfirmed
            ? "The authorized reads found no current interrupt and could not establish this run’s terminal outcome. It remains unconfirmed; check again before taking another action."
            : "Authorized transcript and current-interrupt reads completed. The current run outcome is shown only when its phase is confirmed.",
        );
      } else {
        decisionStatus = " Current review decisions could not be verified.";
        setSessionCheck("unavailable");
        setMessage(
          "Current session state could not be fully verified. Recovery remains unavailable.",
        );
      }
      setTranscriptStatus(
        (page.rows.length
          ? "Transcript loaded."
          : "This session has no transcript rows.") + decisionStatus,
      );
    } catch {
      if (!isCurrent()) return;
      setSessionCheck("unavailable");
      setMessage(
        "Authorized session state could not be fully read. The visible response remains unconfirmed; check again before taking another action.",
      );
      setTranscriptStatus(
        "Session state is unavailable. Check again to reconcile this session.",
      );
    } finally {
      if (transcriptRequest.current === controller)
        transcriptRequest.current = null;
    }
  }

  function preserveTranscriptPosition() {
    const list = transcriptList.current;
    if (!list) return;
    const listTop = list.getBoundingClientRect().top;
    const anchor = Array.from(list.children).find((child) => {
      const bounds = child.getBoundingClientRect();
      return bounds.bottom > listTop;
    });
    if (!(anchor instanceof HTMLElement)) return;
    const rowId = anchor.dataset["transcriptRowId"];
    if (!rowId) return;
    const offsetTop = anchor.getBoundingClientRect().top - listTop;
    transcriptAnchor.current = { rowId, offset: offsetTop };
    requestAnimationFrame(() => {
      const currentList = transcriptList.current;
      const currentItem = currentList
        ? Array.from(currentList.children).find(
            (child) =>
              (child as HTMLElement).dataset["transcriptRowId"] === rowId,
          )
        : undefined;
      if (!currentList || !(currentItem instanceof HTMLElement)) return;
      const currentOffset =
        currentItem.getBoundingClientRect().top -
        currentList.getBoundingClientRect().top;
      currentList.scrollTop += currentOffset - offsetTop;
    });
  }

  function preserveTranscriptAnchorAfterPage() {
    const list = transcriptList.current;
    if (!list) return;
    const listTop = list.getBoundingClientRect().top;
    const anchor = Array.from(list.children).find((child) => {
      return child.getBoundingClientRect().bottom > listTop;
    });
    if (!(anchor instanceof HTMLElement)) return;
    const rowId = anchor.dataset["transcriptRowId"];
    if (!rowId) return;
    const offset = anchor.getBoundingClientRect().top - listTop;
    transcriptAnchor.current = { rowId, offset };
    requestAnimationFrame(() => {
      const currentList = transcriptList.current;
      const currentAnchor = currentList
        ? Array.from(currentList.children).find(
            (child) =>
              (child as HTMLElement).dataset["transcriptRowId"] === rowId,
          )
        : undefined;
      if (!currentList || !(currentAnchor instanceof HTMLElement)) return;
      const nextOffset =
        currentAnchor.getBoundingClientRect().top -
        currentList.getBoundingClientRect().top;
      currentList.scrollTop += nextOffset - offset;
    });
  }

  async function loadMoreSessions() {
    if (!sessionsCursor) return;
    historyRequest.current?.abort();
    const controller = new AbortController();
    historyRequest.current = controller;
    const generation = identityGeneration.current;
    const lookup = ++historyGeneration.current;
    setHistoryStatus("Loading more sessions…");
    const outcome = await readWithRetry(
      (signal) =>
        listSessions(
          {
            cursor: sessionsCursor,
            status: statusFilter || undefined,
            attentionRequired: sessionView === "attention",
            documentId: documentFilter || undefined,
          },
          signal,
        ),
      controller.signal,
    );
    if (
      lookup !== historyGeneration.current ||
      generation !== identityGeneration.current ||
      controller.signal.aborted
    )
      return;
    if (outcome.kind === "failure") {
      setHistoryError(
        "More sessions could not be loaded. Retry when the service is online.",
      );
      return;
    }
    const page = outcome.data;
    setSessions((current) => [...current, ...page.sessions]);
    setSessionsCursor(page.nextCursor);
    setSessionsHaveMore(page.hasMore);
    setHistoryStatus("More sessions loaded.");
    if (historyRequest.current === controller) historyRequest.current = null;
  }

  async function retryHistory() {
    historyRequest.current?.abort();
    const controller = new AbortController();
    historyRequest.current = controller;
    const generation = identityGeneration.current;
    const lookup = ++historyGeneration.current;
    setHistoryError("");
    setHistoryStatus("Reconnecting to session history…");
    const outcome = await readWithRetry(
      (signal) =>
        listSessions(
          {
            status: statusFilter || undefined,
            attentionRequired: sessionView === "attention",
            documentId: documentFilter || undefined,
          },
          signal,
        ),
      controller.signal,
    );
    if (
      lookup !== historyGeneration.current ||
      generation !== identityGeneration.current ||
      controller.signal.aborted
    )
      return;
    if (outcome.kind === "failure") {
      setHistoryStatus("");
      setHistoryError(
        "Session history is offline. Retry when the service is online.",
      );
      return;
    }
    const page = outcome.data;
    setSessions(page.sessions);
    setSessionsCursor(page.nextCursor);
    setSessionsHaveMore(page.hasMore);
    setHistoryStatus(
      page.sessions.length
        ? "Session history loaded."
        : "No sessions match these filters.",
    );
    if (historyRequest.current === controller) historyRequest.current = null;
  }

  async function loadMoreTranscript() {
    if (!activeSession || !transcriptCursor || transcriptRequest.current)
      return;
    const generation = identityGeneration.current;
    const selection = selectionGeneration.current;
    const controller = new AbortController();
    transcriptRequest.current = controller;
    const isCurrent = () =>
      selection === selectionGeneration.current &&
      generation === identityGeneration.current &&
      !controller.signal.aborted;
    setTranscriptStatus("Loading more transcript rows…");
    try {
      const outcome = await readWithRetry(
        (signal) => readTranscript(activeSession, transcriptCursor, signal),
        controller.signal,
      );
      if (!isCurrent()) return;
      if (outcome.kind === "failure") {
        setTranscriptStatus(
          "More transcript rows could not be loaded. Retry when the service is online.",
        );
        return;
      }
      const page = outcome.data;
      preserveTranscriptAnchorAfterPage();
      setTranscript((current) => [...current, ...page.rows]);
      setTranscriptCursor(page.nextCursor);
      setTranscriptHaveMore(page.hasMore);
      setTranscriptStatus("More transcript rows loaded.");
    } finally {
      if (transcriptRequest.current === controller)
        transcriptRequest.current = null;
    }
  }

  async function downloadTranscript(sessionId: string) {
    if (exportRequest.current) return;
    const selection = selectionGeneration.current;
    const controller = new AbortController();
    exportRequest.current = controller;
    setExportStatus("pending");
    try {
      const outcome = await exportTranscript(sessionId, controller.signal);
      if (
        controller.signal.aborted ||
        selection !== selectionGeneration.current
      )
        return;
      if (outcome.kind === "failure") {
        setExportStatus("failed");
        return;
      }
      const blob = outcome.data;
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `transcript-${sessionId}.ndjson`;
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setExportStatus("complete");
    } catch {
      if (
        !controller.signal.aborted &&
        selection === selectionGeneration.current
      ) {
        setExportStatus("failed");
      }
    } finally {
      if (exportRequest.current === controller) exportRequest.current = null;
    }
  }

  return !bootstrapReady ? (
    <main
      id="workspace-content"
      tabIndex={-1}
      className="grid min-h-screen place-items-center bg-paper px-5 text-ink"
    >
      <section
        aria-live="polite"
        aria-busy={tenantOptionsLoading || !tenantId}
        className="max-w-md rounded-2xl border border-line bg-white p-6 shadow-panel"
      >
        <h1 className="font-display text-xl">
          Preparing your review workspace
        </h1>
        <p
          role={bootstrapError || tenantOptionsError ? "alert" : "status"}
          className="mt-3 text-sm leading-6 text-muted"
        >
          {tenantOptionsError ||
            bootstrapError ||
            message ||
            (tenantOptionsLoading
              ? "Loading your authorized workspaces…"
              : tenantId
                ? "Confirming your authenticated workspace…"
                : "Choose an authorized workspace to continue.")}
        </p>
        {(bootstrapError || tenantOptionsError) && (
          <button
            type="button"
            className="mt-4 min-h-10 rounded-lg border border-line px-3 text-sm font-semibold"
            onClick={() => retryBootstrapRef.current()}
          >
            Try again
          </button>
        )}
      </section>
    </main>
  ) : (
    <main
      id="workspace-content"
      tabIndex={-1}
      className="min-h-screen bg-paper text-ink"
    >
      <header className="border-b border-line bg-[#fbfaf7]">
        <div className="mx-auto flex max-w-[1440px] items-center justify-between px-5 py-4 md:px-10">
          <div className="flex items-center gap-3">
            <span
              aria-hidden="true"
              className="grid h-10 w-10 place-items-center rounded-xl bg-forest text-sm font-semibold tracking-wide text-white"
            >
              SA
            </span>
            <div>
              <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted">
                Saul / Counsel
              </p>
              <p className="font-display text-lg leading-tight">
                Review workspace
              </p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <details className="relative text-sm">
              <summary className="min-h-10 cursor-pointer list-none rounded-lg border border-line px-3 py-2 font-semibold focus-visible:outline-forest">
                Display preferences
              </summary>
              <div className="absolute right-0 z-20 mt-2 grid w-64 gap-3 rounded-xl border border-line bg-white p-4 text-ink shadow-panel">
                <label className="text-xs font-semibold">
                  Theme
                  <select
                    value={theme}
                    onChange={(event) =>
                      setTheme(
                        event.target.value as "system" | "light" | "dark",
                      )
                    }
                    className="mt-1 w-full rounded-lg border-line text-sm"
                  >
                    <option value="system">Use device setting</option>
                    <option value="light">Light</option>
                    <option value="dark">Dark</option>
                  </select>
                </label>
                <label className="flex items-center gap-2 text-xs font-semibold">
                  <input
                    type="checkbox"
                    checked={reducedMotion}
                    onChange={(event) => setReducedMotion(event.target.checked)}
                  />
                  Reduce motion
                </label>
                <label className="text-xs font-semibold">
                  Workspace panel width ({sidebarWidth}px)
                  <input
                    type="range"
                    min="260"
                    max="480"
                    step="10"
                    value={sidebarWidth}
                    onChange={(event) =>
                      setSidebarWidth(Number(event.target.value))
                    }
                    className="mt-2 w-full"
                  />
                </label>
                <p className="text-[11px] leading-4 text-muted">
                  Only theme and motion settings are stored on this device.
                </p>
              </div>
            </details>
            <span className="hidden items-center gap-2 text-xs font-medium text-muted sm:flex">
              <span
                className="h-2 w-2 rounded-full bg-forest"
                aria-hidden="true"
              />
              Private session
            </span>
          </div>
        </div>
      </header>

      <div
        className="review-layout mx-auto grid max-w-[1440px] gap-6 px-5 py-7 md:px-10 lg:py-10"
        style={
          { "--workspace-sidebar-width": `${sidebarWidth}px` } as CSSProperties
        }
      >
        <Sheet
          open={!isCompactLayout || mobileDrawer !== null}
          modal={isCompactLayout}
          onOpenChange={(open) => {
            if (!open) setMobileDrawer(null);
          }}
        >
          <nav aria-label="Workspace panels" className="flex gap-2 lg:hidden">
            <SheetTrigger asChild>
              <button
                type="button"
                onClick={() => setMobileDrawer("progress")}
                className="min-h-11 flex-1 rounded-lg border border-line bg-white px-3 text-sm font-semibold"
              >
                Review progress
              </button>
            </SheetTrigger>
            <SheetTrigger asChild>
              <button
                type="button"
                onClick={() => setMobileDrawer("history")}
                className="min-h-11 flex-1 rounded-lg border border-line bg-white px-3 text-sm font-semibold"
              >
                Session history
              </button>
            </SheetTrigger>
          </nav>
          <section aria-labelledby="workspace-title" className="min-w-0">
            <div className="mb-7 max-w-3xl">
              <p className="mb-2 text-xs font-semibold uppercase tracking-[0.18em] text-forest">
                Document intelligence
              </p>
              <h1
                id="workspace-title"
                className="font-display text-3xl leading-tight tracking-tight md:text-4xl"
              >
                A considered review starts with the record.
              </h1>
              <p className="mt-3 max-w-2xl text-sm leading-6 text-muted">
                Choose the records in scope, confirm their ingestion status,
                then ask Agent Saul to prepare a grounded review. Scope is
                checked again by the server when the run starts.
              </p>
              {apiReachability === "unavailable" && (
                <div
                  role="status"
                  className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber/30 bg-[#fffaf0] px-4 py-3 text-sm"
                >
                  <span>
                    {onlineHint
                      ? "Run availability could not be refreshed. History and review reads are checked independently."
                      : "Your browser reports an offline connection. This is only a connectivity hint; authorized reads keep their own status."}
                  </span>
                  <button
                    type="button"
                    onClick={() => retryBootstrapRef.current()}
                    className="min-h-10 rounded-lg border border-line bg-white px-3 font-semibold"
                  >
                    Try again
                  </button>
                </div>
              )}
              {historyError && (
                <div
                  role="alert"
                  className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber/30 bg-[#fffaf0] px-4 py-3 text-sm"
                >
                  <span>
                    {historyError}
                    {!onlineHint &&
                      " Your browser reports offline status, which is only a connectivity hint."}
                  </span>
                  <button
                    type="button"
                    onClick={() => void retryHistory()}
                    className="min-h-10 rounded-lg border border-line bg-white px-3 font-semibold"
                  >
                    Try again
                  </button>
                </div>
              )}
            </div>

            <div className="grid gap-5 xl:grid-cols-[minmax(0,0.92fr)_minmax(0,1.08fr)]">
              <section
                className="rounded-2xl border border-line bg-white p-5 shadow-panel md:p-6"
                aria-labelledby="scope-title"
              >
                <div className="mb-5 flex items-start justify-between gap-4">
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted">
                      01 / Record set
                    </p>
                    <h2 id="scope-title" className="mt-1 font-display text-xl">
                      Authorized scope
                    </h2>
                  </div>
                  <span className="rounded-full bg-mint px-3 py-1 text-xs font-semibold text-forest">
                    {selected.length} selected
                  </span>
                </div>

                <form className="flex gap-2" onSubmit={addDocument}>
                  <label htmlFor="document-id" className="sr-only">
                    Document ID
                  </label>
                  <input
                    id="document-id"
                    value={documentId}
                    disabled={pending || running || interrupts.length > 0}
                    onChange={(event) => setDocumentId(event.target.value)}
                    placeholder="Enter a document ID"
                    className="min-w-0 flex-1 rounded-lg border-line bg-[#fcfcfa] px-3 py-2.5 text-sm placeholder:text-[#929d9a] focus:border-forest focus:ring-forest"
                  />
                  <button
                    type="submit"
                    disabled={pending || !documentId.trim()}
                    className="rounded-lg bg-ink px-4 py-2 text-sm font-semibold text-white transition hover:bg-forest disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    Verify
                  </button>
                </form>
                <p className="mt-2 text-xs leading-5 text-muted">
                  Each record is checked through the authenticated document
                  status endpoint. Tenant and access decisions stay on the
                  server.
                </p>

                <ul
                  className="mt-5 space-y-2"
                  aria-label="Authorized documents"
                >
                  {documents.map((document) => {
                    const isSelected = selected.includes(document.doc_id);
                    const canRun =
                      document.status === "completed" ||
                      document.status === "completed_with_warnings";
                    return (
                      <li
                        key={document.doc_id}
                        className="flex items-start gap-3 rounded-xl border border-line px-3 py-3"
                      >
                        <input
                          aria-label={`Include ${document.title}`}
                          type="checkbox"
                          checked={isSelected}
                          disabled={pending || running || interrupts.length > 0}
                          onChange={(event) =>
                            setSelected((current) =>
                              event.target.checked
                                ? [...current, document.doc_id]
                                : current.filter(
                                    (id) => id !== document.doc_id,
                                  ),
                            )
                          }
                          className="mt-1 rounded border-[#aab7b0] text-forest focus:ring-forest"
                        />
                        <div className="min-w-0 flex-1">
                          <p className="truncate text-sm font-semibold">
                            {document.title}
                          </p>
                          <p className="mt-0.5 truncate font-mono text-[11px] text-muted">
                            {document.doc_id}
                          </p>
                          {!canRun && (
                            <p className="mt-2 text-xs font-medium text-amber">
                              This record cannot be used until ingestion is
                              ready.
                            </p>
                          )}
                        </div>
                        <span
                          className={`shrink-0 rounded-full px-2.5 py-1 text-[11px] font-semibold ${canRun ? "bg-mint text-forest" : "bg-[#f8ead5] text-amber"}`}
                        >
                          {readinessLabel(document.status)}
                          {document.warning_count > 0
                            ? ` · ${document.warning_count} warnings`
                            : ""}
                        </span>
                      </li>
                    );
                  })}
                </ul>
                {documents.length === 0 && (
                  <div className="mt-5 rounded-xl border border-dashed border-line bg-[#fbfaf7] p-5 text-center text-sm text-muted">
                    No records in scope yet. Verify a document ID to see its
                    access and readiness.
                  </div>
                )}
              </section>

              <section
                className="rounded-2xl border border-line bg-white p-5 shadow-panel md:p-6"
                aria-labelledby="question-title"
              >
                <div className="mb-5">
                  <p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted">
                    02 / Review brief
                  </p>
                  <h2 id="question-title" className="mt-1 font-display text-xl">
                    What should Saul examine?
                  </h2>
                </div>
                <PromptInput
                  value={query}
                  pending={pending}
                  running={running}
                  blocked={!ready || newReviewsAvailable === false}
                  locked={interrupts.length > 0}
                  maxLength={4096}
                  onChange={setQuery}
                  onSubmit={start}
                  onKeyDown={onComposerKeyDown}
                />
                {newReviewsAvailable === false ? (
                  <p role="status" className="mt-3 text-sm text-amber">
                    New reviews are temporarily unavailable. Your existing
                    history and authorized review reads remain available.
                  </p>
                ) : newReviewsAvailable === undefined ? (
                  <p role="status" className="mt-3 text-xs text-muted">
                    New review availability has not been confirmed. The server
                    will continue to enforce admission.
                  </p>
                ) : null}
                {scopeConfirmedForSelection && (
                  <div
                    className="mt-3 rounded-xl border border-line bg-[#fbfaf7] p-3"
                    aria-label="Suggested questions for confirmed document scope"
                  >
                    <p className="text-xs font-semibold text-muted">
                      Suggested questions for the confirmed scope
                    </p>
                    <div className="mt-2 flex flex-wrap gap-2">
                      {[
                        "Summarize the key obligations and cite their supporting clauses.",
                        "Identify termination rights, notice periods, and exceptions.",
                        "Review indemnity and limitation of liability terms for open issues.",
                      ].map((starter) => (
                        <button
                          key={starter}
                          type="button"
                          disabled={pending || running || interrupts.length > 0}
                          onClick={() => {
                            setQuery(starter);
                            requestAnimationFrame(() =>
                              document
                                .getElementById("review-question")
                                ?.focus(),
                            );
                          }}
                          className="min-h-9 rounded-full border border-line bg-white px-3 py-1 text-left text-xs font-medium text-ink focus-visible:outline-forest disabled:opacity-50"
                        >
                          {starter}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                {!ready && (
                  <p className="mt-3 text-xs leading-5 text-amber">
                    Select at least one authorized record that is ready. Records
                    marked “Ingestion in progress” or “Ingestion failed” block a
                    run.
                  </p>
                )}
              </section>
            </div>

            <section
              className="mt-6 rounded-2xl border border-line bg-white p-5 shadow-panel md:p-6"
              aria-labelledby="transcript-title"
            >
              <div className="mb-4 flex items-center justify-between gap-4">
                <div>
                  <p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted">
                    03 / Live record
                  </p>
                  <h2
                    ref={transcriptHeading}
                    id="transcript-title"
                    tabIndex={-1}
                    className="mt-1 font-display text-xl focus-visible:outline-forest"
                  >
                    Current run
                  </h2>
                </div>
                {sessionStarted && (
                  <span className="rounded-full border border-line px-3 py-1 text-xs text-muted">
                    In memory · not persisted here
                  </span>
                )}
              </div>
              {scopedSubmittedDecision && (
                <div
                  role="status"
                  className="mb-4 rounded-xl border border-amber/40 bg-[#fffaf0] p-4 text-sm"
                >
                  <p className="font-semibold">
                    {scopedSubmittedDecision.state === "resolved-elsewhere"
                      ? "The prompt is no longer open. This read does not prove whether your submitted answer was saved."
                      : "Your submitted answer remains unconfirmed. Resume is held until authorized session state changes."}
                  </p>
                  <details className="mt-2">
                    <summary className="cursor-pointer font-medium">
                      Show the answer held in this page
                    </summary>
                    <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-words rounded bg-white p-3 text-xs">
                      {scopedSubmittedDecision.answers
                        .map(
                          ({ interruptId, payload }) =>
                            `${interruptId}: ${JSON.stringify(payload).slice(0, 8192)}`,
                        )
                        .join("\n")}
                    </pre>
                  </details>
                </div>
              )}
              {interrupts.length > 0 && (
                <button
                  type="button"
                  onClick={focusCurrentPrompt}
                  className="mb-3 min-h-11 rounded-lg border border-amber/40 bg-[#fffaf0] px-3 text-sm font-semibold text-ink focus-visible:outline-forest"
                >
                  Action required · {interrupts.length} prompt
                  {interrupts.length === 1 ? "" : "s"} · {validDecisionCount}/
                  {interrupts.length} valid answers
                </button>
              )}
              {sessionCheck === "checking" && (
                <p
                  role="status"
                  className="mb-3 rounded-lg bg-[#f8f8f5] px-3 py-2 text-sm"
                >
                  Checking run status. Recovery controls remain unavailable
                  until the authorized transcript and current-interrupt reads
                  finish.
                </p>
              )}
              <p
                id="workspace-announcement"
                aria-live="off"
                className="mb-3 min-h-5 text-sm text-muted"
              >
                {message ||
                  "Your review output will appear here as it arrives."}
              </p>
              <LiveAnnouncement message={message} />
              <LiveAnnouncement message={stageAnnouncement} />
              {threadId &&
                (progress.status === "running" ||
                  progress.status === "starting") && (
                  <button
                    type="button"
                    onClick={() => {
                      cancelRun();
                      setMessage(
                        "Cancellation requested. Checking what the server recorded.",
                      );
                    }}
                    className="mb-3 min-h-10 rounded-lg border border-line px-3 text-sm font-semibold"
                  >
                    Cancel run
                  </button>
                )}
              {threadId &&
                (!activeSession || activeSession === threadId) &&
                !running &&
                sessionCheck !== "checking" &&
                (scopedSubmittedDecision?.state === "unconfirmed" ||
                  progress.status === "unconfirmed" ||
                  progress.status === "cancelled" ||
                  (progress.status === "failed" && retryable)) && (
                  <button
                    type="button"
                    onClick={() => void openSession(threadId, true)}
                    className="mb-3 min-h-10 rounded-lg border border-line px-3 text-sm font-semibold"
                  >
                    {sessionCheck === "unavailable"
                      ? "Check again"
                      : "Check session"}
                  </button>
                )}
              <TerminalRunError
                message={
                  progress.status === "failed" && !retryable
                    ? `This run stopped with ${errorCode ?? "a terminal error"}. It will not be retried automatically.`
                    : ""
                }
              />
              <MessageScroller
                key={threadId ?? "empty"}
                reducedMotion={reducedMotion}
              >
                {activePrompt && (
                  <MessageScrollerItem
                    key={`${threadId ?? "active"}:prompt`}
                    messageId={`${threadId ?? "active"}:prompt`}
                    scrollAnchor
                  >
                    <Message role="user">{activePrompt}</Message>
                  </MessageScrollerItem>
                )}
                {previousOutput.map((content, index) => (
                  <MessageScrollerItem
                    key={`previous-${index}`}
                    messageId={`${threadId ?? "active"}:previous:${index}`}
                  >
                    <Message role="assistant">{content}</Message>
                  </MessageScrollerItem>
                ))}
                {assistantText ? (
                  <MessageScrollerItem
                    key={`${threadId ?? "active"}:assistant`}
                    messageId={`${threadId ?? "active"}:assistant`}
                  >
                    <Message role="assistant">{assistantText}</Message>
                  </MessageScrollerItem>
                ) : (
                  previousOutput.length === 0 && (
                    <p className="text-sm text-muted">
                      Waiting for a run to begin.
                    </p>
                  )
                )}
              </MessageScroller>
              {assistantText && (
                <button
                  type="button"
                  onClick={() => void copyPlainText()}
                  className="mt-3 min-h-10 rounded-lg border border-line px-3 text-sm font-medium"
                >
                  Copy answer as plain text
                </button>
              )}
              {interrupts.map((interrupt) => (
                <DecisionGate
                  key={interrupt.id}
                  interrupt={interrupt}
                  busy={running || decisionInFlight.current || decisionsBlocked}
                  saved={decisionDrafts.has(interrupt.id)}
                  submitted={
                    scopedSubmittedDecision?.interruptIds.includes(
                      interrupt.id,
                    ) ?? false
                  }
                  onSubmit={(value) => decide(interrupt.id, value)}
                />
              ))}
              {interrupts.length > 1 && (
                <div className="mt-4 rounded-xl border border-line bg-white p-4">
                  <p role="status" className="text-sm text-muted">
                    {validDecisionCount} of {interrupts.length} answers are
                    individually valid against the current server-authorized
                    prompts. Complete or correct each blocked prompt before
                    resuming.
                  </p>
                  <button
                    type="button"
                    disabled={
                      running ||
                      decisionInFlight.current ||
                      decisionsBlocked ||
                      decisionDrafts.size !== interrupts.length ||
                      !interrupts.every((item) => decisionDrafts.has(item.id))
                    }
                    onClick={() => void submitDecisions(decisionDrafts)}
                    className="decision-button mt-3"
                  >
                    Resume with decisions
                  </button>
                </div>
              )}
            </section>
          </section>

          <SheetContent
            side="right"
            portal={isCompactLayout}
            overlay={isCompactLayout}
            forceMount={isCompactLayout}
            role={isCompactLayout ? "dialog" : "complementary"}
            aria-hidden={isCompactLayout && mobileDrawer === null}
            aria-labelledby={isCompactLayout ? "mobile-panel-title" : undefined}
            onOpenAutoFocus={(event) => {
              if (!isCompactLayout) event.preventDefault();
            }}
            data-drawer={mobileDrawer ?? "closed"}
            className="workspace-sidebar lg:static lg:inset-auto lg:top-auto lg:right-auto lg:col-start-2 lg:row-start-1 lg:h-auto lg:max-h-none lg:w-auto lg:max-w-none lg:translate-x-0 lg:translate-y-0 lg:self-start lg:overflow-visible lg:border-0 lg:bg-transparent lg:p-0 lg:shadow-none"
          >
            <SheetTitle id="mobile-panel-title" className="sr-only">
              {mobileDrawer === "history"
                ? "Session history"
                : "Review progress"}
            </SheetTitle>
            <div className="mb-3 flex items-center justify-between lg:hidden">
              <p className="font-semibold">
                {mobileDrawer === "history"
                  ? "Session history"
                  : "Review progress"}
              </p>
              <button
                type="button"
                onClick={() => setMobileDrawer(null)}
                className="min-h-10 rounded-lg border border-line px-3 text-sm font-semibold"
              >
                Close panel
              </button>
            </div>
            <ActiveReviewCard
              document={
                activeReviewDocument
                  ? {
                      id: activeReviewDocument.documentId,
                      title:
                        activeReviewDocument.document?.title ??
                        "Authorized primary document",
                      status:
                        activeReviewDocument.document?.status !== undefined
                          ? readinessLabel(activeReviewDocument.document.status)
                          : activeReviewDocument.readinessStatus ===
                                "unavailable" ||
                              activeReviewDocument.readinessStatus === null
                            ? "Readiness unavailable from the current document status read"
                            : readinessLabel(
                                activeReviewDocument.readinessStatus,
                              ),
                    }
                  : null
              }
              documentScopeCount={
                selectedSessionSummary?.documentScope.length ??
                (confirmedScope?.threadId === activeSession
                  ? confirmedScope.allowedDocIds.length
                  : null)
              }
              stage={currentStage}
            />
            <section className="progress-pane rounded-2xl border border-[#284f43] bg-[#203c35] p-5 text-white shadow-panel md:p-6">
              <p className="text-xs font-semibold uppercase tracking-[0.15em] text-[#b8d1c3]">
                Live telemetry
              </p>
              <h2 id="progress-title" className="mt-1 font-display text-xl">
                Review path
              </h2>
              <p
                role={announcesActiveStage ? undefined : "status"}
                aria-live={announcesActiveStage ? "off" : "polite"}
                className="mt-4 rounded-lg bg-white/10 px-3 py-2 text-sm font-medium"
              >
                {safeStatusLabel(progress.status)}
              </p>
              {progress.status === "running" &&
                progress.completedStepCount === 0 &&
                !progress.activityObserved && (
                  <p className="mt-2 text-xs text-white/70">
                    The run is still active. No new progress details have
                    arrived yet.
                  </p>
                )}
              <div
                className="mt-5 border-l border-white/20 pl-4"
                aria-label="Run progress"
              >
                <div className="relative pb-5">
                  <span
                    className="absolute -left-[21px] top-1 h-3 w-3 rounded-full border-2 border-[#c8dfd2] bg-[#203c35]"
                    aria-hidden="true"
                  />
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-[#b8d1c3]">
                    Safe current stage
                  </p>
                  <p className="mt-1 text-sm font-semibold">
                    {safeStageLabel(progress.activeStage)}
                  </p>
                </div>
                <div className="relative">
                  <span
                    className="absolute -left-[21px] top-1 h-3 w-3 rounded-full border-2 border-white/30 bg-[#203c35]"
                    aria-hidden="true"
                  />
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-[#b8d1c3]">
                    Completed steps
                  </p>
                  {progress.completedStepCount > 0 ? (
                    <details className="mt-2">
                      <summary className="cursor-pointer text-sm font-medium focus-visible:outline-white">
                        {progress.completedStepCount} review step
                        {progress.completedStepCount === 1 ? "" : "s"} closed
                      </summary>
                      <ol className="mt-2 space-y-2 text-sm text-white/80">
                        {Array.from(
                          { length: progress.completedStepCount },
                          (_, index) => (
                            <li key={index}>Review step closed</li>
                          ),
                        )}
                      </ol>
                    </details>
                  ) : (
                    <p className="mt-1 text-sm text-white/65">
                      No completed steps observed yet
                    </p>
                  )}
                </div>
              </div>
              {progress.activityObserved && (
                <details className="mt-5 rounded-lg border border-white/15 px-3 py-3">
                  <summary className="cursor-pointer text-sm font-semibold focus-visible:outline-white">
                    Review activity observed
                  </summary>
                  <p className="mt-2 text-xs leading-5 text-white/70">
                    Activity details are not part of the safe progress
                    projection.
                  </p>
                </details>
              )}
              {progress.unknownEventCount > 0 && (
                <p role="status" className="mt-3 text-xs text-white/70">
                  Additional progress update received. Details are unavailable.
                </p>
              )}
              <p className="mt-6 border-t border-white/15 pt-4 text-xs leading-5 text-white/65">
                Progress is tied to the current run connection. A closed step
                does not confirm that the run completed.
              </p>
            </section>
            <EvidencePanel
              interrupts={interrupts}
              sessionId={
                activeSession && threadId === activeSession
                  ? activeSession
                  : null
              }
              identityKey={bootstrapReady ? identityEpoch.current : null}
              tenantId={tenantId}
            />
            <section className="workspace-note mt-4 rounded-2xl border border-line bg-white p-4 text-xs leading-5 text-muted">
              <p className="font-semibold text-ink">Review workspace</p>
              <p className="mt-1">
                This run view is the foundation for transcript history and
                decision controls. Runs use the authenticated API origin and are
                never saved to browser storage.
              </p>
            </section>
            <section
              className="history-pane mt-4 rounded-2xl border border-line bg-white p-4 shadow-panel"
              aria-labelledby="history-title"
            >
              <p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted">
                Owner-authorized sessions
              </p>
              <h2 id="history-title" className="mt-1 font-display text-lg">
                {sessionView === "attention"
                  ? "Needs attention"
                  : "Recent history"}
              </h2>
              <div
                className="mt-3 grid grid-cols-2 gap-2"
                aria-label="Session history views"
              >
                {(
                  [
                    ["attention", "Needs attention"],
                    ["recent", "Recent history"],
                  ] as const
                ).map(([view, label]) => (
                  <button
                    key={view}
                    type="button"
                    aria-pressed={sessionView === view}
                    onClick={() => setSessionView(view)}
                    className={`min-h-10 rounded-lg border px-2 text-xs font-semibold focus-visible:outline-forest ${sessionView === view ? "border-forest bg-mint text-forest" : "border-line bg-white text-muted"}`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div className="mt-3 grid gap-2">
                <label className="text-xs font-medium text-muted">
                  Status
                  <select
                    value={statusFilter}
                    onChange={(event) => setStatusFilter(event.target.value)}
                    className="mt-1 w-full rounded-lg border-line text-sm text-ink focus:border-forest focus:ring-forest"
                  >
                    <option value="">All statuses</option>
                    <option value="active">Active</option>
                    <option value="clarifying">Clarifying</option>
                    <option value="resumed">Resumed</option>
                    <option value="completed">Completed</option>
                    <option value="failed">Failed</option>
                    <option value="cancelled">Cancelled</option>
                  </select>
                </label>
                <label className="text-xs font-medium text-muted">
                  Authorized document
                  <select
                    value={documentFilter}
                    onChange={(event) => setDocumentFilter(event.target.value)}
                    className="mt-1 w-full rounded-lg border-line text-sm text-ink focus:border-forest focus:ring-forest"
                  >
                    <option value="">All authorized documents</option>
                    {documents.map((document) => (
                      <option key={document.doc_id} value={document.doc_id}>
                        {document.title}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <p
                role="status"
                aria-live="polite"
                className="mt-3 text-xs text-muted"
              >
                {historyError || historyStatus}
              </p>
              <ul className="mt-2 max-h-72 space-y-2 overflow-y-auto">
                {sessions.map((session) => (
                  <li key={session.sessionId}>
                    <button
                      type="button"
                      disabled={running}
                      aria-current={
                        activeSession === session.sessionId ? "true" : undefined
                      }
                      onClick={() =>
                        void navigate({
                          to: "/agent-saul/$sessionId",
                          params: { sessionId: session.sessionId },
                        })
                      }
                      className={`w-full rounded-xl border p-3 text-left focus:outline-none focus:ring-2 focus:ring-forest disabled:cursor-not-allowed disabled:opacity-55 ${activeSession === session.sessionId ? "border-forest bg-mint/50" : "border-line hover:bg-[#fbfaf7]"}`}
                    >
                      <span className="flex items-center justify-between gap-2">
                        <span className="truncate font-mono text-[11px] text-muted">
                          {session.sessionId}
                        </span>
                        <span className="shrink-0 text-[11px] font-semibold text-ink">
                          {session.attentionRequired
                            ? "Needs attention"
                            : sessionStageLabel(session.status).replace(
                                "Session status: ",
                                "",
                              )}
                        </span>
                      </span>
                      <span className="mt-1 block text-[11px] text-muted">
                        Updated{" "}
                        {session.updatedAt &&
                        Number.isFinite(Date.parse(session.updatedAt))
                          ? new Date(session.updatedAt).toLocaleString()
                          : "time unavailable"}
                        {interruptReasonLabel(session.interruptReason)
                          ? ` · ${interruptReasonLabel(session.interruptReason)}`
                          : ""}
                      </span>
                    </button>
                  </li>
                ))}
                {sessions.length === 0 &&
                  historyStatus &&
                  !historyStatus.includes("Loading") && (
                    <li className="rounded-lg border border-dashed border-line p-3 text-sm text-muted">
                      {historyError
                        ? "Authorized sessions are unavailable."
                        : sessionView === "attention"
                          ? "No owner-authorized sessions currently need attention."
                          : "No recent owner-authorized sessions match these filters."}
                    </li>
                  )}
              </ul>
              {sessionsHaveMore && (
                <button
                  type="button"
                  onClick={() => void loadMoreSessions()}
                  className="mt-3 min-h-10 w-full rounded-lg border border-line text-sm font-semibold text-forest hover:bg-mint focus:outline-none focus:ring-2 focus:ring-forest"
                >
                  Load more sessions
                </button>
              )}
              {activeSession && (
                <div className="mt-4 border-t border-line pt-4">
                  <h3 className="font-display text-base">
                    Selected transcript
                  </h3>
                  <FinalReportPanel
                    sessionId={activeSession}
                    identityKey={bootstrapReady ? identityEpoch.current : null}
                    tenantId={tenantId}
                  />
                  <button
                    type="button"
                    disabled={exportStatus === "pending"}
                    onClick={() => void downloadTranscript(activeSession)}
                    className="mt-3 min-h-10 w-full rounded-lg border border-line text-sm font-semibold text-forest disabled:opacity-55"
                  >
                    {exportStatus === "pending"
                      ? "Preparing download…"
                      : "Download transcript"}
                  </button>
                  {exportStatus === "failed" && (
                    <p role="alert" className="mt-2 text-xs text-red-800">
                      The download could not be prepared. Check your access and
                      try again.
                    </p>
                  )}
                  <LiveAnnouncement
                    message={
                      exportStatus === "complete"
                        ? "Transcript download started."
                        : ""
                    }
                  />
                  <p
                    role="status"
                    aria-live="polite"
                    className="mt-1 text-xs text-muted"
                  >
                    {transcriptStatus}
                  </p>
                  <ol
                    ref={transcriptList}
                    onScroll={() => {
                      const list = transcriptList.current;
                      if (!list) return;
                      const listTop = list.getBoundingClientRect().top;
                      const anchor = Array.from(list.children).find(
                        (child) =>
                          child.getBoundingClientRect().bottom > listTop,
                      );
                      if (!(anchor instanceof HTMLElement)) return;
                      const rowId = anchor.dataset["transcriptRowId"];
                      if (!rowId) return;
                      transcriptAnchor.current = {
                        rowId,
                        offset: anchor.getBoundingClientRect().top - listTop,
                      };
                    }}
                    className="mt-3 max-h-80 space-y-2 overflow-y-auto"
                  >
                    {transcript.map((row) => (
                      <li
                        key={row.row_id}
                        data-transcript-row-id={row.row_id}
                        className="rounded-lg bg-[#f8f8f5] p-3"
                      >
                        <p className="text-[11px] font-semibold uppercase text-muted">
                          {row.redacted ? "Erased turn" : row.role}
                        </p>
                        <div className="mt-1 whitespace-pre-wrap break-words text-xs leading-5 text-ink">
                          {row.redacted ? (
                            "This content was erased."
                          ) : (
                            <SafeMarkdown
                              content={(row.content ?? "").slice(0, 20_000)}
                            />
                          )}
                        </div>
                      </li>
                    ))}
                  </ol>
                  {transcriptHaveMore && (
                    <button
                      type="button"
                      onClick={() => void loadMoreTranscript()}
                      className="mt-3 min-h-10 w-full rounded-lg border border-line text-sm font-semibold text-forest hover:bg-mint focus:outline-none focus:ring-2 focus:ring-forest"
                    >
                      Load more transcript
                    </button>
                  )}
                </div>
              )}
            </section>
          </SheetContent>
        </Sheet>
      </div>
    </main>
  );
}
