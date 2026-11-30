import {
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type CSSProperties,
} from "react";
import { flushSync } from "react-dom";
import {
  ApiRequestError,
  checkDocumentStatus,
  isRunReady,
  loadConsoleBootstrap,
  listSessions,
  preflightSession,
  readTranscript,
  readinessLabel,
  setActiveTenantId,
  type AuthorizedDocument,
  type SessionSummary,
  type TranscriptRow,
} from "./api";
import { humanizeNode, safeStatusLabel } from "./progress";
import { useRunConsole } from "./RunProvider";
import { DecisionGate } from "./DecisionGate";
import { SafeMarkdown } from "./SafeMarkdown";
import type { DecisionPayload } from "./client";
import { useTenantIdentity } from "./TenantSelector";
import { LiveAnnouncement, TerminalRunError } from "./LiveAnnouncement";

export default function App() {
  const {
    progress,
    beginRun,
    resumeRun,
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
  const [pending, setPending] = useState(false);
  const [message, setMessage] = useState("");
  const [sessionStarted, setSessionStarted] = useState(false);
  const [selected, setSelected] = useState<string[]>([]);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [sessionsCursor, setSessionsCursor] = useState<string | null>(null);
  const [sessionsHaveMore, setSessionsHaveMore] = useState(false);
  const [historyStatus, setHistoryStatus] = useState("");
  const [historyError, setHistoryError] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [attentionFilter, setAttentionFilter] = useState("");
  const [documentFilter, setDocumentFilter] = useState("");
  const [activeSession, setActiveSession] = useState<string | null>(null);
  const [transcript, setTranscript] = useState<TranscriptRow[]>([]);
  const [transcriptCursor, setTranscriptCursor] = useState<string | null>(null);
  const [transcriptHaveMore, setTranscriptHaveMore] = useState(false);
  const [transcriptStatus, setTranscriptStatus] = useState("");
  const [unread, setUnread] = useState(0);
  const [bootstrapReady, setBootstrapReady] = useState(false);
  const [bootstrapError, setBootstrapError] = useState("");
  const [mobileDrawer, setMobileDrawer] = useState<
    "progress" | "history" | null
  >(null);
  const [theme, setTheme] = useState<"system" | "light" | "dark">("system");
  const [reducedMotion, setReducedMotion] = useState(false);
  const [sidebarWidth, setSidebarWidth] = useState(320);
  const [preferencesLoaded, setPreferencesLoaded] = useState(false);
  const transcriptViewport = useRef<HTMLDivElement>(null);
  const transcriptEnd = useRef<HTMLDivElement>(null);
  const drawerRef = useRef<HTMLElement>(null);
  const drawerOpener = useRef<HTMLButtonElement>(null);
  const transcriptHeading = useRef<HTMLHeadingElement>(null);
  const hadInterrupts = useRef(false);
  const followLatest = useRef(true);
  const redirecting = useRef(false);
  const identityEpoch = useRef<string | null>(null);
  const identityGeneration = useRef(0);
  const bootstrapGeneration = useRef(0);
  const previousTenantId = useRef<string | null>(null);
  const pendingTenantTransition = useRef(false);

  useEffect(() => {
    const preferenceKey = "agent-console-presentation-v1";
    try {
      const raw = window.localStorage.getItem(preferenceKey);
      if (raw) {
        const preferences: unknown = JSON.parse(raw);
        if (preferences && typeof preferences === "object") {
          const value = preferences as Record<string, unknown>;
          if (["system", "light", "dark"].includes(String(value.theme)))
            setTheme(value.theme as "system" | "light" | "dark");
          if (typeof value.reducedMotion === "boolean")
            setReducedMotion(value.reducedMotion);
          if (
            typeof value.sidebarWidth === "number" &&
            Number.isFinite(value.sidebarWidth)
          )
            setSidebarWidth(Math.min(480, Math.max(260, value.sidebarWidth)));
        }
      }
    } catch {
      // Preferences are optional; a blocked storage API falls back to defaults.
    } finally {
      setPreferencesLoaded(true);
    }
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.dataset.reducedMotion = String(reducedMotion);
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
    if (mobileDrawer) {
      const previousOverflow = document.body.style.overflow;
      document.body.style.overflow = "hidden";
      drawerRef.current?.focus();
      const onKeyDown = (event: KeyboardEvent) => {
        if (event.key === "Escape") {
          event.preventDefault();
          setMobileDrawer(null);
          return;
        }
        if (event.key !== "Tab" || !drawerRef.current) return;
        const items = Array.from(
          drawerRef.current.querySelectorAll<HTMLElement>(
            'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
          ),
        ).filter((item) => item.getClientRects().length > 0);
        if (!items.length) return;
        const first = items[0];
        const last = items[items.length - 1];
        if (
          event.shiftKey &&
          (document.activeElement === first ||
            document.activeElement === drawerRef.current)
        ) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      };
      window.addEventListener("keydown", onKeyDown);
      return () => {
        document.body.style.overflow = previousOverflow;
        window.removeEventListener("keydown", onKeyDown);
        if (!mobileDrawer) drawerOpener.current?.focus();
      };
    }
    if (drawerOpener.current?.getClientRects().length)
      drawerOpener.current.focus();
    else transcriptHeading.current?.focus();
    return undefined;
  }, [mobileDrawer]);

  useEffect(() => {
    const closeOnDesktopResize = () => {
      if (window.innerWidth >= 1024) setMobileDrawer(null);
    };
    window.addEventListener("resize", closeOnDesktopResize);
    return () => window.removeEventListener("resize", closeOnDesktopResize);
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
    const clearIdentityState = (notice: string) => {
      identityGeneration.current += 1;
      clearTransient();
      setAssistantText("");
      setSessionStarted(false);
      setActiveSession(null);
      setTranscript([]);
      setTranscriptCursor(null);
      setTranscriptHaveMore(false);
      setTranscriptStatus("");
      setDocuments([]);
      setSelected([]);
      setSessions([]);
      setSessionsCursor(null);
      setSessionsHaveMore(false);
      setHistoryStatus("");
      setHistoryError("");
      setStatusFilter("");
      setAttentionFilter("");
      setDocumentFilter("");
      setDocumentId("");
      setQuery("");
      setPending(false);
      setMessage(notice);
      setUnread(0);
      setMobileDrawer(null);
      followLatest.current = true;
    };
    const expireIdentity = () => {
      bootstrapGeneration.current += 1;
      clearIdentityState("Your sign-in expired. Redirecting to sign in.");
      identityEpoch.current = null;
      setBootstrapReady(false);
      if (!redirecting.current) {
        redirecting.current = true;
        window.location.assign(
          `/login?next=${encodeURIComponent("/console/")}`,
        );
      }
    };
    const forbiddenIdentity = () => {
      bootstrapGeneration.current += 1;
      clearIdentityState(
        "Your access changed. Reload the console after checking your access.",
      );
      identityEpoch.current = null;
      setBootstrapReady(false);
      setBootstrapError("The authenticated context is no longer authorized.");
    };
    const refreshBootstrap = async (hideUntilResolved: boolean) => {
      const requestGeneration = ++bootstrapGeneration.current;
      if (hideUntilResolved) {
        clearIdentityState("Refreshing authorized console context…");
        setBootstrapReady(false);
        setBootstrapError("");
      }
      try {
        const bootstrap = await loadConsoleBootstrap();
        if (requestGeneration !== bootstrapGeneration.current) return;
        let identityChanged = false;
        if (
          identityEpoch.current &&
          identityEpoch.current !== bootstrap.identity_epoch
        ) {
          clearIdentityState("");
          identityChanged = true;
        }
        identityEpoch.current = bootstrap.identity_epoch;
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
      } catch (error) {
        if (requestGeneration !== bootstrapGeneration.current) return;
        if (error instanceof ApiRequestError && error.status === 401) return;
        if (error instanceof ApiRequestError && error.status === 403) return;
        clearIdentityState(
          "The console could not confirm your sign-in context.",
        );
        setBootstrapError(
          "Authenticated console context is unavailable. Retry after the service recovers.",
        );
        setBootstrapReady(false);
      }
    };
    const logoutIdentity = () => {
      bootstrapGeneration.current += 1;
      clearIdentityState("Signed out. Sign in again to open the console.");
      identityEpoch.current = null;
      setBootstrapReady(false);
      if (!redirecting.current) {
        redirecting.current = true;
        window.location.assign(
          `/login?next=${encodeURIComponent("/console/")}`,
        );
      }
    };
    const tenantIdentityChanged = (event: Event) => {
      const requestedTenantId = (event as CustomEvent<{ tenantId?: string }>)
        .detail?.tenantId;
      if (requestedTenantId) {
        pendingTenantTransition.current = true;
        bootstrapGeneration.current += 1;
        clearIdentityState(
          "Authorized workspace changed. Refreshing tenant-scoped console state…",
        );
        setBootstrapReady(false);
        setBootstrapError("");
        return;
      }
      void refreshBootstrap(true);
    };
    window.addEventListener("auth:logout", logoutIdentity);
    window.addEventListener("tenant:changed", tenantIdentityChanged);
    window.addEventListener("auth:expired", expireIdentity);
    window.addEventListener("auth:forbidden", forbiddenIdentity);
    if (!tenantId) {
      setActiveTenantId(null);
      setBootstrapReady(false);
      return () => {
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
    void refreshBootstrap(switchingTenant);
    const interval = window.setInterval(
      () => void refreshBootstrap(false),
      30_000,
    );
    return () => {
      window.clearInterval(interval);
      window.removeEventListener("auth:logout", logoutIdentity);
      window.removeEventListener("tenant:changed", tenantIdentityChanged);
      window.removeEventListener("auth:expired", expireIdentity);
      window.removeEventListener("auth:forbidden", forbiddenIdentity);
    };
  }, [clearTransient, tenantId]);

  useEffect(() => {
    if (followLatest.current) {
      transcriptEnd.current?.scrollIntoView({
        block: "end",
        behavior: reducedMotion ? "auto" : "smooth",
      });
      setUnread(0);
    } else if (assistantText) {
      setUnread((current) => current + 1);
    }
  }, [assistantText, reducedMotion]);

  useEffect(() => {
    if (!bootstrapReady) return;
    const generation = identityGeneration.current;
    let active = true;
    setHistoryError("");
    setHistoryStatus("Loading session history…");
    void listSessions({
      status: statusFilter || undefined,
      attentionRequired:
        attentionFilter === "true"
          ? true
          : attentionFilter === "false"
            ? false
            : undefined,
      documentId: documentFilter || undefined,
    })
      .then((page) => {
        if (!active || generation !== identityGeneration.current) return;
        setSessions(page.sessions);
        setSessionsCursor(page.nextCursor);
        setSessionsHaveMore(page.hasMore);
        setHistoryStatus(
          page.sessions.length
            ? "Session history loaded."
            : "No sessions match these filters.",
        );
      })
      .catch((error: unknown) => {
        if (!active || generation !== identityGeneration.current) return;
        setHistoryStatus("");
        setHistoryError(
          error instanceof ApiRequestError && error.status === 401
            ? "Sign in again to load session history."
            : "Session history is unavailable. Retry when the service is online.",
        );
      });
    return () => {
      active = false;
    };
  }, [attentionFilter, bootstrapReady, documentFilter, statusFilter]);

  const selectedDocuments = documents.filter((document) =>
    selected.includes(document.doc_id),
  );
  const ready = isRunReady(selectedDocuments);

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
      const document = await checkDocumentStatus(requestedId);
      if (generation !== identityGeneration.current) return;
      setDocuments((current) => [...current, document]);
      setSelected((current) => [...current, document.doc_id]);
      setDocumentId("");
      setMessage(`${document.title} added to the authorized scope.`);
    } catch (error) {
      if (generation !== identityGeneration.current) return;
      setMessage(
        error instanceof ApiRequestError && error.status === 401
          ? "Your session has expired. Sign in again before selecting documents."
          : "That document could not be authorized. Check the ID and your access, then try again.",
      );
    } finally {
      if (generation === identityGeneration.current) setPending(false);
    }
  }

  async function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!ready || !query.trim() || pending) return;
    setPending(true);
    setMessage("Confirming scope with the server…");
    setAssistantText("");
    setUnread(0);
    const generation = identityGeneration.current;
    try {
      const preflight = await preflightSession({
        user_query: query.trim(),
        allowed_doc_ids: selectedDocuments.map((document) => document.doc_id),
        primary_doc_id: selectedDocuments[0].doc_id,
      });
      if (generation !== identityGeneration.current) return;
      setSessionStarted(true);
      setMessage("The server accepted this scope. Agent Saul is reviewing.");
      await beginRun(
        preflight.thread_id,
        selectedDocuments.map((document) => document.doc_id),
        query.trim(),
        (delta) => {
          setAssistantText((current) => current + delta);
        },
      );
      setMessage(
        "Run stream ended. The progress rail shows the server reported outcome.",
      );
    } catch (error) {
      if (generation !== identityGeneration.current) return;
      if (error instanceof ApiRequestError && error.status === 401) {
        clearTransient();
        setAssistantText("");
        setSessions([]);
        setTranscript([]);
        setActiveSession(null);
        if (!redirecting.current) {
          redirecting.current = true;
          window.location.assign(
            `/login?next=${encodeURIComponent("/console/")}`,
          );
        }
        return;
      }
      setMessage(
        error instanceof ApiRequestError
          ? `The server could not start this review${error.code ? ` (${error.code})` : ""}. Review the document readiness and try again.`
          : "The review stream ended unexpectedly. Your transcript is not saved in this browser.",
      );
    } finally {
      if (generation === identityGeneration.current) setPending(false);
    }
  }

  async function decide(value: DecisionPayload) {
    const generation = identityGeneration.current;
    setMessage(
      "Sending your decision. The session stays pending until the server resumes it.",
    );
    await resumeRun(value, (delta) =>
      setAssistantText((current) => current + delta),
    );
    if (generation !== identityGeneration.current) return;
    setMessage(
      "The server accepted the decision; waiting for the run outcome.",
    );
  }

  async function resumeDropped() {
    if (!threadId) return;
    const generation = identityGeneration.current;
    flushSync(() => {
      setMessage(
        "Reconnecting to the same session. The server will restore its checkpoint.",
      );
    });
    try {
      await resumeRun(undefined, (delta) =>
        setAssistantText((current) => current + delta),
      );
      if (generation !== identityGeneration.current) return;
    } catch {
      if (generation !== identityGeneration.current) return;
      setMessage(
        `Resume failed${errorCode ? ` (${errorCode})` : ""}. Check your connection before trying again.`,
      );
    }
  }

  function onComposerKeyDown(event: ReactKeyboardEvent<HTMLTextAreaElement>) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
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

  async function openSession(sessionId: string) {
    const generation = identityGeneration.current;
    setActiveSession(sessionId);
    setTranscript([]);
    setTranscriptCursor(null);
    setTranscriptStatus("Loading transcript…");
    try {
      const page = await readTranscript(sessionId);
      if (generation !== identityGeneration.current) return;
      setTranscript(page.rows);
      setTranscriptCursor(page.nextCursor);
      setTranscriptHaveMore(page.hasMore);
      setTranscriptStatus(
        page.rows.length
          ? "Transcript loaded."
          : "This session has no transcript rows.",
      );
    } catch {
      if (generation !== identityGeneration.current) return;
      setTranscriptStatus(
        "Transcript could not be loaded. Check access and try again.",
      );
    }
  }

  async function loadMoreSessions() {
    if (!sessionsCursor) return;
    const generation = identityGeneration.current;
    setHistoryStatus("Loading more sessions…");
    try {
      const page = await listSessions({
        cursor: sessionsCursor,
        status: statusFilter || undefined,
        attentionRequired:
          attentionFilter === "true"
            ? true
            : attentionFilter === "false"
              ? false
              : undefined,
        documentId: documentFilter || undefined,
      });
      if (generation !== identityGeneration.current) return;
      setSessions((current) => [...current, ...page.sessions]);
      setSessionsCursor(page.nextCursor);
      setSessionsHaveMore(page.hasMore);
      setHistoryStatus("More sessions loaded.");
    } catch {
      if (generation !== identityGeneration.current) return;
      setHistoryError(
        "More sessions could not be loaded. Retry when the service is online.",
      );
    }
  }

  async function retryHistory() {
    const generation = identityGeneration.current;
    setHistoryError("");
    setHistoryStatus("Reconnecting to session history…");
    try {
      const page = await listSessions({
        status: statusFilter || undefined,
        attentionRequired:
          attentionFilter === "true"
            ? true
            : attentionFilter === "false"
              ? false
              : undefined,
        documentId: documentFilter || undefined,
      });
      if (generation !== identityGeneration.current) return;
      setSessions(page.sessions);
      setSessionsCursor(page.nextCursor);
      setSessionsHaveMore(page.hasMore);
      setHistoryStatus(
        page.sessions.length
          ? "Session history loaded."
          : "No sessions match these filters.",
      );
    } catch {
      if (generation !== identityGeneration.current) return;
      setHistoryStatus("");
      setHistoryError(
        "Session history is offline. Retry when the service is online.",
      );
    }
  }

  async function loadMoreTranscript() {
    if (!activeSession || !transcriptCursor) return;
    const generation = identityGeneration.current;
    setTranscriptStatus("Loading more transcript rows…");
    try {
      const page = await readTranscript(activeSession, transcriptCursor);
      if (generation !== identityGeneration.current) return;
      setTranscript((current) => [...current, ...page.rows]);
      setTranscriptCursor(page.nextCursor);
      setTranscriptHaveMore(page.hasMore);
      setTranscriptStatus("More transcript rows loaded.");
    } catch {
      if (generation !== identityGeneration.current) return;
      setTranscriptStatus(
        "More transcript rows could not be loaded. Retry when the service is online.",
      );
    }
  }

  return !bootstrapReady ? (
    <main className="grid min-h-screen place-items-center bg-paper px-5 text-ink">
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
            onClick={() => window.location.reload()}
          >
            Retry
          </button>
        )}
      </section>
    </main>
  ) : (
    <main className="min-h-screen bg-paper text-ink">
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
        <nav aria-label="Workspace panels" className="flex gap-2 lg:hidden">
          <button
            ref={drawerOpener}
            type="button"
            aria-haspopup="dialog"
            onClick={() => setMobileDrawer("progress")}
            className="min-h-11 flex-1 rounded-lg border border-line bg-white px-3 text-sm font-semibold"
          >
            Review progress
          </button>
          <button
            type="button"
            aria-haspopup="dialog"
            onClick={(event) => {
              drawerOpener.current = event.currentTarget;
              setMobileDrawer("history");
            }}
            className="min-h-11 flex-1 rounded-lg border border-line bg-white px-3 text-sm font-semibold"
          >
            Session history
          </button>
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
              Choose the records in scope, confirm their ingestion status, then
              ask Agent Saul to prepare a grounded review. Scope is checked
              again by the server when the run starts.
            </p>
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
                Each record is checked through the authenticated document status
                endpoint. Tenant and access decisions stay on the server.
              </p>

              <ul className="mt-5 space-y-2" aria-label="Authorized documents">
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
                        onChange={(event) =>
                          setSelected((current) =>
                            event.target.checked
                              ? [...current, document.doc_id]
                              : current.filter((id) => id !== document.doc_id),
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
                            This record cannot be used until ingestion is ready.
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
              <form onSubmit={start}>
                <label
                  htmlFor="review-question"
                  className="mb-2 block text-sm font-semibold"
                >
                  Review question
                </label>
                <textarea
                  id="review-question"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  onKeyDown={onComposerKeyDown}
                  maxLength={4096}
                  rows={5}
                  placeholder="For example: identify termination rights and notice obligations, with supporting clauses."
                  className="w-full resize-y rounded-xl border-line bg-[#fcfcfa] px-4 py-3 text-sm leading-6 placeholder:text-[#929d9a] focus:border-forest focus:ring-forest"
                />
                <div className="mt-2 flex items-center justify-between text-xs text-muted">
                  <span>
                    Stay specific; press Ctrl+Enter or Meta+Enter to submit.
                  </span>
                  <span>{query.length}/4096</span>
                </div>
                <button
                  type="submit"
                  disabled={!ready || !query.trim() || pending || running}
                  className="mt-5 inline-flex min-h-11 w-full items-center justify-center gap-2 rounded-xl bg-forest px-4 py-3 text-sm font-semibold text-white transition hover:bg-[#1d4b3c] disabled:cursor-not-allowed disabled:bg-[#aab7b0]"
                >
                  {pending ? "Preparing review…" : "Start document review"}
                  <span aria-hidden="true">→</span>
                </button>
                {!ready && (
                  <p className="mt-3 text-xs leading-5 text-amber">
                    Select at least one authorized record that is ready. Records
                    marked “Ingestion in progress” or “Ingestion failed” block a
                    run.
                  </p>
                )}
              </form>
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
            <p
              id="workspace-announcement"
              aria-live="off"
              className="mb-3 min-h-5 text-sm text-muted"
            >
              {message || "Your review output will appear here as it arrives."}
            </p>
            <LiveAnnouncement message={message} />
            {threadId &&
              (progress.status === "running" ||
                progress.status === "starting") && (
                <button
                  type="button"
                  onClick={() => {
                    cancelRun();
                    setMessage(
                      "Output paused in this view. You can resume this session from its checkpoint.",
                    );
                  }}
                  className="mb-3 min-h-10 rounded-lg border border-line px-3 text-sm font-semibold"
                >
                  Cancel run
                </button>
              )}
            {threadId &&
              !running &&
              (progress.status === "cancelled" ||
                (progress.status === "failed" && retryable)) && (
                <button
                  type="button"
                  onClick={() => void resumeDropped()}
                  className="mb-3 min-h-10 rounded-lg border border-line px-3 text-sm font-semibold"
                >
                  Resume this session
                </button>
              )}
            <TerminalRunError
              message={
                progress.status === "failed" && !retryable
                  ? `This run stopped with ${errorCode ?? "a terminal error"}. It will not be retried automatically.`
                  : ""
              }
            />
            <div
              ref={transcriptViewport}
              onScroll={(event) => {
                const element = event.currentTarget;
                followLatest.current =
                  element.scrollHeight -
                    element.scrollTop -
                    element.clientHeight <
                  48;
                if (followLatest.current) setUnread(0);
              }}
              role="region"
              aria-label="Assistant response"
              aria-live="off"
              tabIndex={0}
              className="relative max-h-[34rem] min-h-32 overflow-y-auto rounded-xl bg-[#f8f8f5] p-4 text-sm leading-7 text-ink"
            >
              {assistantText ? (
                <SafeMarkdown content={assistantText} />
              ) : (
                <span className="text-muted">Waiting for a run to begin.</span>
              )}
              <div ref={transcriptEnd} />
            </div>
            {unread > 0 && (
              <button
                type="button"
                onClick={() => {
                  followLatest.current = true;
                  transcriptEnd.current?.scrollIntoView({
                    behavior: reducedMotion ? "auto" : "smooth",
                    block: "end",
                  });
                  setUnread(0);
                }}
                className="mt-2 min-h-10 rounded-lg border border-line px-3 text-sm font-semibold"
              >
                Jump to latest ({unread} new updates)
              </button>
            )}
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
                busy={running}
                onSubmit={decide}
              />
            ))}
          </section>
        </section>

        {mobileDrawer && (
          <button
            type="button"
            tabIndex={-1}
            aria-label="Close workspace panel"
            onClick={() => setMobileDrawer(null)}
            className="workspace-backdrop"
          />
        )}
        <aside
          ref={drawerRef}
          data-drawer={mobileDrawer ?? "closed"}
          role={mobileDrawer ? "dialog" : undefined}
          aria-modal={mobileDrawer ? "true" : undefined}
          aria-labelledby={
            mobileDrawer === "history" ? "history-title" : "progress-title"
          }
          tabIndex={mobileDrawer ? -1 : undefined}
          className="workspace-sidebar lg:sticky lg:top-6 lg:self-start"
        >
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
          <section className="progress-pane rounded-2xl border border-[#284f43] bg-[#203c35] p-5 text-white shadow-panel md:p-6">
            <p className="text-xs font-semibold uppercase tracking-[0.15em] text-[#b8d1c3]">
              Live telemetry
            </p>
            <h2 id="progress-title" className="mt-1 font-display text-xl">
              Review path
            </h2>
            <p
              role="status"
              aria-live="polite"
              className="mt-4 rounded-lg bg-white/10 px-3 py-2 text-sm font-medium"
            >
              {safeStatusLabel(progress.status)}
            </p>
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
                  Current step
                </p>
                <p className="mt-1 text-sm font-semibold">
                  {humanizeNode(progress.activeNode)}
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
                {progress.completedSteps.length > 0 ? (
                  <ol className="mt-2 space-y-2">
                    {progress.completedSteps.map((step) => (
                      <li
                        key={step}
                        className="flex items-center gap-2 text-sm"
                      >
                        <span aria-hidden="true" className="text-[#b8d1c3]">
                          ✓
                        </span>
                        {humanizeNode(step)}
                      </li>
                    ))}
                  </ol>
                ) : (
                  <p className="mt-1 text-sm text-white/65">
                    No completed steps yet
                  </p>
                )}
              </div>
            </div>
            {progress.activities.length > 0 && (
              <div className="mt-5 rounded-lg border border-white/15 px-3 py-3">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-[#b8d1c3]">
                  Current activity
                </p>
                <p className="mt-1 text-sm">
                  {progress.activities.map(humanizeNode).join(", ")}
                </p>
              </div>
            )}
            <p className="mt-6 border-t border-white/15 pt-4 text-xs leading-5 text-white/65">
              Progress comes from server step and activity events, so silent
              analysis remains visible.
            </p>
          </section>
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
              Session history
            </p>
            <h2 id="history-title" className="mt-1 font-display text-lg">
              Your recent reviews
            </h2>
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
                Reviewer attention
                <select
                  value={attentionFilter}
                  onChange={(event) => setAttentionFilter(event.target.value)}
                  className="mt-1 w-full rounded-lg border-line text-sm text-ink focus:border-forest focus:ring-forest"
                >
                  <option value="">Any</option>
                  <option value="true">Required</option>
                  <option value="false">Not required</option>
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
                    aria-current={
                      activeSession === session.sessionId ? "true" : undefined
                    }
                    onClick={() => void openSession(session.sessionId)}
                    className={`w-full rounded-xl border p-3 text-left focus:outline-none focus:ring-2 focus:ring-forest ${activeSession === session.sessionId ? "border-forest bg-mint/50" : "border-line hover:bg-[#fbfaf7]"}`}
                  >
                    <span className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-[11px] text-muted">
                        {session.sessionId}
                      </span>
                      <span className="shrink-0 text-[11px] font-semibold text-ink">
                        {session.attentionRequired
                          ? "● Needs review"
                          : `• ${session.status}`}
                      </span>
                    </span>
                    <span className="mt-1 block text-[11px] text-muted">
                      Updated{" "}
                      {session.updatedAt
                        ? new Date(session.updatedAt).toLocaleString()
                        : "time unavailable"}
                      {session.interruptReason
                        ? ` · ${session.interruptReason.replaceAll("_", " ")}`
                        : ""}
                    </span>
                  </button>
                </li>
              ))}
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
            {historyError && (
              <button
                type="button"
                onClick={() => void retryHistory()}
                className="mt-2 min-h-10 w-full rounded-lg border border-line text-sm font-semibold"
              >
                Retry history
              </button>
            )}
            {activeSession && (
              <div className="mt-4 border-t border-line pt-4">
                <h3 className="font-display text-base">Selected transcript</h3>
                <p
                  role="status"
                  aria-live="polite"
                  className="mt-1 text-xs text-muted"
                >
                  {transcriptStatus}
                </p>
                <ol className="mt-3 max-h-80 space-y-2 overflow-y-auto">
                  {transcript.map((row) => (
                    <li
                      key={row.row_id}
                      className="rounded-lg bg-[#f8f8f5] p-3"
                    >
                      <p className="text-[11px] font-semibold uppercase text-muted">
                        {row.redacted ? "Erased turn" : row.role}
                      </p>
                      <p className="mt-1 whitespace-pre-wrap break-words text-xs leading-5 text-ink">
                        {row.redacted ? (
                          "This content was erased."
                        ) : (
                          <SafeMarkdown
                            content={(row.content ?? "").slice(0, 20_000)}
                          />
                        )}
                      </p>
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
        </aside>
      </div>
    </main>
  );
}
