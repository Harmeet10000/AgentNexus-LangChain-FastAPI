import * as Effect from "effect/Effect";
import * as Fiber from "effect/Fiber";
import { useCallback, useEffect, useRef, useState } from "react";
import { Button } from "../../../components/ui/button";
import { Field, Input } from "../../../components/ui/form";
import { Page, Panel } from "../../../components/common/Page";
import { OperationFeedback } from "../../../components/common/OperationFeedback";
import { ResultView } from "../../../components/common/ResultView";
import { json } from "../../../lib/http/outcome";
import {
  useDecodedOperation,
  type OperationState,
} from "../../../hooks/useOperation";
import {
  chunkSearchPath,
  chunksPath,
  crawlJobSchema,
  crawlPageListSchema,
  crawlChunkListSchema,
  crawlChunkSearchSchema,
  webSearchSchema,
  rateLimitSchema,
  crawlBody,
  crawlStatusLabel,
  crawlerRoot,
  cursorNumber,
  displayDate,
  emptyCrawlDraft,
  isTerminalCrawl,
  jobPath,
  pagesPath,
  rateLimitPath,
  snippet,
  webSearchPath,
  type CrawlDraft,
  type CrawlJob,
  type CrawlPageList,
  type CrawlChunkList,
  type CrawlChunkSearch,
  type WebSearch,
  type RateLimit,
} from "../api/contracts";

const POLL_MS = 2500;
const MAX_POLL_ERRORS = 3;
const WATCH_BUDGET_MS = 120_000;

function retryAfterMs(value: string | undefined): number | null {
  if (!value) return null;
  const seconds = Number(value);
  if (Number.isFinite(seconds) && seconds >= 0) return seconds * 1000;
  const date = Date.parse(value);
  return Number.isNaN(date) ? null : Math.max(0, date - Date.now());
}

type CrawlWatch =
  | { kind: "idle" }
  | { kind: "watching"; id: string; deadline: number }
  | { kind: "paused"; id: string; reason: "manual" | "budget" | "unavailable" }
  | { kind: "complete"; id: string };

function startWatch(id: string): CrawlWatch {
  return { kind: "watching", id, deadline: Date.now() + WATCH_BUDGET_MS };
}

function ConfirmedButton({
  action,
  target,
  consequence,
  disabled,
  destructive,
  onConfirm,
}: {
  action: string;
  target: string;
  consequence: string;
  disabled: boolean;
  destructive?: boolean;
  onConfirm: () => void;
}) {
  const [open, setOpen] = useState(false);
  useEffect(() => setOpen(false), [target]);
  if (!open) {
    return (
      <Button
        type="button"
        variant={destructive ? "destructive" : "outline"}
        size="sm"
        disabled={disabled}
        onClick={() => setOpen(true)}
      >
        {action}
      </Button>
    );
  }
  return (
    <span className="ws-inline" role="group" aria-label={`Confirm ${action}`}>
      <span className="ws-notice">
        Confirm {action} for {target} — {consequence}
      </span>
      <Button
        type="button"
        variant={destructive ? "destructive" : "default"}
        size="sm"
        disabled={disabled}
        onClick={() => {
          setOpen(false);
          onConfirm();
        }}
      >
        Confirm
      </Button>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        onClick={() => setOpen(false)}
      >
        Keep
      </Button>
    </span>
  );
}

function JobSummary({ job }: { job: CrawlJob }) {
  return (
    <div className="ws-result" aria-live="polite">
      <dl className="ws-details">
        <div>
          <dt>Status</dt>
          <dd>{crawlStatusLabel(job.status)}</dd>
        </div>
        <div>
          <dt>Pages</dt>
          <dd>
            {job.total_pages} total · {job.successful_pages} succeeded ·{" "}
            {job.failed_pages} failed
          </dd>
        </div>
        <div>
          <dt>Created</dt>
          <dd>{displayDate(job.created_at)}</dd>
        </div>
        <div>
          <dt>Started</dt>
          <dd>{displayDate(job.started_at)}</dd>
        </div>
        <div>
          <dt>Completed</dt>
          <dd>{displayDate(job.completed_at)}</dd>
        </div>
        <div>
          <dt>Truncated</dt>
          <dd>{job.content_truncated ? "Yes" : "No"}</dd>
        </div>
        {job.error_message && (
          <div>
            <dt>Error</dt>
            <dd>{job.error_message}</dd>
          </div>
        )}
      </dl>
    </div>
  );
}

function JobResult({ state }: { state: OperationState<CrawlJob> }) {
  const job = state.kind === "success" ? state.data : null;
  return (
    <>
      <OperationFeedback state={state} label="Loading crawl status" lines={4} />
      {job && <JobSummary job={job} />}
    </>
  );
}

function PageRows({ list }: { list: CrawlPageList }) {
  if (!list.items.length)
    return <p className="ws-notice">No pages are available for this cursor.</p>;
  return (
    <ul className="ws-values ws-motion-enter">
      {list.items.map((page, index) => (
        <li key={page.page_id ?? `${page.url}:${index}`}>
          <strong>{page.title || "Untitled page"}</strong> —{" "}
          {page.success ? "succeeded" : "failed"}
          {" · "}
          {page.word_count ?? 0} words
          {page.error_message ? ` · ${page.error_message}` : ""}
          <br />
          <span>{page.url}</span>
        </li>
      ))}
    </ul>
  );
}

function ChunkRows({ list }: { list: CrawlChunkList }) {
  if (!list.items.length)
    return (
      <p className="ws-notice">No chunks are available for this cursor.</p>
    );
  return (
    <ul className="ws-values ws-motion-enter">
      {list.items.map((item) => (
        <li key={`${item.page_id}:${item.chunk.index}`}>
          <strong>{item.chunk.headers || `Chunk ${item.chunk.index}`}</strong> —{" "}
          {item.page_url}
          <br />
          <span>{snippet(item.chunk.text)}</span>
        </li>
      ))}
    </ul>
  );
}

function ChunkSearchRows({ result }: { result: CrawlChunkSearch }) {
  if (!result.items.length)
    return <p className="ws-notice">No chunks matched this query.</p>;
  return (
    <ul className="ws-values ws-motion-enter">
      {result.items.map((item) => (
        <li key={`${item.page_id}:${item.chunk.index}`}>
          <strong>{item.page_url}</strong> — chunk {item.chunk.index}
          <br />
          <span>{snippet(item.chunk.text)}</span>
        </li>
      ))}
    </ul>
  );
}

function WebSearchRows({ state }: { state: OperationState<WebSearch> }) {
  const result = state.kind === "success" ? state.data : null;
  if (!result)
    return (
      <OperationFeedback
        state={state}
        label="Loading web search results"
        lines={4}
      />
    );
  return (
    <div aria-live="polite">
      <p className="ws-notice">
        {result.total_results} result(s) for “{result.query}”
      </p>
      {result.answer && <p className="ws-notice">{result.answer}</p>}
      {!result.results.length ? (
        <p className="ws-notice">No results.</p>
      ) : (
        <ul className="ws-values ws-motion-enter">
          {result.results.map((item, index) => (
            <li key={`${item.url}:${index}`}>
              <strong>{item.title}</strong> — score {item.score.toFixed(2)}
              <br />
              <span>{snippet(item.content)}</span>
              <br />
              <span>{item.url}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function RateLimitResult({ state }: { state: OperationState<RateLimit> }) {
  const info = state.kind === "success" ? state.data : null;
  if (!info)
    return (
      <OperationFeedback
        state={state}
        label="Checking crawler quota"
        lines={2}
      />
    );
  return (
    <p className="ws-notice" aria-live="polite">
      {info.remaining_minute} request(s) left this minute ·{" "}
      {info.remaining_hour} left this hour
    </p>
  );
}

export default function Crawler({
  initialCrawlId,
}: { initialCrawlId?: string } = {}) {
  const crawlId = initialCrawlId?.trim() ?? "";
  return <CrawlerWorkspace key={crawlId} initialCrawlId={crawlId} />;
}

function CrawlerWorkspace({ initialCrawlId }: { initialCrawlId: string }) {
  const create = useDecodedOperation<CrawlJob>();
  const status = useDecodedOperation<CrawlJob>();
  const cancel = useDecodedOperation<CrawlJob>();
  const pages = useDecodedOperation<CrawlPageList>();
  const chunks = useDecodedOperation<CrawlChunkList>();
  const chunkSearch = useDecodedOperation<CrawlChunkSearch>();
  const webSearch = useDecodedOperation<WebSearch>();
  const rateLimit = useDecodedOperation<RateLimit>();

  const [draft, setDraft] = useState<CrawlDraft>(emptyCrawlDraft);
  const [manualId, setManualId] = useState(initialCrawlId);
  const [watchState, setWatchState] = useState<CrawlWatch>(() =>
    initialCrawlId ? startWatch(initialCrawlId) : { kind: "idle" },
  );
  const activeId = watchState.kind === "idle" ? null : watchState.id;
  const [pageCursor, setPageCursor] = useState("0");
  const [chunkCursor, setChunkCursor] = useState("0");
  const [searchQuery, setSearchQuery] = useState("");
  const [webQuery, setWebQuery] = useState("");
  const pollErrors = useRef(0);
  const createAttempt = useRef<{
    key: string;
    body: Record<string, unknown>;
    uncertain: boolean;
  } | null>(null);

  const setField = useCallback(
    <K extends keyof CrawlDraft>(key: K, value: CrawlDraft[K]) => {
      setDraft((current) => ({ ...current, [key]: value }));
    },
    [],
  );

  const observe = useCallback(
    (id: string, signal?: AbortSignal) =>
      status.runDecoded(jobPath(id), crawlJobSchema, {
        ...(signal ? { signal } : {}),
      }),
    [status.runDecoded],
  );

  useEffect(() => {
    const clear = () => {
      setWatchState({ kind: "idle" });
      setManualId("");
      pollErrors.current = 0;
    };
    const onIdentity = () => clear();
    window.addEventListener("workspace:identity-changed", onIdentity);
    return () =>
      window.removeEventListener("workspace:identity-changed", onIdentity);
  }, []);

  useEffect(() => {
    pages.reset();
    chunks.reset();
    chunkSearch.reset();
    status.reset();
    cancel.reset();
  }, [
    activeId,
    pages.reset,
    chunks.reset,
    chunkSearch.reset,
    status.reset,
    cancel.reset,
  ]);

  useEffect(() => {
    if (watchState.kind !== "watching") return;
    pollErrors.current = 0;
    void observe(watchState.id);
  }, [watchState, observe]);

  useEffect(() => {
    if (watchState.kind !== "watching") return;
    if (status.state.kind === "pending" || status.state.kind === "idle") return;
    function finish(next: CrawlWatch) {
      setWatchState((current) => (current === watchState ? next : current));
    }
    let delay = POLL_MS;
    if (status.state.kind === "success") {
      const job = status.state.data;
      if (job.crawl_id !== watchState.id) {
        finish({ kind: "paused", id: watchState.id, reason: "unavailable" });
        return;
      }
      if (isTerminalCrawl(job.status)) {
        finish({ kind: "complete", id: watchState.id });
        return;
      }
      pollErrors.current = 0;
    } else {
      if (status.state.error.kind === "cancelled") return;
      if (status.state.error.kind === "protocol") {
        finish({ kind: "paused", id: watchState.id, reason: "unavailable" });
        return;
      }
      const retries = ++pollErrors.current;
      if (retries > MAX_POLL_ERRORS) {
        finish({ kind: "paused", id: watchState.id, reason: "unavailable" });
        return;
      }
      delay = retryAfterMs(status.state.error.retryAfter) ?? POLL_MS * retries;
    }
    const budget = watchState.deadline - Date.now();
    if (budget <= 0 || delay >= budget) {
      finish({ kind: "paused", id: watchState.id, reason: "budget" });
      return;
    }
    const controller = new AbortController();
    const poll = Effect.runFork(
      Effect.andThen(
        Effect.sleep(delay),
        Effect.promise(async () => {
          if (!controller.signal.aborted)
            await observe(watchState.id, controller.signal);
        }),
      ),
    );
    return () => {
      controller.abort();
      Effect.runFork(Fiber.interrupt(poll));
    };
  }, [watchState, status.state, observe]);

  async function startCrawl() {
    const attempt = createAttempt.current ?? {
      key: crypto.randomUUID(),
      body: crawlBody(draft),
      uncertain: false,
    };
    createAttempt.current = attempt;
    const outcome = await create.runDecoded(
      `${crawlerRoot}/crawl`,
      crawlJobSchema,
      {
        ...json("POST", attempt.body),
        headers: { "Idempotency-Key": attempt.key },
      },
    );
    if (outcome.kind !== "success") {
      if (outcome.error.kind === "ambiguous") attempt.uncertain = true;
      if (!attempt.uncertain) createAttempt.current = null;
      return;
    }
    createAttempt.current = null;
    const job = outcome.data;
    status.reset();
    pages.reset();
    chunks.reset();
    chunkSearch.reset();
    setManualId("");
    setPageCursor("0");
    setChunkCursor("0");
    setWatchState(startWatch(job.crawl_id));
  }

  async function requestCancel() {
    if (!activeId) return;
    const outcome = await cancel.runDecoded(
      `${jobPath(activeId)}/cancel`,
      crawlJobSchema,
      json("POST"),
    );
    if (outcome.kind === "failure" && outcome.error.kind === "cancelled")
      return;
    void observe(activeId);
  }

  function watch(id: string) {
    const trimmed = id.trim();
    if (!trimmed) return;
    status.reset();
    pages.reset();
    chunks.reset();
    chunkSearch.reset();
    setPageCursor("0");
    setChunkCursor("0");
    setWatchState(startWatch(trimmed));
  }

  const watching = activeId !== null;
  const observed =
    status.state.kind === "success" && status.state.data.crawl_id === activeId
      ? status.state.data
      : null;
  const activeStatusState: OperationState<CrawlJob> =
    status.state.kind === "success" && status.state.data.crawl_id !== activeId
      ? { kind: "idle" }
      : status.state;
  const activePageState: OperationState<CrawlPageList> =
    pages.state.kind === "success" && pages.state.data.crawl_id !== activeId
      ? { kind: "idle" }
      : pages.state;
  const activeChunkState: OperationState<CrawlChunkList> =
    chunks.state.kind === "success" && chunks.state.data.crawl_id !== activeId
      ? { kind: "idle" }
      : chunks.state;
  const activeChunkSearchState: OperationState<CrawlChunkSearch> =
    chunkSearch.state.kind === "success" &&
    chunkSearch.state.data.crawl_id !== activeId
      ? { kind: "idle" }
      : chunkSearch.state;
  const terminal = observed?.crawl_id === activeId ? observed : null;
  const stopped = terminal !== null && isTerminalCrawl(terminal.status);
  const terminalStatus = terminal?.status;

  useEffect(() => {
    if (!activeId || !terminalStatus) return;
    if (!terminalStatus || !isTerminalCrawl(terminalStatus)) return;
    if (pages.state.kind === "idle")
      void pages.runDecoded(pagesPath(activeId, 0, 10), crawlPageListSchema);
    if (chunks.state.kind === "idle")
      void chunks.runDecoded(chunksPath(activeId, 0, 20), crawlChunkListSchema);
  }, [
    activeId,
    terminalStatus,
    pages.state.kind,
    chunks.state.kind,
    pages.runDecoded,
    chunks.runDecoded,
  ]);

  return (
    <Page
      title="Crawler"
      description="Collect pages from a site, follow progress, and search the collected content."
    >
      <Panel
        title="Start a crawl"
        description="Submit a URL to start collecting pages in the background."
      >
        <Field label="URL">
          <Input
            value={draft.url}
            onChange={(event) => setField("url", event.target.value)}
            placeholder="https://example.com/article"
          />
        </Field>
        <Field label="Output mode">
          <select
            value={draft.mode}
            onChange={(event) =>
              setField("mode", event.target.value as CrawlDraft["mode"])
            }
          >
            <option value="markdown">Markdown</option>
            <option value="html">HTML</option>
          </select>
        </Field>
        <Field label="Max depth">
          <Input
            type="number"
            min={1}
            max={5}
            value={draft.maxDepth}
            onChange={(event) =>
              setField(
                "maxDepth",
                Math.min(5, Math.max(1, Number(event.target.value) || 1)),
              )
            }
          />
        </Field>
        <Field label="Max pages">
          <Input
            type="number"
            min={1}
            max={50}
            value={draft.maxPages}
            onChange={(event) =>
              setField(
                "maxPages",
                Math.min(50, Math.max(1, Number(event.target.value) || 1)),
              )
            }
          />
        </Field>
        <Field label="Use proxy (routed through the crawler egress boundary)">
          <Input
            type="checkbox"
            checked={draft.useProxy}
            onChange={(event) => setField("useProxy", event.target.checked)}
          />
        </Field>
        <Field label="Bypass cache">
          <Input
            type="checkbox"
            checked={draft.bypassCache}
            onChange={(event) => setField("bypassCache", event.target.checked)}
          />
        </Field>
        <Field label="Generate summary">
          <Input
            type="checkbox"
            checked={draft.summary}
            onChange={(event) => setField("summary", event.target.checked)}
          />
        </Field>
        <Field label="Include chunks">
          <Input
            type="checkbox"
            checked={draft.includeChunks}
            onChange={(event) =>
              setField("includeChunks", event.target.checked)
            }
          />
        </Field>
        <Button
          type="button"
          disabled={
            create.state.kind === "pending" ||
            (!createAttempt.current && draft.url.trim().length === 0)
          }
          onClick={() => void startCrawl()}
        >
          {createAttempt.current
            ? "Reconcile same crawl request"
            : "Start crawl"}
        </Button>
        {createAttempt.current && create.state.kind === "failure" && (
          <p className="ws-notice ws-notice-error" role="alert">
            The create result is unknown. Reconcile by resubmitting this exact
            request with its original idempotency key; edits to the draft do not
            change the pending request.
          </p>
        )}
        <ResultView state={create.state} />
      </Panel>

      <Panel
        title="Crawl status"
        description="Status updates automatically for up to two minutes. You can check again at any time."
      >
        <Field label="Crawl id">
          <Input
            value={manualId}
            onChange={(event) => setManualId(event.target.value)}
            placeholder="Paste a crawl id"
          />
        </Field>
        <span className="ws-inline">
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={!manualId.trim()}
            onClick={() => watch(manualId)}
          >
            Watch
          </Button>
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={!watching || status.state.kind === "pending"}
            onClick={() => {
              if (activeId) void observe(activeId);
            }}
          >
            Refresh now
          </Button>
          <Button
            type="button"
            size="sm"
            variant="ghost"
            disabled={watchState.kind !== "watching"}
            onClick={() => {
              if (watchState.kind === "watching") {
                setWatchState({
                  kind: "paused",
                  id: watchState.id,
                  reason: "manual",
                });
              }
            }}
          >
            Stop watching
          </Button>
          {watchState.kind === "watching" && (
            <span className="ws-notice" role="status">
              Watching {watchState.id}
            </span>
          )}
          {watchState.kind === "paused" && (
            <span className="ws-notice" role="status">
              {
                {
                  manual: "Watching paused.",
                  budget: "Automatic updates paused after two minutes.",
                  unavailable:
                    "Automatic updates paused. Status could not be confirmed.",
                }[watchState.reason]
              }
            </span>
          )}
          {watchState.kind === "paused" && (
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => setWatchState(startWatch(watchState.id))}
            >
              Resume watching
            </Button>
          )}
        </span>
        <JobResult state={activeStatusState} />
        {watching && (
          <ConfirmedButton
            action="Cancel crawl"
            target={activeId ?? ""}
            consequence="a cancel request may race with completion; the authoritative status is re-read afterwards"
            disabled={cancel.state.kind === "pending" || stopped}
            destructive
            onConfirm={() => void requestCancel()}
          />
        )}
        <ResultView state={cancel.state} />
      </Panel>

      <Panel
        title="Pages"
        description="Paginated, authorized page results — available only after the worker persists a result."
      >
        <Field label="Cursor">
          <Input
            value={pageCursor}
            onChange={(event) => setPageCursor(event.target.value)}
            inputMode="numeric"
          />
        </Field>
        <Button
          type="button"
          size="sm"
          disabled={!watching || pages.state.kind === "pending"}
          onClick={() => {
            if (activeId)
              void pages.runDecoded(
                pagesPath(activeId, cursorNumber(pageCursor), 10),
                crawlPageListSchema,
              );
          }}
        >
          Load pages
        </Button>
        {activePageState.kind === "success" ? (
          <>
            <PageRows list={activePageState.data} />
            {activePageState.data.next_cursor && (
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => {
                  const cursor = cursorNumber(activePageState.data.next_cursor);
                  setPageCursor(String(cursor));
                  if (activeId)
                    void pages.runDecoded(
                      pagesPath(activeId, cursor, 10),
                      crawlPageListSchema,
                    );
                }}
              >
                Next pages
              </Button>
            )}
          </>
        ) : (
          <OperationFeedback
            state={activePageState}
            label="Loading crawl pages"
            lines={4}
          />
        )}
      </Panel>

      <Panel
        title="Chunks"
        description="Bounded chunks across a completed crawl, joined to their page."
      >
        <Field label="Cursor">
          <Input
            value={chunkCursor}
            onChange={(event) => setChunkCursor(event.target.value)}
            inputMode="numeric"
          />
        </Field>
        <Button
          type="button"
          size="sm"
          disabled={!watching || chunks.state.kind === "pending"}
          onClick={() => {
            if (activeId)
              void chunks.runDecoded(
                chunksPath(activeId, cursorNumber(chunkCursor), 20),
                crawlChunkListSchema,
              );
          }}
        >
          Load chunks
        </Button>
        {activeChunkState.kind === "success" && (
          <>
            <ChunkRows list={activeChunkState.data} />
            {activeChunkState.data.next_cursor && (
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => {
                  const cursor = cursorNumber(
                    activeChunkState.data.next_cursor,
                  );
                  setChunkCursor(String(cursor));
                  if (activeId)
                    void chunks.runDecoded(
                      chunksPath(activeId, cursor, 20),
                      crawlChunkListSchema,
                    );
                }}
              >
                Next chunks
              </Button>
            )}
          </>
        )}
        {activeChunkState.kind !== "success" && (
          <OperationFeedback
            state={activeChunkState}
            label="Loading crawl chunks"
            lines={4}
          />
        )}
      </Panel>

      <Panel
        title="Search chunks"
        description="Text search over the chunks persisted for the watched crawl."
      >
        <Field label="Query">
          <Input
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder="Terms to find"
          />
        </Field>
        <Button
          type="button"
          size="sm"
          disabled={
            !watching ||
            !searchQuery.trim() ||
            chunkSearch.state.kind === "pending"
          }
          onClick={() => {
            if (activeId)
              void chunkSearch.runDecoded(
                chunkSearchPath(activeId, searchQuery.trim(), 20),
                crawlChunkSearchSchema,
              );
          }}
        >
          Search chunks
        </Button>
        {activeChunkSearchState.kind === "success" && (
          <ChunkSearchRows result={activeChunkSearchState.data} />
        )}
        {activeChunkSearchState.kind !== "success" && (
          <OperationFeedback
            state={activeChunkSearchState}
            label="Searching crawl chunks"
            lines={3}
          />
        )}
      </Panel>

      <Panel
        title="Web search"
        description="Search capability exposed by the crawler feature, separate from crawl jobs."
      >
        <Field label="Query">
          <Input
            value={webQuery}
            onChange={(event) => setWebQuery(event.target.value)}
            placeholder="Search the web"
          />
        </Field>
        <Button
          type="button"
          size="sm"
          disabled={!webQuery.trim() || webSearch.state.kind === "pending"}
          onClick={() =>
            void webSearch.runDecoded(
              webSearchPath(webQuery.trim(), 10, true),
              webSearchSchema,
            )
          }
        >
          Search web
        </Button>
        <WebSearchRows state={webSearch.state} />
      </Panel>

      <Panel
        title="Crawler quota"
        description="Current remaining crawl allowance for the authenticated identity."
      >
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={rateLimit.state.kind === "pending"}
          onClick={() =>
            void rateLimit.runDecoded(rateLimitPath, rateLimitSchema)
          }
        >
          Refresh quota
        </Button>
        <RateLimitResult state={rateLimit.state} />
      </Panel>
    </Page>
  );
}
