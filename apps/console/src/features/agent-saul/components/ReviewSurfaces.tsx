import { useEffect, useRef, useState } from "react";
import { Button } from "../../../components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "../../../components/ui/dialog";
import {
  readSessionEvidence,
  readSessionReport,
  type EvidenceRead,
  type FinalReportRead,
} from "../api/agentApi";
import type { OpenInterrupt } from "../api/agentApi";

export function ActiveReviewCard({
  document,
  documentScopeCount,
  stage,
}: {
  document: { id: string; title: string; status: string } | null;
  documentScopeCount: number | null;
  stage: string;
}) {
  return (
    <section
      className="mt-4 rounded-2xl border border-line bg-white p-4 shadow-panel"
      aria-labelledby="active-review-title"
    >
      <p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted">
        Authorized review
      </p>
      <h2 id="active-review-title" className="mt-1 font-display text-lg">
        Current document and stage
      </h2>
      {document ? (
        <dl className="mt-3 grid gap-2 text-sm">
          <div>
            <dt className="text-xs font-medium text-muted">Primary document</dt>
            <dd className="mt-0.5 font-medium">{document.title}</dd>
            <dd className="break-all font-mono text-[11px] text-muted">
              {document.id}
            </dd>
          </div>
          <div>
            <dt className="text-xs font-medium text-muted">Readiness</dt>
            <dd className="mt-0.5">{document.status}</dd>
          </div>
        </dl>
      ) : (
        <p className="mt-3 text-sm leading-6 text-muted">
          The authorized session summary confirms a scope of{" "}
          {documentScopeCount === null
            ? "an unknown number of documents"
            : `${documentScopeCount} document${documentScopeCount === 1 ? "" : "s"}`}
          , but does not identify a primary document. That detail is unavailable
          for this restored session.
        </p>
      )}
      <p className="mt-3 rounded-lg bg-[#f8f8f5] px-3 py-2 text-sm">
        <span className="font-semibold">Current stage: </span>
        {stage}
      </p>
    </section>
  );
}

export function EvidencePanel({
  interrupts,
  sessionId,
  identityKey,
  tenantId,
}: {
  interrupts: readonly OpenInterrupt[];
  sessionId: string | null;
  identityKey: string | null;
  tenantId: string | null;
}) {
  const [citation, setCitation] = useState<{
    interruptId: string;
    findingId: string;
    evidenceId: string;
    sessionId: string;
    identityKey: string;
    tenantId: string;
  } | null>(null);
  const [readState, setReadState] = useState<
    | { kind: "idle" }
    | { kind: "loading" }
    | { kind: "loaded"; value: EvidenceRead }
    | { kind: "failed"; retryable: boolean }
  >({ kind: "idle" });
  const controller = useRef<AbortController | null>(null);
  const generation = useRef(0);
  const opener = useRef<HTMLButtonElement | null>(null);
  const scrollPosition = useRef<{ x: number; y: number } | null>(null);
  const pendingScrollRestore = useRef<{ x: number; y: number } | null>(null);
  const restoreFocusAfterClose = useRef(true);

  const reviewInterrupts = interrupts.filter(
    (interrupt) =>
      interrupt.metadata.decisionContext?.type === "human_review_required",
  );

  function closeCitation(restoreFocus = true) {
    restoreFocusAfterClose.current = restoreFocus;
    const closeGeneration = ++generation.current;
    const focusTarget = restoreFocus ? opener.current : null;
    controller.current?.abort();
    controller.current = null;
    setCitation(null);
    setReadState({ kind: "idle" });
    const previousPosition = scrollPosition.current;
    scrollPosition.current = null;
    pendingScrollRestore.current = previousPosition;
    if (focusTarget) {
      window.setTimeout(() => {
        if (generation.current === closeGeneration && focusTarget.isConnected)
          focusTarget.focus({ preventScroll: true });
      }, 50);
    }
    if (previousPosition)
      window.scrollTo(previousPosition.x, previousPosition.y);
  }

  async function loadCitation(target: {
    interruptId: string;
    findingId: string;
    evidenceId: string;
  }) {
    if (!sessionId || !identityKey || !tenantId) return;
    const interrupt = interrupts.find((item) => item.id === target.interruptId);
    const context = interrupt?.metadata.decisionContext;
    const finding =
      context?.type === "human_review_required"
        ? context.findings.find((item) => item.findingId === target.findingId)
        : undefined;
    if (
      !finding?.evidenceHandles.some(
        (handle) => handle.evidenceId === target.evidenceId,
      )
    )
      return;

    controller.current?.abort();
    const requestController = new AbortController();
    controller.current = requestController;
    const requestGeneration = ++generation.current;
    setCitation({ ...target, sessionId, identityKey, tenantId });
    setReadState({ kind: "loading" });
    try {
      const outcome = await readSessionEvidence(
        sessionId,
        target.evidenceId,
        requestController.signal,
      );
      if (
        requestGeneration !== generation.current ||
        requestController.signal.aborted
      )
        return;
      if (outcome.kind === "failure") {
        setReadState({
          kind: "failed",
          retryable:
            outcome.error.kind === "transport" ||
            outcome.error.kind === "cancelled" ||
            (outcome.error.status !== undefined && outcome.error.status >= 500),
        });
        return;
      }
      const value = outcome.data;
      if (value.items.some((item) => item.evidenceId !== target.evidenceId)) {
        setReadState({ kind: "failed", retryable: false });
        return;
      }
      setReadState({ kind: "loaded", value });
    } finally {
      if (controller.current === requestController) controller.current = null;
    }
  }

  function openCitation(
    target: { interruptId: string; findingId: string; evidenceId: string },
    button: HTMLButtonElement,
  ) {
    if (!sessionId || !identityKey || !tenantId) return;
    opener.current = button;
    if (!scrollPosition.current)
      scrollPosition.current = { x: window.scrollX, y: window.scrollY };
    void loadCitation(target);
  }

  useEffect(() => {
    if (!citation) return;
    const currentInterrupt = interrupts.find(
      (item) => item.id === citation.interruptId,
    );
    const context = currentInterrupt?.metadata.decisionContext;
    const currentFinding =
      context?.type === "human_review_required"
        ? context.findings.find((item) => item.findingId === citation.findingId)
        : undefined;
    if (
      !sessionId ||
      citation.sessionId !== sessionId ||
      !identityKey ||
      citation.identityKey !== identityKey ||
      !tenantId ||
      citation.tenantId !== tenantId ||
      !currentFinding?.evidenceHandles.some(
        (handle) => handle.evidenceId === citation.evidenceId,
      )
    )
      closeCitation(false);
  }, [citation, identityKey, interrupts, sessionId, tenantId]);

  useEffect(
    () => () => {
      generation.current += 1;
      controller.current?.abort();
    },
    [],
  );

  if (reviewInterrupts.length === 0) return null;

  const selectedFinding = citation
    ? reviewInterrupts
        .flatMap((interrupt) => {
          const context = interrupt.metadata.decisionContext;
          return context?.type === "human_review_required"
            ? context.findings.map((finding) => ({ interrupt, finding }))
            : [];
        })
        .find(
          ({ interrupt, finding }) =>
            interrupt.id === citation.interruptId &&
            finding.findingId === citation.findingId,
        )?.finding
    : undefined;

  const citationScopeCurrent = Boolean(
    citation &&
    selectedFinding?.evidenceHandles.some(
      (handle) => handle.evidenceId === citation.evidenceId,
    ) &&
    citation.sessionId === sessionId &&
    citation.identityKey === identityKey &&
    citation.tenantId === tenantId,
  );
  const drawer =
    citation && citationScopeCurrent ? (
      <Dialog
        open
        onOpenChange={(open) => {
          if (!open) closeCitation();
        }}
      >
        <DialogContent
          aria-describedby="evidence-drawer-description"
          className="inset-y-0 left-auto right-0 flex h-dvh max-h-dvh w-full max-w-xl translate-x-0 translate-y-0 flex-col overflow-y-auto rounded-none border-y-0 border-r-0 p-5 sm:p-7"
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            if (restoreFocusAfterClose.current) {
              opener.current?.focus({ preventScroll: true });
            }
            const previousPosition = pendingScrollRestore.current;
            pendingScrollRestore.current = null;
            if (previousPosition) {
              requestAnimationFrame(() =>
                window.scrollTo(previousPosition.x, previousPosition.y),
              );
            }
          }}
        >
          <div className="flex items-start justify-between gap-4">
            <DialogHeader>
              <p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted">
                Authorized citation read
              </p>
              <DialogTitle id="evidence-drawer-title" className="mt-1">
                {selectedFinding?.originalLabel ?? "Evidence details"}
              </DialogTitle>
            </DialogHeader>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => closeCitation()}
            >
              Close
            </Button>
          </div>
          <DialogDescription
            id="evidence-drawer-description"
            className="mt-2 break-all text-xs"
          >
            Selected session: {sessionId}
          </DialogDescription>
          {readState.kind === "loading" && (
            <p role="status" className="mt-6 text-sm text-muted">
              Loading the authorized excerpt…
            </p>
          )}
          {readState.kind === "failed" && (
            <div
              role="status"
              className="mt-6 rounded-xl border border-line bg-[#fbfaf7] p-4"
            >
              <p className="text-sm">
                This citation is unavailable or expired. No excerpt is shown.
              </p>
              {readState.retryable && (
                <Button
                  type="button"
                  variant="outline"
                  className="mt-3"
                  onClick={() => void loadCitation(citation)}
                >
                  Retry safe read
                </Button>
              )}
            </div>
          )}
          {readState.kind === "loaded" && (
            <EvidenceReadDetails
              value={readState.value}
              onRetry={() => void loadCitation(citation)}
            />
          )}
          {readState.kind === "idle" && (
            <p className="mt-6 text-sm text-muted">
              No citation read is active.
            </p>
          )}
          <p className="mt-5 border-t border-line pt-4 text-xs leading-5 text-muted">
            The excerpt and provenance belong to this server-issued handle and
            selected session. This read does not establish that the finding text
            matches the excerpt.
          </p>
        </DialogContent>
      </Dialog>
    ) : null;

  return (
    <section
      className="mt-4 rounded-2xl border border-line bg-white p-4 shadow-panel"
      aria-labelledby="evidence-panel-title"
    >
      <p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted">
        Grounded review
      </p>
      <h2 id="evidence-panel-title" className="mt-1 font-display text-lg">
        Findings and evidence
      </h2>
      {reviewInterrupts.map((interrupt) => {
        const context = interrupt.metadata.decisionContext;
        if (context?.type !== "human_review_required") return null;
        return (
          <ul key={interrupt.id} className="mt-3 space-y-3">
            {context.findings.map((finding, index) => (
              <li
                key={finding.findingId}
                className="rounded-xl border border-line bg-[#fbfaf7] p-3"
              >
                <h3 className="text-sm font-semibold">
                  Finding {index + 1}: {finding.category.replaceAll("_", " ")}
                </h3>
                <p className="mt-1 text-xs text-muted">
                  Label: {finding.originalLabel} · support:{" "}
                  {finding.supportStatus}
                </p>
                <dl className="mt-3 grid gap-2 text-xs">
                  <div>
                    <dt className="font-semibold">Cited excerpt</dt>
                    <dd className="mt-1">
                      {finding.evidenceHandles.length ? (
                        finding.evidenceHandles.map((handle) => (
                          <Button
                            key={handle.evidenceId}
                            type="button"
                            variant="outline"
                            size="sm"
                            disabled={!sessionId || !identityKey || !tenantId}
                            className="mr-2 mt-1"
                            onClick={(event) =>
                              openCitation(
                                {
                                  interruptId: interrupt.id,
                                  findingId: finding.findingId,
                                  evidenceId: handle.evidenceId,
                                },
                                event.currentTarget,
                              )
                            }
                          >
                            Read cited excerpt
                          </Button>
                        ))
                      ) : (
                        <span className="text-muted">
                          No citation handle is currently projected.
                        </span>
                      )}
                    </dd>
                  </div>
                  <div>
                    <dt className="font-semibold">
                      Document version, page, and clause
                    </dt>
                    <dd className="mt-0.5 text-muted">
                      Unavailable from the current authorized read.
                    </dd>
                  </div>
                  <div>
                    <dt className="font-semibold">
                      Coverage and unresolved state
                    </dt>
                    <dd className="mt-0.5 text-muted">
                      Not projected. Missing evidence is not proof that no
                      evidence exists or that a claim is resolved.
                    </dd>
                  </div>
                </dl>
              </li>
            ))}
          </ul>
        );
      })}
      {drawer}
    </section>
  );
}

function EvidenceReadDetails({
  value,
  onRetry,
}: {
  value: EvidenceRead;
  onRetry: () => void;
}) {
  const coverage = value.coverage;
  if (value.status !== "ok" || value.items.length === 0) {
    const expired =
      value.status === "expired" || value.status === "stale_version";
    return (
      <div
        role="status"
        className="mt-6 rounded-xl border border-line bg-[#fbfaf7] p-4"
      >
        <p className="text-sm font-semibold">
          {expired
            ? "This citation has expired or changed."
            : "No authorized excerpt is available."}
        </p>
        <p className="mt-2 text-sm text-muted">
          {value.message ??
            `Evidence read status: ${value.status.replaceAll("_", " ")}.`}
        </p>
        <p className="mt-3 text-xs text-muted">
          Server evidence policy: {value.evidencePolicy.replaceAll("_", " ")}.
        </p>
        <EvidenceCoverageDetails coverage={coverage} />
        {value.retryable && (
          <Button
            type="button"
            variant="outline"
            className="mt-3"
            onClick={onRetry}
          >
            Retry safe read
          </Button>
        )}
      </div>
    );
  }

  const item = value.items[0];
  if (!item) return null;
  return (
    <div className="mt-6 space-y-4">
      <div className="rounded-xl border border-line bg-[#fbfaf7] p-4">
        <p className="text-xs font-semibold uppercase tracking-wide text-muted">
          Bounded excerpt · server status: {value.status}
        </p>
        {item.preamble && (
          <p className="mt-3 whitespace-pre-wrap text-sm leading-6 text-muted">
            {item.preamble}
          </p>
        )}
        <blockquote className="mt-3 whitespace-pre-wrap border-l-2 border-forest pl-4 text-sm leading-7 text-ink">
          {item.excerpt || "The server returned an empty excerpt."}
        </blockquote>
        {item.excerptTruncated && (
          <p className="mt-2 text-xs text-muted">
            The server clipped this excerpt to its display bound.
          </p>
        )}
      </div>
      <dl className="grid gap-3 rounded-xl border border-line p-4 text-sm sm:grid-cols-2">
        <div>
          <dt className="text-xs font-semibold text-muted">Evidence handle</dt>
          <dd className="mt-1 break-all font-mono text-xs">
            {item.evidenceId}
          </dd>
        </div>
        <div>
          <dt className="text-xs font-semibold text-muted">Document</dt>
          <dd className="mt-1">{item.documentTitle}</dd>
        </div>
        <div>
          <dt className="text-xs font-semibold text-muted">Document ID</dt>
          <dd className="mt-1 break-all font-mono text-xs">
            {item.documentId}
          </dd>
        </div>
        <div>
          <dt className="text-xs font-semibold text-muted">Document version</dt>
          <dd className="mt-1">{item.documentVersion}</dd>
        </div>
        <div>
          <dt className="text-xs font-semibold text-muted">Page</dt>
          <dd className="mt-1">{item.pageNo}</dd>
        </div>
        <div>
          <dt className="text-xs font-semibold text-muted">Contract index</dt>
          <dd className="mt-1">{item.contractIndex ?? "Unavailable"}</dd>
        </div>
        <div>
          <dt className="text-xs font-semibold text-muted">Pipeline version</dt>
          <dd className="mt-1 break-all">
            {item.pipelineVersion ?? "Unavailable"}
          </dd>
        </div>
        <div>
          <dt className="text-xs font-semibold text-muted">Graph indexed</dt>
          <dd className="mt-1">{item.graphIndexed ? "Yes" : "No"}</dd>
        </div>
        <div>
          <dt className="text-xs font-semibold text-muted">Graph indexed at</dt>
          <dd className="mt-1 break-all">
            {item.graphIndexedAt ?? "Unavailable"}
          </dd>
        </div>
        <div className="sm:col-span-2">
          <dt className="text-xs font-semibold text-muted">Evidence policy</dt>
          <dd className="mt-1">{value.evidencePolicy.replaceAll("_", " ")}</dd>
        </div>
      </dl>
      <EvidenceCoverageDetails coverage={coverage} />
      <p className="text-xs leading-5 text-muted">
        These counts describe document readiness and index availability for this
        evidence read. They do not report finding-specific coverage or
        independently validate the finding claim.
      </p>
    </div>
  );
}

function EvidenceCoverageDetails({
  coverage,
}: {
  coverage: EvidenceRead["coverage"];
}) {
  const facts = [
    ["Documents requested", coverage.documents_requested],
    ["Documents ready", coverage.documents_ready],
    ["Documents with warnings", coverage.documents_with_warnings],
    ["Documents failed", coverage.documents_failed],
    ["Documents not ready", coverage.documents_not_ready],
    ["Graph-indexed documents", coverage.graph_indexed_documents],
    ["Documents without graph index", coverage.graph_unavailable_documents],
  ] as const;
  return (
    <section
      className="mt-4 rounded-xl border border-line bg-[#fbfaf7] p-4"
      aria-label="Document evidence coverage"
    >
      <h3 className="text-sm font-semibold">Document evidence coverage</h3>
      <dl className="mt-2 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
        {facts.map(([label, count]) => (
          <div key={label}>
            <dt className="text-muted">{label}</dt>
            <dd className="font-semibold">{count}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 text-xs leading-5 text-muted">
        Finding-level coverage and reasons are not included in this evidence
        response.
      </p>
    </section>
  );
}

export function FinalReportPanel({
  sessionId,
  identityKey,
  tenantId,
}: {
  sessionId: string;
  identityKey: string | null;
  tenantId: string | null;
}) {
  const [state, setState] = useState<
    | { kind: "idle" | "loading" }
    | { kind: "loaded"; value: FinalReportRead }
    | { kind: "failed" }
  >({ kind: "idle" });
  const [retry, setRetry] = useState(0);
  const generation = useRef(0);

  useEffect(() => {
    const current = ++generation.current;
    const controller = new AbortController();
    if (!identityKey || !tenantId) {
      setState({ kind: "idle" });
      return () => controller.abort();
    }
    setState({ kind: "loading" });
    void readSessionReport(sessionId, controller.signal).then((outcome) => {
      if (current === generation.current && !controller.signal.aborted)
        setState(
          outcome.kind === "success"
            ? { kind: "loaded", value: outcome.data }
            : { kind: "failed" },
        );
    });
    return () => {
      controller.abort();
      generation.current += 1;
    };
  }, [identityKey, retry, sessionId, tenantId]);

  const value = state.kind === "loaded" ? state.value : null;
  const report = value?.report;
  const reportFindings = report
    ? [...report.riskFindings, ...report.complianceFindings].filter(
        (finding, index, all) =>
          all.findIndex((item) => item.findingId === finding.findingId) ===
          index,
      )
    : [];
  return (
    <section
      className="mt-4 rounded-2xl border border-line bg-white p-4"
      aria-labelledby="final-report-title"
    >
      <h3 id="final-report-title" className="font-display text-base">
        Final report
      </h3>
      {state.kind === "loading" && (
        <p role="status" className="mt-2 text-sm text-muted">
          Loading the owner-authorized report…
        </p>
      )}
      {state.kind === "idle" && (
        <p className="mt-2 text-sm text-muted">
          Report access is unavailable until the current identity and tenant are
          confirmed.
        </p>
      )}
      {state.kind === "failed" && (
        <div className="mt-2 text-sm text-muted">
          <p>
            The report read failed. Its review and finalization state is
            unknown.
          </p>
          <button
            type="button"
            onClick={() => setRetry((value) => value + 1)}
            className="mt-2 min-h-9 rounded-lg border border-line px-3 font-semibold text-forest"
          >
            Retry report read
          </button>
        </div>
      )}
      {value && (
        <>
          <dl className="mt-3 grid gap-2 rounded-lg bg-[#f8f8f5] p-3 text-sm sm:grid-cols-2">
            <div>
              <dt className="font-semibold">Findings reviewed</dt>
              <dd className="text-muted">
                {value.findingsReviewed.status === "reviewed"
                  ? "Verified from the saved findings review decision"
                  : value.findingsReviewed.status === "not_reviewed"
                    ? "No saved findings review decision"
                    : "Unavailable"}
              </dd>
              {value.findingsReviewed.reviewedAt && (
                <dd className="text-xs text-muted">
                  Recorded at {value.findingsReviewed.reviewedAt}
                </dd>
              )}
            </div>
            <div>
              <dt className="font-semibold">Report finalized</dt>
              <dd className="text-muted">
                {value.reportFinalized === "verified"
                  ? "Verified from the persisted report checkpoint"
                  : "Unavailable"}
              </dd>
            </div>
          </dl>
          <p className="mt-2 text-xs leading-5 text-muted">
            Findings review records the analysis decision. It is separate from
            report finalization and does not add a report approval step.
          </p>
          {value.status === "absent" && (
            <p className="mt-3 text-sm text-muted">
              No finalized report is present in this session.
            </p>
          )}
          {value.status === "unavailable" && (
            <p className="mt-3 text-sm text-muted">
              A report is not available with verifiable finalization provenance.
            </p>
          )}
          {report && (
            <div className="mt-4 space-y-4 text-sm">
              {reportFindings.length > 0 && (
                <nav
                  aria-label="Report findings outline"
                  className="rounded-lg border border-line bg-[#f8f8f5] p-3"
                >
                  <h4 className="font-semibold">Findings outline</h4>
                  <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-2 text-xs">
                    {reportFindings.map((finding) => (
                      <li key={finding.findingId}>
                        <a
                          href={`#report-finding-${encodeURIComponent(finding.findingId)}`}
                          className="text-forest underline underline-offset-2 focus-visible:outline-forest"
                        >
                          {finding.title ?? finding.statute ?? finding.clauseId}
                        </a>
                      </li>
                    ))}
                  </ul>
                </nav>
              )}
              {value.reportVersion && (
                <p className="text-xs text-muted">
                  Report generation: <code>{value.reportVersion}</code>
                </p>
              )}
              <p className="leading-6">{report.summary}</p>
              <section aria-labelledby="report-findings-title">
                <h4 id="report-findings-title" className="font-semibold">
                  Findings
                </h4>
                <ul className="mt-2 space-y-3">
                  {[...report.riskFindings, ...report.complianceFindings].map(
                    (finding, index) => (
                      <li
                        key={`${finding.findingId}:${index}`}
                        id={`report-finding-${finding.findingId}`}
                        className="rounded-lg border border-line p-3"
                      >
                        <p className="font-semibold">
                          {finding.title ?? finding.statute ?? finding.clauseId}
                          {finding.label ? ` · ${finding.label}` : ""}
                        </p>
                        <p className="mt-1 leading-6">{finding.explanation}</p>
                        <p className="mt-2 text-xs text-muted">
                          Support: {finding.supportStatus.replaceAll("_", " ")}
                          {finding.contractIndex !== null
                            ? ` · Contract ${finding.contractIndex}`
                            : ""}
                        </p>
                        {finding.evidence.length > 0 && (
                          <ul className="mt-2 space-y-1 text-xs text-muted">
                            {finding.evidence.map((item) => (
                              <li key={item.evidenceId}>
                                Document {item.documentId}, version{" "}
                                {item.documentVersion}
                                {item.pageNo > 0 ? `, page ${item.pageNo}` : ""}
                                {item.contractIndex !== null
                                  ? `, contract ${item.contractIndex}`
                                  : ""}
                              </li>
                            ))}
                          </ul>
                        )}
                      </li>
                    ),
                  )}
                </ul>
              </section>
              {report.unresolvedClaims.length > 0 && (
                <section aria-labelledby="report-unresolved-title">
                  <h4 id="report-unresolved-title" className="font-semibold">
                    Unresolved claims
                  </h4>
                  <ul className="mt-2 list-disc space-y-1 pl-5">
                    {report.unresolvedClaims.map((claim, index) => (
                      <li key={`${index}:${claim}`}>{claim}</li>
                    ))}
                  </ul>
                </section>
              )}
              <section aria-labelledby="report-coverage-title">
                <h4 id="report-coverage-title" className="font-semibold">
                  Evidence coverage
                </h4>
                {Object.keys(report.coverage).length > 0 ? (
                  <dl className="mt-2 grid grid-cols-2 gap-2 rounded-lg bg-[#f8f8f5] p-3 text-xs sm:grid-cols-3">
                    {Object.entries(report.coverage).map(([key, count]) => (
                      <div key={key}>
                        <dt className="text-muted">
                          {key.replaceAll("_", " ")}
                        </dt>
                        <dd className="font-semibold">{count}</dd>
                      </div>
                    ))}
                  </dl>
                ) : (
                  <p className="mt-2 text-sm text-muted">
                    Coverage details are unavailable in this report.
                  </p>
                )}
                <p className="mt-2 text-xs leading-5 text-muted">
                  These are the report’s saved coverage facts. They do not
                  replace the separately authorized source excerpt.
                </p>
              </section>
              {report.humanOverrides.length > 0 && (
                <section aria-labelledby="report-review-outcomes-title">
                  <h4
                    id="report-review-outcomes-title"
                    className="font-semibold"
                  >
                    Recorded findings review outcomes
                  </h4>
                  <ul className="mt-2 space-y-2">
                    {report.humanOverrides.map((override, index) => (
                      <li
                        key={`${override.clauseId}:${index}`}
                        className="rounded-lg border border-line p-3"
                      >
                        <p>
                          Clause {override.clauseId}: {override.originalLabel} →{" "}
                          {override.overrideLabel}
                        </p>
                        <p className="mt-1 text-xs text-muted">
                          Reason: {override.reasonCode}
                          {override.comment ? ` · ${override.comment}` : ""}
                          {override.contractIndex !== null
                            ? ` · Contract ${override.contractIndex}`
                            : ""}
                        </p>
                      </li>
                    ))}
                  </ul>
                </section>
              )}
              {report.notAssessableReasons.length > 0 && (
                <section aria-labelledby="report-not-assessable-title">
                  <h4
                    id="report-not-assessable-title"
                    className="font-semibold"
                  >
                    Not-assessable reasons
                  </h4>
                  <ul className="mt-2 list-disc space-y-1 pl-5">
                    {report.notAssessableReasons.map((reason, index) => (
                      <li key={`${index}:${reason}`}>{reason}</li>
                    ))}
                  </ul>
                </section>
              )}
              {report.ingestionWarnings.length > 0 && (
                <section aria-labelledby="report-ingestion-warnings-title">
                  <h4
                    id="report-ingestion-warnings-title"
                    className="font-semibold"
                  >
                    Ingestion warnings
                  </h4>
                  <ul className="mt-2 list-disc space-y-1 pl-5">
                    {report.ingestionWarnings.map((warning, index) => (
                      <li key={`${index}:${warning}`}>{warning}</li>
                    ))}
                  </ul>
                </section>
              )}
              {report.suggestedActions.length > 0 && (
                <section aria-labelledby="report-suggested-actions-title">
                  <h4
                    id="report-suggested-actions-title"
                    className="font-semibold"
                  >
                    Suggested actions
                  </h4>
                  <ul className="mt-2 list-disc space-y-1 pl-5">
                    {report.suggestedActions.map((action, index) => (
                      <li key={`${index}:${action}`}>{action}</li>
                    ))}
                  </ul>
                </section>
              )}
              {report.citations.length > 0 && (
                <section aria-labelledby="report-citations-title">
                  <h4 id="report-citations-title" className="font-semibold">
                    Report citations
                  </h4>
                  <ul className="mt-2 space-y-2">
                    {report.citations.map((citation, index) => (
                      <li
                        key={`${citation.evidenceId ?? "citation"}:${index}`}
                        className="rounded-lg bg-[#f8f8f5] p-3"
                      >
                        <p>{citation.claim}</p>
                        <p className="mt-1 text-xs text-muted">
                          Source: {citation.source} · confidence{" "}
                          {citation.confidence}
                          {citation.contractIndex !== null
                            ? ` · Contract ${citation.contractIndex}`
                            : ""}
                        </p>
                      </li>
                    ))}
                  </ul>
                </section>
              )}
              <p className="text-xs text-muted">
                Compliance: {report.complianceStatus.replaceAll("_", " ")} ·
                Grounding: {report.groundingStatus.replaceAll("_", " ")}
              </p>
            </div>
          )}
        </>
      )}
    </section>
  );
}
