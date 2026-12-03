import { fetchConsole } from "../../../lib/http/consoleApi";
import { apiRequestDecoded, type Outcome } from "../../../lib/http/outcome";
import * as Schema from "effect/Schema";

const documentReadinessStatuses = [
  "completed",
  "completed_with_warnings",
  "not_ready",
  "failed",
] as const;
export type DocumentReadinessStatus =
  (typeof documentReadinessStatuses)[number];

const documentStatusSchema = Schema.Struct({
  doc_id: Schema.String,
  title: Schema.String,
  status: Schema.Literals(documentReadinessStatuses),
  warning_count: Schema.Int,
});
export type AuthorizedDocument = Schema.Schema.Type<
  typeof documentStatusSchema
>;

const preflightSchema = Schema.Struct({
  thread_id: Schema.String,
  ws_url: Schema.String,
  allowed_doc_ids: Schema.Array(Schema.String.check(Schema.isMinLength(1))),
  primary_doc_id: Schema.String.check(Schema.isMinLength(1)),
});
export type SessionPreflight = Schema.Schema.Type<typeof preflightSchema>;

const consoleBootstrapSchema = Schema.Struct({
  identity_epoch: Schema.String,
  // Older servers/mocks may omit this additive capability observation.
  new_reviews_available: Schema.optional(Schema.Boolean),
});
export type ConsoleBootstrap = Schema.Schema.Type<
  typeof consoleBootstrapSchema
>;

const sessionSummarySchema = Schema.Struct({
  sessionId: Schema.String,
  documentScope: Schema.Array(Schema.String),
  status: Schema.Literals([
    "active",
    "clarifying",
    "resumed",
    "completed",
    "abandoned_expired",
    "failed",
    "cancelled",
  ]),
  updatedAt: Schema.NullOr(Schema.String),
  attentionRequired: Schema.Boolean,
  interruptReason: Schema.NullOr(Schema.String),
});
const sessionPageSchema = Schema.Struct({
  sessions: Schema.Array(sessionSummarySchema),
  nextCursor: Schema.NullOr(Schema.String),
  hasMore: Schema.Boolean,
});
export type SessionSummary = Schema.Schema.Type<typeof sessionSummarySchema>;
export type SessionPage = Schema.Schema.Type<typeof sessionPageSchema>;

const transcriptRowSchema = Schema.Struct({
  row_id: Schema.Int,
  turn_seq: Schema.Int,
  ordinal: Schema.Int,
  kind: Schema.String,
  role: Schema.String,
  content: Schema.NullOr(Schema.String),
  redacted: Schema.Boolean,
  created_at: Schema.NullOr(Schema.String),
  model: Schema.optional(Schema.NullOr(Schema.String)),
  tokens_used: Schema.optional(Schema.NullOr(Schema.Int)),
  extra_metadata: Schema.optional(Schema.Record(Schema.String, Schema.Unknown)),
});
const transcriptPageSchema = Schema.Struct({
  rows: Schema.Array(transcriptRowSchema),
  nextCursor: Schema.NullOr(Schema.String),
  hasMore: Schema.Boolean,
});
export type TranscriptRow = Schema.Schema.Type<typeof transcriptRowSchema>;
export type TranscriptPage = Schema.Schema.Type<typeof transcriptPageSchema>;

const evidenceReadSchema = Schema.Struct({
  status: Schema.Literals([
    "ok",
    "no_evidence",
    "index_not_ready",
    "ingestion_failed",
    "failed",
    "unauthorized",
    "invalid_handle",
    "stale_version",
    "expired",
    "transient_failure",
    "timeout",
    "budget_exhausted",
  ]),
  evidencePolicy: Schema.Literals([
    "mechanically_verified",
    "graph_indexed_only",
  ]),
  coverage: Schema.Struct({
    documents_requested: Schema.Int.check(Schema.isGreaterThanOrEqualTo(0)),
    documents_ready: Schema.Int.check(Schema.isGreaterThanOrEqualTo(0)),
    documents_with_warnings: Schema.Int.check(Schema.isGreaterThanOrEqualTo(0)),
    documents_failed: Schema.Int.check(Schema.isGreaterThanOrEqualTo(0)),
    documents_not_ready: Schema.Int.check(Schema.isGreaterThanOrEqualTo(0)),
    graph_indexed_documents: Schema.Int.check(Schema.isGreaterThanOrEqualTo(0)),
    graph_unavailable_documents: Schema.Int.check(
      Schema.isGreaterThanOrEqualTo(0),
    ),
  }),
  retryable: Schema.Boolean,
  message: Schema.NullOr(Schema.String),
  items: Schema.Array(
    Schema.Struct({
      evidenceId: Schema.String.check(
        Schema.isMinLength(1),
        Schema.isMaxLength(128),
      ),
      documentId: Schema.String.check(
        Schema.isMinLength(1),
        Schema.isMaxLength(128),
      ),
      documentVersion: Schema.Int.check(Schema.isGreaterThanOrEqualTo(0)),
      pipelineVersion: Schema.NullOr(Schema.String),
      pageNo: Schema.Int.check(Schema.isGreaterThanOrEqualTo(0)),
      contractIndex: Schema.NullOr(
        Schema.Int.check(Schema.isGreaterThanOrEqualTo(0)),
      ),
      graphIndexed: Schema.Boolean,
      graphIndexedAt: Schema.NullOr(Schema.String),
      documentTitle: Schema.String,
      excerpt: Schema.String.check(Schema.isMaxLength(1200)),
      excerptTruncated: Schema.Boolean,
      preamble: Schema.String.check(Schema.isMaxLength(300)),
    }),
  ).check(Schema.isMaxLength(1)),
});
export type EvidenceRead = Schema.Schema.Type<typeof evidenceReadSchema>;

const reportCitationSchema = Schema.Struct({
  claim: Schema.String.check(Schema.isMaxLength(800)),
  source: Schema.String.check(Schema.isMaxLength(240)),
  confidence: Schema.Number,
  evidenceId: Schema.NullOr(Schema.String.check(Schema.isMaxLength(128))),
  contractIndex: Schema.NullOr(Schema.Int),
});
const reportEvidenceSchema = Schema.Struct({
  evidenceId: Schema.String.check(Schema.isMaxLength(128)),
  documentId: Schema.String.check(Schema.isMaxLength(100)),
  documentVersion: Schema.Int,
  contractIndex: Schema.NullOr(Schema.Int),
  pipelineVersion: Schema.NullOr(Schema.String.check(Schema.isMaxLength(100))),
  pageNo: Schema.Int,
  graphIndexed: Schema.Boolean,
});
const reportFindingSchema = Schema.Struct({
  findingId: Schema.String,
  clauseId: Schema.String,
  title: Schema.optional(Schema.String),
  label: Schema.optional(Schema.String),
  statute: Schema.optional(Schema.String),
  isCompliant: Schema.optional(Schema.Boolean),
  explanation: Schema.String,
  suggestedRevision: Schema.optional(Schema.NullOr(Schema.String)),
  insufficientBasis: Schema.optional(Schema.Boolean),
  supportStatus: Schema.String,
  contractIndex: Schema.NullOr(Schema.Int),
  citations: Schema.Array(reportCitationSchema).check(Schema.isMaxLength(4)),
  evidence: Schema.Array(reportEvidenceSchema).check(Schema.isMaxLength(4)),
});
const reportSchema = Schema.Struct({
  documentId: Schema.String,
  summary: Schema.String.check(Schema.isMaxLength(8000)),
  riskFindings: Schema.Array(reportFindingSchema).check(Schema.isMaxLength(50)),
  complianceFindings: Schema.Array(reportFindingSchema).check(
    Schema.isMaxLength(50),
  ),
  humanOverrides: Schema.Array(
    Schema.Struct({
      clauseId: Schema.String,
      originalLabel: Schema.String,
      overrideLabel: Schema.String,
      reasonCode: Schema.String,
      comment: Schema.NullOr(Schema.String),
      contractIndex: Schema.NullOr(Schema.Int),
    }),
  ).check(Schema.isMaxLength(50)),
  suggestedActions: Schema.Array(
    Schema.String.check(Schema.isMaxLength(1000)),
  ).check(Schema.isMaxLength(50)),
  citations: Schema.Array(reportCitationSchema).check(Schema.isMaxLength(50)),
  complianceStatus: Schema.String,
  groundingStatus: Schema.String,
  evidencePolicy: Schema.String,
  coverage: Schema.Record(Schema.String, Schema.Int),
  unresolvedClaims: Schema.Array(
    Schema.String.check(Schema.isMaxLength(1000)),
  ).check(Schema.isMaxLength(50)),
  notAssessableReasons: Schema.Array(
    Schema.String.check(Schema.isMaxLength(200)),
  ).check(Schema.isMaxLength(25)),
  ingestionWarnings: Schema.Array(
    Schema.String.check(Schema.isMaxLength(500)),
  ).check(Schema.isMaxLength(25)),
  selfReviewed: Schema.Boolean,
  reviewerRole: Schema.NullOr(Schema.String),
  contractIndices: Schema.Array(Schema.Int),
});
const finalReportReadSchema = Schema.Struct({
  status: Schema.Literals(["absent", "available", "unavailable"]),
  findingsReviewed: Schema.Struct({
    status: Schema.Literals(["reviewed", "not_reviewed", "unavailable"]),
    reviewedAt: Schema.optional(Schema.String),
  }),
  reportFinalized: Schema.Literals(["verified", "unavailable"]),
  reportVersion: Schema.NullOr(Schema.String),
  report: Schema.NullOr(reportSchema),
});
export type FinalReportRead = Schema.Schema.Type<typeof finalReportReadSchema>;

async function requestDecodedConsole<
  S extends Schema.ConstraintDecoder<unknown>,
>(path: string, schema: S, options?: RequestInit): Promise<Outcome<S["Type"]>> {
  return apiRequestDecoded(path, schema, options);
}

export async function loadConsoleBootstrap(
  signal?: AbortSignal,
): Promise<Outcome<ConsoleBootstrap>> {
  return requestDecodedConsole(
    "/api/v2/agent-saul/agui/bootstrap",
    consoleBootstrapSchema,
    {
      headers: { "X-Agent-Console": "1" },
      cache: "no-store",
      signal: signal ?? null,
    },
  );
}

export async function checkDocumentStatus(
  documentId: string,
  signal?: AbortSignal,
): Promise<Outcome<AuthorizedDocument>> {
  return requestDecodedConsole(
    `/api/v2/documents/${encodeURIComponent(documentId)}/status`,
    documentStatusSchema,
    { signal: signal ?? null },
  );
}

export async function preflightSession(
  input: {
    user_query: string;
    allowed_doc_ids: string[];
    primary_doc_id: string;
  },
  signal?: AbortSignal,
): Promise<Outcome<SessionPreflight>> {
  const result = await requestDecodedConsole(
    "/api/v2/agent-saul/sessions",
    preflightSchema,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
      signal: signal ?? null,
    },
  );
  if (
    result.kind === "success" &&
    !result.data.allowed_doc_ids.includes(result.data.primary_doc_id)
  ) {
    return {
      kind: "failure",
      error: {
        kind: "protocol",
        message: "The server returned an unexpected response.",
      },
    };
  }
  if (
    result.kind === "failure" &&
    result.error.kind === "http" &&
    result.error.status !== undefined &&
    result.error.status >= 500
  ) {
    return {
      ...result,
      error: {
        ...result.error,
        kind: "ambiguous",
        message:
          "The server could not confirm whether this review session was created. Check authorized session history before trying again.",
      },
    };
  }
  return result;
}

export async function listSessions(
  input: {
    cursor?: string | null;
    status?: string | undefined;
    attentionRequired?: boolean | undefined;
    documentId?: string | undefined;
  } = {},
  signal?: AbortSignal,
): Promise<Outcome<SessionPage>> {
  const query = new URLSearchParams({ limit: "30" });
  if (input.cursor) query.set("cursor", input.cursor);
  if (input.status) query.set("status", input.status);
  if (input.attentionRequired !== undefined)
    query.set("attention_required", String(input.attentionRequired));
  if (input.documentId) query.set("document_id", input.documentId);
  return requestDecodedConsole(
    `/api/v2/agent-saul/sessions?${query}`,
    sessionPageSchema,
    { signal: signal ?? null, cache: "no-store" },
  );
}

export async function readTranscript(
  sessionId: string,
  cursor?: string | null,
  signal?: AbortSignal,
): Promise<Outcome<TranscriptPage>> {
  const query = new URLSearchParams({ limit: "100" });
  if (cursor) query.set("cursor", cursor);
  return requestDecodedConsole(
    `/api/v2/agent-saul/sessions/${encodeURIComponent(sessionId)}/transcript?${query}`,
    transcriptPageSchema,
    { signal: signal ?? null, cache: "no-store" },
  );
}

export async function readSessionReport(
  sessionId: string,
  signal?: AbortSignal,
): Promise<Outcome<FinalReportRead>> {
  return requestDecodedConsole(
    `/api/v2/agent-saul/sessions/${encodeURIComponent(sessionId)}/report`,
    finalReportReadSchema,
    { signal: signal ?? null, cache: "no-store" },
  );
}

const planContextStepSchema = Schema.Struct({
  stepId: Schema.String.check(Schema.isMinLength(1), Schema.isMaxLength(128)),
  action: Schema.Literals([
    "search_precedents",
    "extract_clauses",
    "risk_analysis",
    "compliance_check",
    "summarize",
  ]),
  description: Schema.String.check(
    Schema.isMinLength(1),
    Schema.isMaxLength(4096),
  ),
  inputKeys: Schema.Array(
    Schema.String.check(Schema.isMinLength(1), Schema.isMaxLength(128)),
  ).check(Schema.isMaxLength(32)),
  dependsOn: Schema.Array(
    Schema.String.check(Schema.isMinLength(1), Schema.isMaxLength(128)),
  ).check(Schema.isMaxLength(32)),
});

const evidenceHandleSchema = Schema.Struct({
  evidenceId: Schema.String.check(
    Schema.isMinLength(1),
    Schema.isMaxLength(128),
  ),
});

const findingContextSchema = Schema.Struct({
  findingId: Schema.String.check(
    Schema.isMinLength(1),
    Schema.isMaxLength(128),
  ),
  category: Schema.Literals(["risk", "compliance", "claim_ledger"]),
  clauseId: Schema.optional(Schema.NullOr(Schema.String)),
  originalLabel: Schema.String.check(
    Schema.isMinLength(1),
    Schema.isMaxLength(64),
  ),
  supportStatus: Schema.String.check(
    Schema.isMinLength(1),
    Schema.isMaxLength(32),
  ),
  evidenceHandles: Schema.Array(evidenceHandleSchema).check(
    Schema.isMaxLength(8),
  ),
  allowedOverrideOutcomes: Schema.Array(
    Schema.String.check(Schema.isMinLength(1)),
  ).check(Schema.isMinLength(1), Schema.isMaxLength(8)),
  reasonRequired: Schema.Literal(true),
  reasonMinLength: Schema.Literal(1),
  reasonMaxLength: Schema.Literal(128),
});

const decisionContextSchema = Schema.Union([
  Schema.Struct({
    type: Schema.Literal("plan_approval"),
    planId: Schema.String.check(Schema.isMinLength(1), Schema.isMaxLength(64)),
    version: Schema.Literal(1),
    editableFields: Schema.Array(Schema.Literals(["action", "description"])),
    steps: Schema.Array(planContextStepSchema).check(
      Schema.isMinLength(1),
      Schema.isMaxLength(64),
    ),
  }),
  Schema.Struct({
    type: Schema.Literal("human_review_required"),
    findings: Schema.Array(findingContextSchema).check(Schema.isMaxLength(64)),
    allowedActions: Schema.Array(Schema.Literals(["approve", "reject"])),
    commentMaxLength: Schema.Literal(2048),
  }),
  Schema.Struct({
    type: Schema.Literal("clarification_needed"),
    question: Schema.String.check(Schema.isMaxLength(4096)),
    responseMaxLength: Schema.Literal(4096),
  }),
  Schema.Struct({
    type: Schema.Literal("ocr_reupload"),
    operation: Schema.Literal("replace_document_source"),
    destination: Schema.Null,
  }),
]);

const interruptSchema = Schema.Struct({
  id: Schema.String.check(Schema.isMinLength(1), Schema.isMaxLength(128)),
  reason: Schema.Literals([
    "clarification_needed",
    "plan_approval",
    "ocr_reupload",
    "human_review_required",
  ]),
  message: Schema.String.check(Schema.isMaxLength(4096)),
  responseSchema: Schema.JsonObject,
  metadata: Schema.Struct({
    ui: Schema.String,
    decisionContext: Schema.NullOr(decisionContextSchema),
  }),
});

const interruptPage = Schema.Struct({
  interrupts: Schema.Array(interruptSchema).check(Schema.isMaxLength(32)),
  primaryDocument: Schema.NullOr(
    Schema.Struct({
      documentId: Schema.String.check(
        Schema.isMinLength(1),
        Schema.isMaxLength(100),
      ),
      readinessStatus: Schema.Literals([
        ...documentReadinessStatuses,
        "unavailable",
      ]),
    }),
  ),
});
export type OpenInterrupt = Schema.Schema.Type<typeof interruptSchema>;
export type CurrentSessionReview = Schema.Schema.Type<typeof interruptPage>;

const openInterruptArraySchema = Schema.Array(interruptSchema).check(
  Schema.isMaxLength(32),
);

export function decodeOpenInterrupts(value: unknown) {
  return Schema.decodeUnknownResult(openInterruptArraySchema)(value);
}

export async function readCurrentInterrupts(
  sessionId: string,
  signal: AbortSignal,
): Promise<Outcome<CurrentSessionReview>> {
  return requestDecodedConsole(
    `/api/v2/agent-saul/agui/sessions/${encodeURIComponent(sessionId)}/interrupts`,
    interruptPage,
    { signal: signal ?? null, cache: "no-store" },
  );
}

export async function readSessionEvidence(
  sessionId: string,
  evidenceId: string,
  signal: AbortSignal,
): Promise<Outcome<EvidenceRead>> {
  return requestDecodedConsole(
    `/api/v2/agent-saul/sessions/${encodeURIComponent(sessionId)}/evidence/${encodeURIComponent(evidenceId)}`,
    evidenceReadSchema,
    { signal, cache: "no-store" },
  );
}

export async function exportTranscript(
  sessionId: string,
  signal: AbortSignal,
): Promise<Outcome<Blob>> {
  let response: Response;
  try {
    response = await fetchConsole(
      `/api/v2/agent-saul/sessions/${encodeURIComponent(sessionId)}/export`,
      { signal: signal ?? null, cache: "no-store" },
    );
  } catch (cause) {
    if (
      signal.aborted ||
      (cause instanceof DOMException && cause.name === "AbortError")
    )
      return {
        kind: "failure",
        error: { kind: "cancelled", message: "Request cancelled." },
      };
    return {
      kind: "failure",
      error: {
        kind: "transport",
        message: "The transcript export could not be downloaded.",
      },
    };
  }
  if (!response.ok) {
    return {
      kind: "failure",
      error: {
        kind: "http",
        status: response.status,
        message: "The transcript export could not be downloaded.",
      },
    };
  }
  if (
    !response.headers.get("Content-Type")?.startsWith("application/x-ndjson")
  ) {
    return {
      kind: "failure",
      error: {
        kind: "protocol",
        status: 502,
        message: "The server returned an unexpected export format.",
      },
    };
  }
  let blob: Blob;
  let tail: string;
  try {
    blob = await response.blob();
    tail = await blob.slice(-8192).text();
  } catch {
    return {
      kind: "failure",
      error: {
        kind: "transport",
        message: "The transcript export could not be downloaded.",
      },
    };
  }
  const lastLine = tail.endsWith("\n")
    ? tail.slice(0, -1).split("\n").at(-1)
    : null;
  if (
    tail &&
    (lastLine === null ||
      (lastLine && /^\{\s*"type"\s*:\s*"error"\s*,/.test(lastLine)))
  ) {
    return {
      kind: "failure",
      error: {
        kind: "protocol",
        status: 502,
        message: "The server interrupted the transcript export.",
      },
    };
  }
  return { kind: "success", data: blob, status: response.status };
}

export function isRunReady(documents: AuthorizedDocument[]): boolean {
  return (
    documents.length > 0 &&
    documents.every(
      (document) =>
        document.status === "completed" ||
        document.status === "completed_with_warnings",
    )
  );
}

export function readinessLabel(status: DocumentReadinessStatus): string {
  switch (status) {
    case "completed":
      return "Ready";
    case "completed_with_warnings":
      return "Ready with warnings";
    case "not_ready":
      return "Ingestion in progress";
    case "failed":
      return "Ingestion failed";
  }
}
