export type DocumentReadinessStatus =
  "completed" | "completed_with_warnings" | "not_ready" | "failed";

export type AuthorizedDocument = {
  doc_id: string;
  title: string;
  status: DocumentReadinessStatus;
  warning_count: number;
};

export type SessionPreflight = { thread_id: string; ws_url: string };
export type ConsoleBootstrap = { identity_epoch: string };
export type TenantOption = { tenantId: string; displayName: string };

export type SessionSummary = {
  sessionId: string;
  documentScope: string[];
  status: string;
  updatedAt: string | null;
  attentionRequired: boolean;
  interruptReason: string | null;
};

export type SessionPage = {
  sessions: SessionSummary[];
  nextCursor: string | null;
  hasMore: boolean;
};

export type TranscriptRow = {
  row_id: number;
  turn_seq: number;
  ordinal: number;
  kind: string;
  role: string;
  content: string | null;
  redacted: boolean;
  created_at: string | null;
};

export type TranscriptPage = {
  rows: TranscriptRow[];
  nextCursor: string | null;
  hasMore: boolean;
};

type ApiEnvelope<T> = {
  success?: boolean;
  data?: T;
  payload?: T;
  error?: { message?: string; code?: string };
};

let activeTenantId: string | null = null;
let tenantRequestController = new AbortController();

export function setActiveTenantId(tenantId: string | null): void {
  if (activeTenantId === tenantId) return;
  tenantRequestController.abort(
    new DOMException("Tenant context changed", "AbortError"),
  );
  tenantRequestController = new AbortController();
  activeTenantId = tenantId;
}

export function getActiveTenantId(): string | null {
  return activeTenantId;
}

export class ApiRequestError extends Error {
  status: number;
  code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
    this.code = code;
  }
}

export function fetchConsole(
  path: string,
  init?: RequestInit,
): Promise<Response> {
  const headers = new Headers(init?.headers);
  headers.set("Accept", "application/json");
  headers.set("X-Agent-Console", "1");
  headers.delete("X-Tenant-Id");
  if (activeTenantId) headers.set("X-Tenant-Id", activeTenantId);

  let signal = tenantRequestController.signal;
  if (init?.signal) signal = AbortSignal.any([init.signal, signal]);
  return fetch(path, {
    ...init,
    credentials: "include",
    headers,
    signal,
  });
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetchConsole(path, init);
  const body = (await response.json().catch(() => ({}))) as ApiEnvelope<T>;
  if (!response.ok || body.success === false) {
    if (response.status === 401 && typeof window !== "undefined")
      window.dispatchEvent(new Event("auth:expired"));
    if (response.status === 403 && typeof window !== "undefined")
      window.dispatchEvent(new Event("auth:forbidden"));
    throw new ApiRequestError(
      body.error?.message ?? `Request failed (${response.status})`,
      response.status,
      body.error?.code,
    );
  }
  const result = body.data ?? body.payload;
  if (result === undefined)
    throw new ApiRequestError(
      "The server returned an empty response",
      response.status,
    );
  return result;
}

export async function loadConsoleBootstrap(): Promise<ConsoleBootstrap> {
  return request<ConsoleBootstrap>("/api/v2/agent-saul/agui/bootstrap", {
    headers: { "X-Agent-Console": "1" },
    cache: "no-store",
  });
}

export async function listTenantOptions(): Promise<TenantOption[]> {
  const result = await request<{ tenants: TenantOption[] }>(
    "/api/v2/auth/tenants",
    {
      cache: "no-store",
    },
  );
  return result.tenants;
}

export async function checkDocumentStatus(
  documentId: string,
): Promise<AuthorizedDocument> {
  const document = await request<AuthorizedDocument>(
    `/api/v2/documents/${encodeURIComponent(documentId)}/status`,
  );
  return document;
}

export async function preflightSession(input: {
  user_query: string;
  allowed_doc_ids: string[];
  primary_doc_id: string;
}): Promise<SessionPreflight> {
  return request<SessionPreflight>("/api/v2/agent-saul/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
}

export async function listSessions(
  input: {
    cursor?: string | null;
    status?: string;
    attentionRequired?: boolean;
    documentId?: string;
  } = {},
): Promise<SessionPage> {
  const query = new URLSearchParams({ limit: "30" });
  if (input.cursor) query.set("cursor", input.cursor);
  if (input.status) query.set("status", input.status);
  if (input.attentionRequired !== undefined)
    query.set("attention_required", String(input.attentionRequired));
  if (input.documentId) query.set("document_id", input.documentId);
  return request<SessionPage>(`/api/v2/agent-saul/sessions?${query}`);
}

export async function readTranscript(
  sessionId: string,
  cursor?: string | null,
): Promise<TranscriptPage> {
  const query = new URLSearchParams({ limit: "100" });
  if (cursor) query.set("cursor", cursor);
  return request<TranscriptPage>(
    `/api/v2/agent-saul/sessions/${encodeURIComponent(sessionId)}/transcript?${query}`,
  );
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
