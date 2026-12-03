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
  code: string | undefined;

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
  headers.delete("Authorization");
  headers.delete("X-Tenant-Id");
  if (activeTenantId) headers.set("X-Tenant-Id", activeTenantId);

  let signal = tenantRequestController.signal;
  if (init?.signal) signal = AbortSignal.any([init.signal, signal]);
  return fetch(path, {
    ...init,
    credentials: "same-origin",
    headers,
    signal,
  });
}

export async function requestConsole<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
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
