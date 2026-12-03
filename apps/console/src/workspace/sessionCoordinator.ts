import { setActiveTenantId } from "../lib/http/consoleApi";
import {
  loadWorkspaceIdentity,
  type Identity,
} from "../features/account/api/session";

export type SessionState =
  | { kind: "loading" }
  | { kind: "anonymous"; reason: "unauthenticated" | "signed-out" }
  | { kind: "unavailable"; message: string }
  | { kind: "restricted"; message: string }
  | { kind: "authenticated"; identity: Identity };

type RecoveryMode = "allow-refresh" | "signed-out";
type Listener = () => void;

const loading: SessionState = { kind: "loading" };
let state: SessionState = loading;
let identityEpoch = 0;
let recoveryMode: RecoveryMode = "allow-refresh";
let request: Promise<SessionState> | undefined;
let requestController: AbortController | undefined;
let visibilityProbe: AbortController | undefined;
let eventsStarted = false;
let channel: BroadcastChannel | undefined;
const listeners = new Set<Listener>();

function publish(): void {
  for (const listener of listeners) listener();
}

function abortError(): DOMException {
  return new DOMException("Session resolution was superseded", "AbortError");
}

function waitForCaller<T>(
  promise: Promise<T>,
  signal?: AbortSignal,
): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(signal.reason ?? abortError());
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(signal.reason ?? abortError());
    signal.addEventListener("abort", onAbort, { once: true });
    promise
      .then(resolve, reject)
      .finally(() => signal.removeEventListener("abort", onAbort));
  });
}

function identityMatches(left: Identity, right: Identity): boolean {
  return left.id === right.id && left.role === right.role;
}

function startEvents(): void {
  if (eventsStarted) return;
  eventsStarted = true;

  const invalidateFromEvent = () => invalidateIdentity();
  window.addEventListener("auth:expired", invalidateFromEvent);
  window.addEventListener("auth:logout", () =>
    invalidateIdentity("signed-out"),
  );
  window.addEventListener("pageshow", (event) => {
    if ((event as PageTransitionEvent).persisted) invalidateFromEvent();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") void revalidateVisibleSession();
  });

  if ("BroadcastChannel" in window) {
    channel = new BroadcastChannel("saul-console-identity");
    channel.onmessage = ({ data }: MessageEvent<unknown>) => {
      if (data !== "allow-refresh" && data !== "signed-out") return;
      invalidateIdentity(
        data === "signed-out" ? "signed-out" : undefined,
        false,
      );
    };
  }
}

export function getSessionSnapshot(): SessionState {
  return state;
}

export function getIdentityEpoch(): number {
  return identityEpoch;
}

export function subscribeSession(listener: Listener): () => void {
  startEvents();
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export async function resolveSession(
  signal?: AbortSignal,
): Promise<SessionState> {
  startEvents();
  if (signal?.aborted) throw signal.reason ?? abortError();
  if (state.kind !== "loading") return state;

  if (!request) {
    const epoch = identityEpoch;
    const controller = new AbortController();
    requestController = controller;
    const mode = recoveryMode;
    const pending = loadWorkspaceIdentity(
      controller.signal,
      mode !== "signed-out",
    )
      .then((result): SessionState => {
        if (controller.signal.aborted || epoch !== identityEpoch)
          throw abortError();
        if (result.kind === "success")
          return { kind: "authenticated", identity: result.data };
        if (result.error.status === 401) {
          return {
            kind: "anonymous",
            reason: mode === "signed-out" ? "signed-out" : "unauthenticated",
          };
        }
        if (result.error.status === 403)
          return { kind: "restricted", message: result.error.message };
        return { kind: "unavailable", message: result.error.message };
      })
      .catch((error: unknown): SessionState => {
        if (controller.signal.aborted || epoch !== identityEpoch)
          throw abortError();
        return {
          kind: "unavailable",
          message:
            error instanceof Error
              ? error.message
              : "Could not check this browser’s session.",
        };
      })
      .then((resolved) => {
        if (controller.signal.aborted || epoch !== identityEpoch)
          throw abortError();
        state = resolved;
        publish();
        return resolved;
      })
      .finally(() => {
        if (request === pending) {
          request = undefined;
          requestController = undefined;
        }
      });
    request = pending;
  }

  const epoch = identityEpoch;
  const resolved = await waitForCaller(request, signal);
  if (signal?.aborted || epoch !== identityEpoch)
    throw signal?.reason ?? abortError();
  return resolved;
}

export function invalidateIdentity(
  reason?: "signed-out",
  broadcast = true,
): void {
  recoveryMode = reason ?? "allow-refresh";
  requestController?.abort();
  visibilityProbe?.abort();
  visibilityProbe = undefined;
  requestController = undefined;
  request = undefined;
  identityEpoch += 1;
  state = loading;
  setActiveTenantId(null);
  if (broadcast) channel?.postMessage(recoveryMode);
  window.dispatchEvent(new Event("workspace:identity-changed"));
  publish();
}

export function notifyIdentityChanged(reason?: "signed-out"): void {
  invalidateIdentity(reason);
  void resolveSession();
}

async function revalidateVisibleSession(): Promise<void> {
  if (state.kind !== "authenticated") return;
  visibilityProbe?.abort();
  const current = state.identity;
  const controller = new AbortController();
  visibilityProbe = controller;
  const epoch = identityEpoch;
  try {
    const result = await loadWorkspaceIdentity(controller.signal, false);
    if (controller.signal.aborted || epoch !== identityEpoch) return;
    if (
      result.kind === "failure" &&
      (result.error.status === 401 ||
        result.error.status === 403 ||
        result.error.kind === "protocol")
    ) {
      invalidateIdentity();
      void resolveSession();
      return;
    }
    if (result.kind === "success" && !identityMatches(result.data, current)) {
      invalidateIdentity();
      void resolveSession();
    }
  } catch {
    // Session probing is advisory; the next guarded navigation resolves it.
  } finally {
    if (visibilityProbe === controller) visibilityProbe = undefined;
  }
}
