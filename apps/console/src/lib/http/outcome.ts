import { record } from "../record";
import * as Effect from "effect/Effect";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import { fetchConsole } from "./consoleApi";

export type ApiFailure = {
  message: string;
  kind: "http" | "transport" | "cancelled" | "protocol" | "ambiguous" | "busy";
  status?: number;
  code?: string | undefined;
  retryAfter?: string | undefined;
};

export type Outcome<T> =
  | { kind: "success"; data: T; status: number }
  | { kind: "failure"; error: ApiFailure };

export const cancelled = {
  kind: "failure",
  error: { kind: "cancelled", message: "Request cancelled." },
} as const;

export function json(method: string, body?: unknown): RequestInit {
  if (body === undefined) return { method };
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

async function readOutcome<T>(
  response: Response,
  isRead: boolean,
  method: string,
): Promise<Outcome<T>> {
  // HEAD is bodyless by contract even when the server returns 200. A 204 or
  // 205 is likewise a confirmed empty response, not a JSON protocol failure.
  if (method === "HEAD" || response.status === 204 || response.status === 205) {
    return { kind: "success", data: null as T, status: response.status };
  }
  const envelope = record(await response.json().catch(() => undefined));
  if (!response.ok || envelope?.["success"] === false) {
    const error = record(envelope?.["error"]);
    const message = error?.["message"] ?? envelope?.["message"];
    return {
      kind: "failure",
      error: {
        kind: "http",
        status: response.status,
        code: typeof error?.["code"] === "string" ? error["code"] : undefined,
        retryAfter: response.headers.get("Retry-After") ?? undefined,
        message:
          typeof message === "string"
            ? message
            : `Request failed (${response.status}).`,
      },
    };
  }
  if (
    envelope?.["success"] !== true ||
    !("data" in envelope || "payload" in envelope)
  ) {
    return {
      kind: "failure",
      error: {
        kind: isRead ? "protocol" : "ambiguous",
        message: isRead
          ? "The server returned an unexpected response."
          : "The server returned an unexpected response after the command was submitted. Check its current status before trying again.",
      },
    };
  }
  return {
    kind: "success",
    data: ("data" in envelope ? envelope["data"] : envelope["payload"]) as T,
    status: response.status,
  };
}

export function requestEffect<T>(path: string, options: RequestInit = {}) {
  const method = options.method ?? "GET";
  const request = Effect.scoped(
    Effect.gen(function* () {
      const requestController = new AbortController();
      yield* Effect.addFinalizer(() =>
        Effect.sync(() => requestController.abort()),
      );
      return yield* Effect.tryPromise({
        try: async (signal) => {
          if (!path.startsWith("/api/v2/")) {
            return {
              kind: "failure",
              error: {
                kind: "protocol",
                message: "Invalid request destination.",
              },
            } as const;
          }
          const signals = [signal, requestController.signal];
          if (options.signal) signals.push(options.signal);
          const response = await fetchConsole(path, {
            ...options,
            signal: AbortSignal.any(signals),
            redirect: "error",
            cache: "no-store",
          });
          return readOutcome<T>(
            response,
            method === "GET" || method === "HEAD",
            method,
          );
        },
        catch: (cause): ApiFailure => {
          if (cause instanceof DOMException && cause.name === "AbortError") {
            if (method === "GET" || method === "HEAD") return cancelled.error;
            return {
              kind: "ambiguous",
              message:
                "The request was stopped before its result was confirmed. Check its current status before trying again.",
            };
          }
          if (method !== "GET" && method !== "HEAD") {
            return {
              kind: "ambiguous",
              message:
                "The connection ended before the change was confirmed. Check its current status before trying again.",
            };
          }
          return {
            kind: "transport",
            message: "The service could not be reached. Try again in a moment.",
          };
        },
      });
    }),
  );
  return Effect.match(request, {
    onFailure: (error) => ({ kind: "failure", error }) as const,
    onSuccess: (outcome) => outcome,
  });
}

// Session establishment and revalidation own their own 401 outcomes.
const sessionEntry =
  /^\/api\/v2\/auth\/(?:me|login|logout|refresh|register|verify-email|resend-verification|forgot-password|reset-password|oauth\/[^/]+\/authorize)(?:\?|$)/;

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
): Promise<Outcome<T>> {
  const outcome: Outcome<T> = await Effect.runPromise(
    requestEffect<T>(path, options),
  );
  if (
    outcome.kind === "failure" &&
    outcome.error.status === 401 &&
    !options.signal?.aborted &&
    !sessionEntry.test(path) &&
    typeof window !== "undefined"
  ) {
    window.dispatchEvent(new Event("auth:expired"));
  }
  return outcome;
}

export async function apiRequestDecoded<
  S extends Schema.ConstraintDecoder<unknown>,
>(
  path: string,
  schema: S,
  options: RequestInit = {},
): Promise<Outcome<S["Type"]>> {
  const outcome = await apiRequest<unknown>(path, options);
  if (outcome.kind === "failure") return outcome;

  const decoded = Schema.decodeUnknownResult(schema)(outcome.data);
  if (Result.isSuccess(decoded)) return { ...outcome, data: decoded.success };
  return {
    kind: "failure",
    error: {
      kind:
        options.method && options.method !== "GET" && options.method !== "HEAD"
          ? "ambiguous"
          : "protocol",
      message:
        options.method && options.method !== "GET" && options.method !== "HEAD"
          ? "The server returned an unexpected response after the command was submitted. Check its current status before trying again."
          : "The server returned an unexpected response.",
    },
  };
}
