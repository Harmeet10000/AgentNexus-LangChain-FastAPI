import { useCallback, useEffect, useRef, useState } from "react";
import { subscribeToTenantChanged } from "../lib/http/tenantContext";
import {
  apiRequest,
  apiRequestDecoded,
  cancelled,
  type Outcome,
} from "../lib/http/outcome";
import type * as Schema from "effect/Schema";

export type OperationState<T = unknown> =
  { kind: "idle" } | { kind: "pending" } | Outcome<T>;

const idle = { kind: "idle" } as const;

function useAttemptState<T>() {
  const [state, setState] = useState<OperationState<T>>(idle);
  const attempt = useRef<AbortController | null>(null);
  const reset = useCallback(() => {
    const active = attempt.current;
    attempt.current = null;
    active?.abort();
    setState(idle);
  }, []);

  useEffect(() => {
    const unsubscribe = subscribeToTenantChanged(reset);
    const clear = () => reset();
    window.addEventListener("workspace:identity-changed", clear);
    return () => {
      unsubscribe();
      window.removeEventListener("workspace:identity-changed", clear);
      const active = attempt.current;
      attempt.current = null;
      active?.abort();
    };
  }, [reset]);

  const execute = useCallback(
    async <U extends T = T>(
      path: string,
      options: RequestInit,
      request: (path: string, options: RequestInit) => Promise<Outcome<U>>,
    ): Promise<Outcome<U>> => {
      const isRead =
        !options.method ||
        options.method === "GET" ||
        options.method === "HEAD";
      if (attempt.current && !isRead) {
        return {
          kind: "failure",
          error: { kind: "busy", message: "A request is already in progress." },
        };
      }
      attempt.current?.abort();
      const controller = new AbortController();
      attempt.current = controller;
      setState({ kind: "pending" });
      const signal = options.signal
        ? AbortSignal.any([controller.signal, options.signal])
        : controller.signal;
      const outcome = await request(path, { ...options, signal });
      if (attempt.current !== controller) return cancelled;
      attempt.current = null;
      if (signal.aborted) {
        setState(idle);
        return cancelled;
      }
      setState(outcome);
      return outcome;
    },
    [],
  );

  return { state, execute, reset };
}

export function useOperation() {
  const { state, execute, reset } = useAttemptState<unknown>();
  const run = useCallback(
    <T>(path: string, options: RequestInit = {}): Promise<Outcome<T>> =>
      execute(path, options, (requestPath, requestOptions) =>
        apiRequest<T>(requestPath, requestOptions),
      ),
    [execute],
  );
  return { state, run, reset };
}

export function useDecodedOperation<T>() {
  const { state, execute, reset } = useAttemptState<T>();
  const runDecoded = useCallback(
    (
      path: string,
      schema: Schema.ConstraintDecoder<T>,
      options: RequestInit = {},
    ): Promise<Outcome<T>> =>
      execute(path, options, (requestPath, requestOptions) =>
        apiRequestDecoded(requestPath, schema, requestOptions),
      ),
    [execute],
  );
  return { state, runDecoded, reset };
}
