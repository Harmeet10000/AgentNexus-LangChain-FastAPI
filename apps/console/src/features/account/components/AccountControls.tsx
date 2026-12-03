import {
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type ReactNode,
} from "react";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import { subscribeToTenantChanged } from "../../../lib/http/tenantContext";
import { Button } from "../../../components/ui/button";
import { apiRequest } from "../../../lib/http/outcome";

type Feedback =
  | { kind: "idle" }
  | { kind: "pending" }
  | { kind: "success"; message: string }
  | { kind: "failure"; message: string };

type Read<T> =
  | { kind: "loading" }
  | { kind: "ready"; data: T }
  | { kind: "failure"; message: string };

type CommandResult<T> =
  { kind: "success"; data: T } | { kind: "failure"; message: string };

export async function call<T>(
  path: string,
  signal: AbortSignal,
  options?: RequestInit,
  schema?: Schema.ConstraintDecoder<T>,
): Promise<CommandResult<T>> {
  const outcome = await apiRequest<unknown>(path, { ...options, signal });
  if (outcome.kind !== "success")
    return { kind: "failure", message: outcome.error.message };
  if (!schema) return { kind: "success", data: outcome.data as T };
  const decoded = Schema.decodeUnknownResult(schema)(outcome.data);
  if (Result.isFailure(decoded))
    return {
      kind: "failure",
      message: "The server returned an unexpected response.",
    };
  return { kind: "success", data: decoded.success };
}

export function useAccountRead<T>(
  path: string,
  schema: Schema.ConstraintDecoder<T>,
  revision = 0,
): Read<T> {
  const [authority, advanceAuthority] = useState(0);
  const [observed, setObserved] = useState<{
    path: string;
    revision: number;
    authority: number;
    value: Read<T>;
  }>();
  useEffect(() => {
    const controller = new AbortController();
    const invalidate = () => {
      controller.abort();
      advanceAuthority((version) => version + 1);
    };
    const unsubscribe = subscribeToTenantChanged(invalidate);
    window.addEventListener("workspace:identity-changed", invalidate);
    void call(path, controller.signal, undefined, schema).then((result) => {
      if (controller.signal.aborted) return;
      setObserved({
        path,
        revision,
        authority,
        value:
          result.kind === "success"
            ? { kind: "ready", data: result.data }
            : result,
      });
    });
    return () => {
      controller.abort();
      unsubscribe();
      window.removeEventListener("workspace:identity-changed", invalidate);
    };
  }, [path, revision, authority, schema]);
  if (
    observed?.path === path &&
    observed.revision === revision &&
    observed.authority === authority
  )
    return observed.value;
  return { kind: "loading" };
}

export function useAccountCommand() {
  const attempt = useRef<AbortController | null>(null);
  const [state, setState] = useState<Feedback>({ kind: "idle" });
  useEffect(() => {
    const reset = () => {
      attempt.current?.abort();
      attempt.current = null;
      setState({ kind: "idle" });
    };
    const unsubscribe = subscribeToTenantChanged(reset);
    window.addEventListener("workspace:identity-changed", reset);
    return () => {
      unsubscribe();
      window.removeEventListener("workspace:identity-changed", reset);
      attempt.current?.abort();
      attempt.current = null;
    };
  }, []);
  async function submit<T>(
    perform: (signal: AbortSignal) => Promise<CommandResult<T>>,
    completed: (data: T) => string,
  ) {
    if (attempt.current) return;
    const controller = new AbortController();
    attempt.current = controller;
    setState({ kind: "pending" });
    try {
      const outcome = await perform(controller.signal);
      if (controller.signal.aborted) return;
      setState(
        outcome.kind === "success"
          ? { kind: "success", message: completed(outcome.data) }
          : outcome,
      );
    } catch {
      if (!controller.signal.aborted) {
        setState({
          kind: "failure",
          message:
            "The request could not be confirmed. Check the current state before trying again.",
        });
      }
    } finally {
      if (attempt.current === controller) attempt.current = null;
    }
  }
  function clear() {
    setState({ kind: "idle" });
  }
  return { state, submit, clear, pending: state.kind === "pending" };
}

export function Status({ state }: { state: Feedback }) {
  if (state.kind === "idle") return null;
  if (state.kind === "pending")
    return (
      <p role="status" className="text-sm text-slate-500">
        Working on your request…
      </p>
    );
  return (
    <p
      role={state.kind === "failure" ? "alert" : "status"}
      className={
        state.kind === "failure"
          ? "text-sm text-rose-700"
          : "text-sm text-emerald-800"
      }
    >
      {state.message}
    </p>
  );
}

export function ReadStatus<T>({
  state,
  retry,
}: {
  state: Read<T>;
  retry?: () => void;
}) {
  if (state.kind === "ready") return null;
  if (state.kind === "loading")
    return (
      <p role="status" className="text-sm text-slate-500">
        Loading…
      </p>
    );
  return (
    <div className="space-y-2">
      <p role="alert" className="text-sm text-rose-700">
        {state.message}
      </p>
      {retry && (
        <Button type="button" onClick={retry}>
          Retry
        </Button>
      )}
    </div>
  );
}

export function Form({
  onSubmit,
  children,
}: {
  onSubmit: (data: FormData, form: HTMLFormElement) => void;
  children: ReactNode;
}) {
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    onSubmit(new FormData(event.currentTarget), event.currentTarget);
  }
  return (
    <form className="grid max-w-xl gap-4" onSubmit={submit}>
      {children}
    </form>
  );
}

export const value = (data: FormData, name: string) =>
  String(data.get(name) ?? "");
export function ConfirmAction({
  title,
  description,
  onConfirm,
  children,
  disabled = false,
  destructive = false,
}: {
  title: string;
  description: string;
  onConfirm: () => void;
  children?: ReactNode;
  disabled?: boolean;
  destructive?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const trigger = useRef<HTMLSpanElement>(null);
  function close() {
    setOpen(false);
    requestAnimationFrame(() =>
      trigger.current?.querySelector("button")?.focus(),
    );
  }
  return (
    <div className="grid gap-2">
      <span ref={trigger}>
        <Button
          type="button"
          variant={destructive ? "destructive" : "outline"}
          size="sm"
          disabled={disabled || open}
          aria-expanded={open}
          onClick={() => setOpen(true)}
        >
          {title}
        </Button>
      </span>
      {open && (
        <div
          className="grid gap-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm"
          role="group"
          aria-label={`Confirm ${title.toLowerCase()}`}
        >
          <p>{description}</p>
          {children}
          <div className="flex flex-wrap gap-2">
            <Button
              type="button"
              size="sm"
              autoFocus
              variant={destructive ? "destructive" : "default"}
              disabled={disabled}
              onClick={() => {
                close();
                onConfirm();
              }}
            >
              Confirm
            </Button>
            <Button type="button" size="sm" variant="outline" onClick={close}>
              Cancel
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}

export function useRevision() {
  const [revision, setRevision] = useState(0);
  return [revision, () => setRevision((value) => value + 1)] as const;
}
