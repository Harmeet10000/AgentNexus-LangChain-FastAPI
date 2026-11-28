import type { BaseEvent } from "@ag-ui/core";

export type RunStatus =
  | "ready"
  | "starting"
  | "running"
  | "completed"
  | "waiting"
  | "failed"
  | "cancelled";

export type ProgressState = {
  activeNode: string | null;
  completedSteps: string[];
  activities: string[];
  status: RunStatus;
};

export const initialProgress: ProgressState = {
  activeNode: null,
  completedSteps: [],
  activities: [],
  status: "ready",
};

function unique(values: string[]): string[] {
  return [...new Set(values)];
}

function eventName(event: BaseEvent): string | null {
  const data = event as BaseEvent & {
    stepName?: string;
    stepId?: string;
    activityType?: string;
    activityId?: string;
    status?: string;
  };
  return (
    data.stepName ?? data.stepId ?? data.activityType ?? data.activityId ?? null
  );
}

function stateStatus(value: unknown): RunStatus | null {
  if (typeof value !== "string") return null;
  if (
    [
      "waiting",
      "pending_review",
      "awaiting_review",
      "plan_approval",
      "human_review_required",
    ].includes(value)
  )
    return "waiting";
  if (["completed", "complete", "success", "succeeded"].includes(value))
    return "completed";
  if (["failed", "error"].includes(value)) return "failed";
  if (["cancelled", "canceled"].includes(value)) return "cancelled";
  if (
    ["running", "planning", "researching", "reviewing", "analyzing"].includes(
      value,
    )
  )
    return "running";
  return null;
}

export function reduceProgress(
  state: ProgressState,
  event: BaseEvent,
): ProgressState {
  const name = eventName(event);
  switch (event.type) {
    case "RUN_STARTED":
      return { ...state, status: "running" };
    case "STEP_STARTED":
      return { ...state, status: "running", activeNode: name };
    case "STEP_FINISHED":
      return {
        ...state,
        activeNode: state.activeNode === name ? null : state.activeNode,
        completedSteps: name
          ? unique([...state.completedSteps, name])
          : state.completedSteps,
      };
    case "ACTIVITY_DELTA":
    case "ACTIVITY_SNAPSHOT":
      return {
        ...state,
        activities: name
          ? unique([...state.activities, name])
          : state.activities,
      };
    case "STATE_SNAPSHOT": {
      const snapshot = (
        event as BaseEvent & { snapshot?: { status?: unknown } }
      ).snapshot;
      return {
        ...state,
        status: stateStatus(snapshot?.status) ?? state.status,
      };
    }
    case "STATE_DELTA": {
      const operations =
        (
          event as BaseEvent & {
            delta?: Array<{ path?: string; value?: unknown }>;
          }
        ).delta ?? [];
      const operation = operations.find((item) => item.path === "/status");
      return operation
        ? { ...state, status: stateStatus(operation.value) ?? state.status }
        : state;
    }
    case "RUN_FINISHED": {
      const outcome = (event as BaseEvent & { outcome?: { type?: string } })
        .outcome?.type;
      return {
        ...state,
        activeNode: null,
        activities: [],
        status:
          outcome === "interrupt"
            ? "waiting"
            : outcome === "success"
              ? "completed"
              : "cancelled",
      };
    }
    case "RUN_ERROR":
      return { ...state, activeNode: null, activities: [], status: "failed" };
    default:
      return state;
  }
}

export function safeStatusLabel(status: RunStatus): string {
  const labels: Record<RunStatus, string> = {
    ready: "Ready to review",
    starting: "Preparing review",
    running: "Analysis in progress",
    completed: "Run complete",
    waiting: "Waiting for reviewer",
    failed: "Run needs attention",
    cancelled: "Run paused",
  };
  return labels[status];
}

export function humanizeNode(node: string | null): string {
  return node
    ? node
        .replaceAll("_", " ")
        .replace(/\b\w/g, (letter) => letter.toUpperCase())
    : "Preparing next step";
}
