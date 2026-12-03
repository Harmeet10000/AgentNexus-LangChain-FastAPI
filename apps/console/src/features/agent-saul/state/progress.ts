import type { BaseEvent } from "@ag-ui/core";

export type RunStatus =
  | "ready"
  | "starting"
  | "running"
  | "completed"
  | "waiting"
  | "failed"
  | "cancelled"
  | "cancelling"
  | "unconfirmed";

export type ProgressState = {
  activeStage:
    | "preparing"
    | "reviewing"
    | "waiting"
    | "checking"
    | "complete"
    | "failed"
    | "cancelled";
  completedStepCount: number;
  activityObserved: boolean;
  unknownEventCount: number;
  status: RunStatus;
};

export const initialProgress: ProgressState = {
  activeStage: "preparing",
  completedStepCount: 0,
  activityObserved: false,
  unknownEventCount: 0,
  status: "ready",
};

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
  switch (event.type) {
    case "RUN_STARTED":
      return { ...state, activeStage: "reviewing", status: "running" };
    case "STEP_STARTED":
      return { ...state, activeStage: "reviewing", status: "running" };
    case "STEP_FINISHED":
      return {
        ...state,
        completedStepCount: state.completedStepCount + 1,
      };
    case "ACTIVITY_DELTA":
    case "ACTIVITY_SNAPSHOT":
      return {
        ...state,
        activityObserved: true,
      };
    case "STATE_SNAPSHOT": {
      const snapshot = (
        event as BaseEvent & { snapshot?: { status?: unknown } }
      ).snapshot;
      return {
        ...state,
        ...statusProgress(stateStatus(snapshot?.status), state),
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
        ? { ...state, ...statusProgress(stateStatus(operation.value), state) }
        : state;
    }
    case "RUN_FINISHED": {
      const outcome = (event as BaseEvent & { outcome?: { type?: string } })
        .outcome?.type;
      return {
        ...state,
        status:
          outcome === "interrupt"
            ? "waiting"
            : outcome === "success"
              ? "completed"
              : "cancelled",
        activeStage:
          outcome === "interrupt"
            ? "waiting"
            : outcome === "success"
              ? "complete"
              : "cancelled",
      };
    }
    case "RUN_ERROR":
      return { ...state, activeStage: "failed", status: "failed" };
    default:
      if (
        [
          "TEXT_MESSAGE_START",
          "TEXT_MESSAGE_CONTENT",
          "TEXT_MESSAGE_END",
          "MESSAGES_SNAPSHOT",
          "RAW",
          "CUSTOM",
          "STEP_FINISHED",
        ].includes(event.type)
      )
        return state;
      return { ...state, unknownEventCount: state.unknownEventCount + 1 };
  }
}

function statusProgress(
  status: RunStatus | null,
  state: ProgressState,
): Pick<ProgressState, "activeStage" | "status"> {
  if (status === null)
    return { activeStage: state.activeStage, status: state.status };
  if (status === "waiting") return { activeStage: "waiting", status };
  if (status === "completed")
    return { activeStage: state.activeStage, status: state.status };
  if (status === "failed") return { activeStage: "failed", status };
  if (status === "cancelled") return { activeStage: "cancelled", status };
  return { activeStage: "reviewing", status };
}

export function safeStatusLabel(status: RunStatus): string {
  const labels: Record<RunStatus, string> = {
    ready: "Ready to review",
    starting: "Preparing review",
    running: "Analysis in progress",
    completed: "Run complete",
    waiting: "Waiting for reviewer",
    failed: "Run needs attention",
    cancelled: "Run cancelled",
    cancelling: "Cancellation requested",
    unconfirmed: "Run outcome unconfirmed",
  };
  return labels[status];
}

export function safeStageLabel(stage: ProgressState["activeStage"]): string {
  const labels: Record<ProgressState["activeStage"], string> = {
    preparing: "Preparing review",
    reviewing: "Review in progress",
    waiting: "Waiting for reviewer input",
    checking: "Checking run status",
    complete: "Run completed",
    failed: "Run needs attention",
    cancelled: "Run cancelled",
  };
  return labels[stage];
}
