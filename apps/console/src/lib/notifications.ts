import type { Outcome } from "./http/outcome";
import { toast } from "sonner";

type SearchFeedbackReceipt = {
  signal_id: string;
  status: "pending_review" | "reviewed";
};

type SearchFeedbackNotification =
  | {
      attemptId: string;
      source: "search-feedback";
      outcome: "confirmed" | "transient-failure";
    }
  | {
      attemptId: string;
      source: "agent-saul";
      outcome: "confirmed" | "transient-failure";
    };

type AgentPhaseOutcome =
  | { kind: "waiting" }
  | { kind: "completed" | "cancelled" }
  | { kind: "unconfirmed" }
  | { kind: "failed"; retryable: boolean };

const recentNotifications = new Set<string>();
const MAX_RECENT_NOTIFICATIONS = 256;

export function notifySearchFeedbackOutcome(
  attemptId: string,
  outcome: Outcome<SearchFeedbackReceipt>,
) {
  let notification: SearchFeedbackNotification | undefined;
  if (outcome.kind === "success") {
    notification = {
      attemptId,
      source: "search-feedback",
      outcome: "confirmed",
    };
  } else if (outcome.error.kind === "http" && outcome.error.status === 429) {
    notification = {
      attemptId,
      source: "search-feedback",
      outcome: "transient-failure",
    };
  }
  showNotification(notification);
}

export function notifyAgentPhaseOutcome(
  attemptId: string,
  outcome: AgentPhaseOutcome,
) {
  let notification: SearchFeedbackNotification | undefined;
  if (outcome.kind === "completed") {
    notification = {
      attemptId,
      source: "agent-saul",
      outcome: "confirmed",
    };
  } else if (outcome.kind === "failed" && outcome.retryable) {
    notification = {
      attemptId,
      source: "agent-saul",
      outcome: "transient-failure",
    };
  }
  showNotification(notification);
}

function showNotification(
  notification: SearchFeedbackNotification | undefined,
) {
  if (!notification) return;

  const id = `${notification.source}:${notification.attemptId}:${notification.outcome}`;
  if (recentNotifications.has(id)) return;
  recentNotifications.add(id);
  if (recentNotifications.size > MAX_RECENT_NOTIFICATIONS) {
    const oldest = recentNotifications.values().next().value;
    if (oldest) recentNotifications.delete(oldest);
  }

  if (notification.source === "search-feedback") {
    if (notification.outcome === "confirmed") {
      toast.success("Feedback submitted for review.", { id });
    } else {
      toast.error("The feedback service is busy. Please try again later.", {
        id,
      });
    }
  } else if (notification.outcome === "confirmed") {
    toast.success("Agent Saul completed this review phase.", { id });
  } else {
    toast.error(
      "Agent Saul hit a temporary issue. Check the session before retrying.",
      { id },
    );
  }
}

export function clearNotifications() {
  recentNotifications.clear();
  toast.dismiss();
}
