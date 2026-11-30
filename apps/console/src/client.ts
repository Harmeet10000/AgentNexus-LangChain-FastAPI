import { HttpAgent } from "@ag-ui/client";
import { getActiveTenantId } from "./api";

export const AGUI_RUN_ENDPOINT = "/api/v2/agent-saul/agui/runs";

export type PlanStepPayload = {
  step_id: string;
  action:
    | "search_precedents"
    | "extract_clauses"
    | "risk_analysis"
    | "compliance_check"
    | "summarize";
  description: string;
  input_keys: string[];
  depends_on: string[];
};

export type DecisionPayload =
  | {
      action: "approve" | "reject";
      feedback?: string;
    }
  | {
      action: "modify";
      modified_plan: PlanStepPayload[];
      feedback?: string;
    }
  | {
      action: "approve" | "reject";
      feedback?: string;
      overrides: {
        finding_id: string;
        clause_id: string;
        original_label: string;
        override_label:
          | "low"
          | "medium"
          | "high"
          | "critical"
          | "compliant"
          | "non_compliant"
          | "not_assessable"
          | "supported"
          | "partial"
          | "contradicted"
          | "unsupported";
        reason_code: string;
        comment?: string;
      }[];
    }
  | { feedback: string };

function translateResumePayload(requestInit: RequestInit): RequestInit {
  if (typeof requestInit.body !== "string") return requestInit;
  let input: unknown;
  try {
    input = JSON.parse(requestInit.body);
  } catch {
    return requestInit;
  }
  if (!input || typeof input !== "object" || !("resume" in input))
    return requestInit;
  const run = input as { resume?: unknown[] };
  if (!Array.isArray(run.resume)) return requestInit;
  const resume = run.resume.map((entry) => {
    if (!entry || typeof entry !== "object") return entry;
    const answer = entry as Record<string, unknown>;
    return {
      interruptId: answer.interruptId,
      value: answer.payload,
    };
  });
  return { ...requestInit, body: JSON.stringify({ ...run, resume }) };
}

export function createRunAgent(): HttpAgent {
  return new HttpAgent({
    url: new URL(AGUI_RUN_ENDPOINT, window.location.origin).href,
    headers: { "X-Agent-Console": "1" },
    fetch: async (url, requestInit) => {
      const translated = translateResumePayload(requestInit);
      const headers = new Headers(translated.headers);
      const tenantId = getActiveTenantId();
      if (tenantId) headers.set("X-Tenant-Id", tenantId);
      const response = await fetch(url, {
        ...translated,
        headers,
        credentials: "include",
      });
      if (response.status === 401)
        window.dispatchEvent(new Event("auth:expired"));
      else if (response.status === 403)
        window.dispatchEvent(new Event("auth:forbidden"));
      return response;
    },
  });
}
