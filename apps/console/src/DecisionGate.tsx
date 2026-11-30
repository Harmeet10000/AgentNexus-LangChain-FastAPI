import { useState } from "react";
import type { Interrupt } from "@ag-ui/core";
import type { DecisionPayload, PlanStepPayload } from "./client";
import { LiveAnnouncement } from "./LiveAnnouncement";

type Step = PlanStepPayload;
type OverrideLabel =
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
type Finding = {
  finding_id: string;
  clause_id: string;
  original_label: string;
  override_label: OverrideLabel;
  reason_code: string;
  reason_max_length: number;
  comment?: string;
  evidence_handles: string[];
  allowed_override_outcomes: string[];
  category: string;
  support_status: string;
};
type FindingContext = {
  findingId: string;
  category: string;
  clauseId?: string;
  originalLabel: string;
  supportStatus: string;
  evidenceHandles: { evidenceId: string }[];
  allowedOverrideOutcomes: string[];
  reasonRequired: true;
  reasonMinLength: 1;
  reasonMaxLength: number;
};
type PlanContextStep = {
  stepId: string;
  action: PlanStepPayload["action"];
  description: string;
  inputKeys: string[];
  dependsOn: string[];
};
type DecisionContext = {
  type?: string;
  planId?: string;
  version?: number;
  editableFields?: string[];
  steps?: PlanContextStep[];
  findings?: FindingContext[];
  operation?: string;
  destination?: string | null;
  question?: string;
  responseMaxLength?: number;
};
type Schema = {
  type?: string;
  required?: string[];
  properties?: Record<string, Schema>;
  items?: Schema;
  enum?: unknown[];
  minLength?: number;
  maxLength?: number;
  minItems?: number;
  maxItems?: number;
  anyOf?: Schema[];
  allOf?: Schema[];
  if?: Schema;
  then?: Schema;
  const?: unknown;
  additionalProperties?: boolean;
  $ref?: string;
  $defs?: Record<string, Schema>;
  definitions?: Record<string, Schema>;
};

function validate(
  value: unknown,
  schema: Schema,
  path = "response",
  root: Schema = schema,
): string[] {
  const errors: string[] = [];
  if (schema.$ref) {
    const key = schema.$ref.split("/").at(-1);
    const target = key ? (root.$defs ?? root.definitions)?.[key] : undefined;
    return target
      ? validate(value, target, path, root)
      : [`${path} schema could not be resolved.`];
  }
  if (
    schema.anyOf &&
    !schema.anyOf.some(
      (branch) => validate(value, branch, path, root).length === 0,
    )
  )
    errors.push(`${path} does not match an allowed schema.`);
  for (const branch of schema.allOf ?? [])
    errors.push(...validate(value, branch, path, root));
  if (
    schema.if &&
    validate(value, schema.if, path, root).length === 0 &&
    schema.then
  )
    errors.push(...validate(value, schema.then, path, root));
  if (schema.const !== undefined && schema.const !== value)
    errors.push(`${path} has an unsupported value.`);
  if (schema.type === "object") {
    if (!value || typeof value !== "object" || Array.isArray(value))
      return [`${path} must be an object.`];
    const object = value as Record<string, unknown>;
    for (const key of schema.required ?? [])
      if (!(key in object)) errors.push(`${key} is required.`);
    if (schema.additionalProperties === false && schema.properties) {
      for (const key of Object.keys(object))
        if (!(key in schema.properties)) errors.push(`${key} is not allowed.`);
    }
    for (const [key, child] of Object.entries(schema.properties ?? {}))
      if (key in object)
        errors.push(...validate(object[key], child, key, root));
  } else if (schema.type === "array") {
    if (!Array.isArray(value)) return [`${path} must be a list.`];
    if (schema.minItems !== undefined && value.length < schema.minItems)
      errors.push(`${path} needs at least ${schema.minItems} item(s).`);
    if (schema.maxItems !== undefined && value.length > schema.maxItems)
      errors.push(`${path} allows at most ${schema.maxItems} item(s).`);
    if (schema.items)
      value.forEach((item, index) =>
        errors.push(
          ...validate(item, schema.items!, `${path}[${index}]`, root),
        ),
      );
  } else if (schema.type === "string") {
    if (typeof value !== "string") return [`${path} must be text.`];
    if (schema.minLength !== undefined && value.length < schema.minLength)
      errors.push(`${path} is too short.`);
    if (schema.maxLength !== undefined && value.length > schema.maxLength)
      errors.push(`${path} is too long.`);
  }
  if (schema.enum && !schema.enum.some((item) => item === value))
    errors.push(`${path} has an unsupported value.`);
  return errors;
}

function decisionContext(interrupt: Interrupt): DecisionContext | undefined {
  const metadata = interrupt.metadata as Record<string, unknown> | undefined;
  const context = metadata?.decisionContext;
  return context && typeof context === "object"
    ? (context as DecisionContext)
    : undefined;
}

function initialSteps(context: DecisionContext | undefined): Step[] {
  return (
    context?.type === "plan_approval" && Array.isArray(context.steps)
      ? context.steps
      : []
  ).map((step) => ({
    step_id: step.stepId,
    action: step.action,
    description: step.description,
    input_keys: step.inputKeys,
    depends_on: step.dependsOn,
  }));
}

function initialFindings(context: DecisionContext | undefined): Finding[] {
  if (context?.type !== "human_review_required" || !context.findings) return [];
  return context.findings.map((finding) => ({
    finding_id: finding.findingId,
    clause_id: finding.clauseId ?? finding.findingId,
    original_label: finding.originalLabel,
    override_label: finding.originalLabel as OverrideLabel,
    reason_code: "",
    reason_max_length: finding.reasonMaxLength,
    evidence_handles: finding.evidenceHandles.map(
      (handle) => handle.evidenceId,
    ),
    allowed_override_outcomes: finding.allowedOverrideOutcomes,
    category: finding.category,
    support_status: finding.supportStatus,
  }));
}

export function DecisionGate({
  interrupt,
  busy,
  onSubmit,
}: {
  interrupt: Interrupt;
  busy: boolean;
  onSubmit(value: DecisionPayload): Promise<void>;
}) {
  const context = decisionContext(interrupt);
  const [steps, setSteps] = useState(() => initialSteps(context));
  const [feedback, setFeedback] = useState("");
  const [answer, setAnswer] = useState("");
  const [findings, setFindings] = useState<Finding[]>(() =>
    initialFindings(context),
  );
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const schema = (interrupt.responseSchema ?? {}) as Schema;
  const reason = interrupt.reason;

  async function submit(value: DecisionPayload) {
    const errors = validate(value, schema);
    if (errors.length) {
      setError(errors.join(" "));
      return;
    }
    setError("");
    setPending(true);
    try {
      await onSubmit(value);
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : "Decision could not be sent.",
      );
    } finally {
      setPending(false);
    }
  }

  const disabled = busy || pending;
  return (
    <section
      aria-labelledby={`decision-title-${interrupt.id}`}
      className="mt-4 rounded-xl border border-amber/40 bg-[#fffaf0] p-4"
    >
      <h3
        id={`decision-title-${interrupt.id}`}
        data-decision-heading
        tabIndex={-1}
        className="font-semibold focus-visible:outline-forest"
      >
        Reviewer decision: {reason.replaceAll("_", " ")}
      </h3>
      <p className="mt-2 whitespace-pre-wrap text-sm leading-6">
        {context?.type === "clarification_needed"
          ? (context.question ?? interrupt.message)
          : interrupt.message}
      </p>

      {reason === "plan_approval" && (
        <div className="mt-4 space-y-3" aria-busy={disabled}>
          <h4 className="text-sm font-semibold">Proposed steps</h4>
          {context?.planId && (
            <p className="text-xs text-muted">
              Plan {context.planId} · version {context.version ?? 1}. Editable
              fields:{" "}
              {(context.editableFields ?? ["action", "description"]).join(", ")}
              .
            </p>
          )}
          {steps.length === 0 && (
            <p className="text-sm text-muted">
              The server did not include structured plan steps. Add the complete
              plan before choosing “Modify and approve.”
            </p>
          )}
          {steps.map((step, index) => (
            <fieldset
              key={index}
              className="grid gap-2 rounded-lg border border-line p-3 md:grid-cols-[1fr_2fr_auto]"
            >
              <legend className="sr-only">Plan step {index + 1}</legend>
              <label className="text-xs font-medium">
                Action
                <select
                  value={step.action}
                  disabled={disabled}
                  onChange={(event) =>
                    setSteps((current) =>
                      current.map((item, slot) =>
                        slot === index
                          ? {
                              ...item,
                              action: event.target
                                .value as PlanStepPayload["action"],
                            }
                          : item,
                      ),
                    )
                  }
                  className="mt-1 w-full rounded border-line text-sm"
                >
                  <option value="search_precedents">Search precedents</option>
                  <option value="extract_clauses">Extract clauses</option>
                  <option value="risk_analysis">Risk analysis</option>
                  <option value="compliance_check">Compliance check</option>
                  <option value="summarize">Summarize</option>
                </select>
              </label>
              <label className="text-xs font-medium">
                Description
                <input
                  value={step.description}
                  disabled={disabled}
                  onChange={(event) =>
                    setSteps((current) =>
                      current.map((item, slot) =>
                        slot === index
                          ? { ...item, description: event.target.value }
                          : item,
                      ),
                    )
                  }
                  className="mt-1 w-full rounded border-line text-sm"
                />
              </label>
              <div className="flex items-end gap-1">
                <button
                  type="button"
                  aria-label={`Move step ${index + 1} up`}
                  disabled={disabled || index === 0}
                  onClick={() =>
                    setSteps((current) => {
                      const next = [...current];
                      [next[index - 1], next[index]] = [
                        next[index],
                        next[index - 1],
                      ];
                      return next;
                    })
                  }
                  className="min-h-9 rounded border px-2"
                >
                  ↑
                </button>
                <button
                  type="button"
                  aria-label={`Move step ${index + 1} down`}
                  disabled={disabled || index === steps.length - 1}
                  onClick={() =>
                    setSteps((current) => {
                      const next = [...current];
                      [next[index + 1], next[index]] = [
                        next[index],
                        next[index + 1],
                      ];
                      return next;
                    })
                  }
                  className="min-h-9 rounded border px-2"
                >
                  ↓
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setSteps((current) =>
                      current.filter((_, slot) => slot !== index),
                    )
                  }
                  disabled={disabled}
                  className="min-h-9 rounded border px-2 text-sm"
                >
                  Remove
                </button>
              </div>
            </fieldset>
          ))}
          <button
            type="button"
            disabled={disabled}
            onClick={() =>
              setSteps((current) => [
                ...current,
                {
                  step_id: crypto.randomUUID(),
                  action: "summarize",
                  description: "",
                  input_keys: [],
                  depends_on: [],
                },
              ])
            }
            className="min-h-10 rounded border border-line px-3 text-sm font-medium"
          >
            Add step
          </button>
          <label className="block text-sm font-medium">
            Feedback (required to reject)
            <textarea
              value={feedback}
              maxLength={8192}
              disabled={disabled}
              onChange={(event) => setFeedback(event.target.value)}
              rows={2}
              className="mt-1 w-full rounded-lg border-line"
            />
          </label>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={disabled}
              onClick={() => void submit({ action: "approve" })}
              className="decision-button"
            >
              Approve plan
            </button>
            <button
              type="button"
              disabled={disabled}
              onClick={() =>
                void submit({
                  action: "modify",
                  modified_plan: steps,
                  feedback: feedback || undefined,
                })
              }
              className="decision-button"
            >
              Modify and approve
            </button>
            <button
              type="button"
              disabled={disabled || !feedback.trim()}
              onClick={() => void submit({ action: "reject", feedback })}
              className="decision-button"
            >
              Reject with feedback
            </button>
          </div>
        </div>
      )}

      {reason === "human_review_required" && (
        <div className="mt-4 space-y-3" aria-busy={disabled}>
          <p className="text-sm text-muted">
            Review metadata and opaque evidence handles come from the server;
            evidence content is not copied into this decision.
          </p>
          {findings.map((finding, index) => (
            <fieldset
              key={finding.finding_id}
              className="grid gap-2 rounded-lg border border-line p-3 md:grid-cols-2"
            >
              <legend className="text-xs font-semibold">
                Finding {index + 1}: {finding.finding_id} ·{" "}
                {finding.original_label}
              </legend>
              <p className="text-xs text-muted md:col-span-2">
                {finding.category.replaceAll("_", " ")} · support:{" "}
                {finding.support_status}
              </p>
              <label className="text-xs">
                Clause ID
                <input
                  value={finding.clause_id}
                  disabled
                  className="mt-1 w-full rounded border-line text-sm"
                />
              </label>
              <div className="text-xs md:col-span-2">
                <p className="font-medium">Evidence handles</p>
                {finding.evidence_handles.length ? (
                  <ul className="mt-1 flex flex-wrap gap-2">
                    {finding.evidence_handles.map((handle) => (
                      <li
                        key={handle}
                        className="rounded bg-white px-2 py-1 font-mono"
                      >
                        {handle}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-1 text-muted">
                    No evidence handle was attached.
                  </p>
                )}
              </div>
              <label className="text-xs">
                Original label
                <input
                  value={finding.original_label}
                  disabled
                  className="mt-1 w-full rounded border-line text-sm"
                />
              </label>
              <label className="text-xs">
                Override label
                <select
                  value={finding.override_label}
                  disabled={disabled}
                  onChange={(event) =>
                    setFindings((current) =>
                      current.map((item, slot) =>
                        slot === index
                          ? {
                              ...item,
                              override_label: event.target
                                .value as OverrideLabel,
                            }
                          : item,
                      ),
                    )
                  }
                  className="mt-1 w-full rounded border-line text-sm"
                >
                  <option value={finding.original_label}>No change</option>
                  {finding.allowed_override_outcomes.map((outcome) => (
                    <option key={outcome} value={outcome}>
                      {outcome.replaceAll("_", " ")}
                    </option>
                  ))}
                </select>
              </label>
              <label className="text-xs">
                Reason code
                <input
                  value={finding.reason_code}
                  required
                  minLength={1}
                  maxLength={finding.reason_max_length}
                  disabled={disabled}
                  onChange={(event) =>
                    setFindings((current) =>
                      current.map((item, slot) =>
                        slot === index
                          ? { ...item, reason_code: event.target.value }
                          : item,
                      ),
                    )
                  }
                  className="mt-1 w-full rounded border-line text-sm"
                />
              </label>
              <label className="text-xs">
                Comment
                <input
                  value={finding.comment ?? ""}
                  disabled={disabled}
                  onChange={(event) =>
                    setFindings((current) =>
                      current.map((item, slot) =>
                        slot === index
                          ? { ...item, comment: event.target.value }
                          : item,
                      ),
                    )
                  }
                  className="mt-1 w-full rounded border-line text-sm"
                />
              </label>
            </fieldset>
          ))}
          <label className="block text-sm font-medium">
            Decision feedback
            <textarea
              value={feedback}
              maxLength={8192}
              disabled={disabled}
              onChange={(event) => setFeedback(event.target.value)}
              rows={2}
              className="mt-1 w-full rounded-lg border-line"
            />
          </label>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={disabled}
              onClick={() =>
                void submit({
                  action: "approve",
                  feedback: feedback || undefined,
                  overrides: findings
                    .filter(
                      (finding) =>
                        finding.override_label !== finding.original_label,
                    )
                    .map(
                      ({
                        evidence_handles: _handles,
                        allowed_override_outcomes: _outcomes,
                        category: _category,
                        support_status: _supportStatus,
                        reason_max_length: _reasonMaxLength,
                        ...finding
                      }) => finding,
                    ),
                })
              }
              className="decision-button"
            >
              Approve review
            </button>
            <button
              type="button"
              disabled={disabled || !feedback.trim()}
              onClick={() =>
                void submit({
                  action: "reject",
                  feedback,
                  overrides: [],
                })
              }
              className="decision-button"
            >
              Reject review
            </button>
          </div>
        </div>
      )}

      {reason === "clarification_needed" && (
        <div className="mt-4 space-y-3" aria-busy={disabled}>
          <label className="block text-sm font-medium">
            Your answer
            <textarea
              value={answer}
              maxLength={context?.responseMaxLength ?? 4096}
              disabled={disabled}
              onChange={(event) => setAnswer(event.target.value)}
              rows={3}
              className="mt-1 w-full rounded-lg border-line"
            />
          </label>
          <button
            type="button"
            disabled={disabled || !answer.trim()}
            onClick={() => void submit({ feedback: answer.trim() })}
            className="decision-button"
          >
            Send answer
          </button>
        </div>
      )}

      {reason === "ocr_reupload" && (
        <p className="mt-4 rounded-lg border border-line bg-white p-3 text-sm leading-6">
          Replace the source document through your organization’s configured
          document workflow, then return here. This console has no configured
          upload destination and will not guess a route or start an upload.
        </p>
      )}

      <LiveAnnouncement message={error} urgency="assertive" />
      {error && (
        <p aria-live="off" className="mt-3 text-sm font-medium text-red-800">
          {error}
        </p>
      )}
      {disabled && (
        <p aria-live="off" className="mt-3 text-sm">
          Decision pending server confirmation…
        </p>
      )}
      <LiveAnnouncement
        message={disabled ? "Decision pending server confirmation…" : ""}
      />
    </section>
  );
}
