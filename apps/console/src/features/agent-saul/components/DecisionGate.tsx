import { useState } from "react";
import type { Interrupt } from "@ag-ui/core";
import type { DecisionPayload, PlanStepPayload } from "../api/runClient";
import { decodeOpenInterrupts, type OpenInterrupt } from "../api/agentApi";
import * as Result from "effect/Result";
import { LiveAnnouncement } from "../../../components/common/LiveAnnouncement";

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
type DecisionContext = Exclude<
  OpenInterrupt["metadata"]["decisionContext"],
  null
>;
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
  } else if (schema.type === "integer") {
    if (typeof value !== "number" || !Number.isInteger(value))
      return [`${path} must be an integer.`];
  } else if (schema.type === "number") {
    if (typeof value !== "number" || !Number.isFinite(value))
      return [`${path} must be a number.`];
  } else if (schema.type === "boolean") {
    if (typeof value !== "boolean") return [`${path} must be a boolean.`];
  } else if (schema.type === "null") {
    if (value !== null) return [`${path} must be null.`];
  } else if (
    schema.type !== undefined &&
    schema.type !== "array" &&
    schema.type !== "object" &&
    schema.type !== "string"
  ) {
    return [`${path} uses an unsupported response schema.`];
  } else if (
    schema.type === undefined &&
    !schema.anyOf &&
    !schema.allOf &&
    !schema.if &&
    schema.const === undefined &&
    !schema.enum &&
    !schema.$ref
  ) {
    return [`${path} uses an unsupported response schema.`];
  }
  if (schema.enum && !schema.enum.some((item) => item === value))
    errors.push(`${path} has an unsupported value.`);
  return errors;
}

function decisionContext(
  interrupt: OpenInterrupt,
): DecisionContext | undefined {
  return interrupt.metadata.decisionContext ?? undefined;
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
    input_keys: [...step.inputKeys],
    depends_on: [...step.dependsOn],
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
    allowed_override_outcomes: [...finding.allowedOverrideOutcomes],
    category: finding.category,
    support_status: finding.supportStatus,
  }));
}

export function DecisionGate({
  interrupt,
  busy,
  saved = false,
  submitted = false,
  onSubmit,
}: {
  interrupt: OpenInterrupt | Interrupt;
  busy: boolean;
  saved?: boolean;
  submitted?: boolean;
  onSubmit(value: DecisionPayload): Promise<void>;
}) {
  const decodedInterrupts = decodeOpenInterrupts([interrupt]);
  const currentInterrupt = Result.isSuccess(decodedInterrupts)
    ? decodedInterrupts.success[0]
    : undefined;
  const context = currentInterrupt
    ? decisionContext(currentInterrupt)
    : undefined;
  const [steps, setSteps] = useState(() => initialSteps(context));
  const [feedback, setFeedback] = useState("");
  const [answer, setAnswer] = useState("");
  const [findings, setFindings] = useState<Finding[]>(() =>
    initialFindings(context),
  );
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const schema = (currentInterrupt?.responseSchema ?? {}) as Schema;
  const reason = currentInterrupt?.reason;
  const decisionTitle =
    reason === "plan_approval"
      ? "Plan approval"
      : reason === "clarification_needed"
        ? "Clarification"
        : reason === "human_review_required"
          ? "Report review"
          : reason === "ocr_reupload"
            ? "Document re-upload needed"
            : "Decision unavailable";

  async function submit(value: DecisionPayload) {
    if (!currentInterrupt) {
      setError("This decision could not be verified. Reload the session.");
      return;
    }
    const errors = validate(value, schema);
    if (errors.length) {
      setError(errors.join(" "));
      return;
    }
    setError("");
    setPending(true);
    try {
      await onSubmit(value);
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
        {decisionTitle}
      </h3>
      <p className="mt-2 whitespace-pre-wrap text-sm leading-6">
        {context?.type === "clarification_needed"
          ? (context.question ?? currentInterrupt?.message)
          : (currentInterrupt?.message ??
            "This decision could not be verified. Reload the session before responding.")}
      </p>
      {saved && (
        <p
          role="status"
          className="mt-3 rounded-lg border border-line bg-white px-3 py-2 text-sm text-forest"
        >
          {disabled
            ? submitted
              ? "This submitted answer is unconfirmed. The resume request will not be replayed."
              : "This decision was submitted and remains pending until the server confirms the resumed phase."
            : "This answer is ready for the combined resume. You can revise it before submitting."}
        </p>
      )}

      {reason === "plan_approval" && context?.type === "plan_approval" && (
        <div className="mt-4 space-y-3" aria-busy={disabled}>
          <h4 className="text-sm font-semibold">Proposed steps</h4>
          {context?.type === "plan_approval" && (
            <p className="text-xs text-muted">
              Plan {context.planId} · version {context.version}. Editable
              fields: {context.editableFields.join(", ")}.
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
                      const step = current[index];
                      const neighbor = current[index - 1];
                      if (!step || !neighbor) return current;
                      const next = [...current];
                      next[index - 1] = step;
                      next[index] = neighbor;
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
                      const step = current[index];
                      const neighbor = current[index + 1];
                      if (!step || !neighbor) return current;
                      const next = [...current];
                      next[index + 1] = step;
                      next[index] = neighbor;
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
                  ...(feedback ? { feedback } : {}),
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

      {reason === "human_review_required" &&
        context?.type === "human_review_required" && (
          <div className="mt-4 space-y-3" aria-busy={disabled}>
            <p className="text-sm text-muted">
              Review facts come from the current authorized interrupt. Citation
              and coverage details that are not projected remain unavailable.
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
                  <p className="font-medium">Citation and coverage</p>
                  <p className="mt-1 text-muted">
                    The current authorized read does not include a verified
                    excerpt, provenance, or coverage result. These facts remain
                    unavailable for this decision.
                  </p>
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
              {context.allowedActions.includes("approve") && (
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() =>
                    void submit({
                      action: "approve",
                      ...(feedback ? { feedback } : {}),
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
                  Submit approval decision
                </button>
              )}
              {context.allowedActions.includes("reject") && (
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
                  Submit rejection
                </button>
              )}
            </div>
          </div>
        )}

      {reason === "clarification_needed" &&
        context?.type === "clarification_needed" && (
          <div className="mt-4 space-y-3" aria-busy={disabled}>
            <label className="block text-sm font-medium">
              Your answer
              <textarea
                value={answer}
                maxLength={
                  context?.type === "clarification_needed"
                    ? context.responseMaxLength
                    : 4096
                }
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

      {reason === "ocr_reupload" && context?.type === "ocr_reupload" && (
        <p className="mt-4 rounded-lg border border-line bg-white p-3 text-sm leading-6">
          {currentInterrupt?.message} The current interrupt does not identify an
          authorized document target or safe intake return destination, so a
          document-specific handoff is unavailable. This view will not upload,
          replace, or resume anything. Reopen this session from owner-authorized
          history after remediation to recheck its current authority.
        </p>
      )}
      {reason && !context && (
        <p className="mt-4 rounded-lg border border-line bg-white p-3 text-sm leading-6">
          This prompt does not include the bounded decision context needed for
          an action. Its controls are unavailable until the current authorized
          prompt can be reloaded.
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
