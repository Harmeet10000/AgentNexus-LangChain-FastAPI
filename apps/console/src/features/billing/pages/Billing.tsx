import {
  useCallback,
  useEffect,
  useReducer,
  useRef,
  useState,
  type ReactNode,
} from "react";
import * as Schema from "effect/Schema";
import { Button } from "../../../components/ui/button";
import { Field, Input } from "../../../components/ui/form";
import { Page, Panel } from "../../../components/common/Page";
import { ResultView } from "../../../components/common/ResultView";
import { json, type Outcome } from "../../../lib/http/outcome";
import {
  useDecodedOperation,
  type OperationState,
} from "../../../hooks/useOperation";
import {
  actionConsequence,
  actionLabel,
  availableActions,
  adminCreditApplicationPath,
  adminCreditInvoiceTargetPath,
  changePreviewPath,
  creditApplicationSchema,
  creditInvoiceTargetSchema,
  creditBalancePath,
  creditHistoryPath,
  creditsPath,
  dunningPath,
  emptyBillingDraft,
  formatDate,
  formatMoney,
  formatRupees,
  invoicePath,
  invoiceListSchema,
  invoiceSchema,
  listInvoicesPath,
  planListSchema,
  listPlansPath,
  listSubscriptionsPath,
  parseJsonBody,
  paymentPath,
  paymentListSchema,
  paymentSchema,
  paymentsPath,
  planPath,
  planSchema,
  prorationSchema,
  objectResponseSchema,
  refundResponseSchema,
  reconcileBilling,
  refundPath,
  safePaymentUrl,
  subscriptionPath,
  subscriptionListSchema,
  subscriptionSchema,
  webhookReplayPath,
  type BillingDraft,
  type CreditApplication,
  type CreditInvoiceTarget,
  type Invoice,
  type Payment,
  type Plan,
  type Proration,
  type Subscription,
} from "../api/contracts";
import {
  BillingViewEventCase,
  BillingViewCase,
  planAvailability,
  transitionBillingView,
  type BillingView,
} from "../state/billingView";

const initialBillingView = BillingViewCase["Empty"]() satisfies BillingView;

function ConfirmedButton({
  action,
  target,
  consequence,
  disabled,
  destructive,
  onConfirm,
}: {
  action: string;
  target: string;
  consequence: string;
  disabled: boolean;
  destructive?: boolean;
  onConfirm: () => void;
}) {
  const [open, setOpen] = useState(false);
  if (!open) {
    return (
      <Button
        type="button"
        size="sm"
        variant={destructive ? "destructive" : "outline"}
        disabled={disabled}
        onClick={() => setOpen(true)}
      >
        {action}
      </Button>
    );
  }
  return (
    <span className="ws-inline" role="group" aria-label={`Confirm ${action}`}>
      <span className="ws-notice">
        Confirm {action} for {target} — {consequence}
      </span>
      <Button
        type="button"
        size="sm"
        variant={destructive ? "destructive" : "default"}
        disabled={disabled}
        onClick={() => {
          setOpen(false);
          onConfirm();
        }}
      >
        Confirm
      </Button>
      <Button
        type="button"
        size="sm"
        variant="ghost"
        onClick={() => setOpen(false)}
      >
        Keep
      </Button>
    </span>
  );
}

function PlanRows({
  plans,
  onSelect,
}: {
  plans: readonly Plan[];
  onSelect: (id: string) => void;
}) {
  if (!plans.length)
    return (
      <p className="ws-notice billing-empty">No plans are available yet.</p>
    );
  return (
    <ul className="billing-plan-grid">
      {plans.map((plan) => {
        const availability = planAvailability(plan);
        const isAvailable = availability._tag === "Available";
        return (
          <li className="billing-plan-card" key={availability.plan.id}>
            <div className="billing-card-topline">
              <span
                className={`billing-pill ${isAvailable ? "is-active" : "is-muted"}`}
              >
                {isAvailable ? "Available" : "Archived"}
              </span>
              <span className="billing-plan-interval">
                {plan.intervalCount > 1 ? `Every ${plan.intervalCount} ` : ""}
                {plan.interval}
              </span>
            </div>
            <h3>{plan.name}</h3>
            {plan.description && <p>{plan.description}</p>}
            <p className="billing-price">
              <strong>{formatMoney(plan.amount, plan.currency)}</strong>
              <span> / {plan.interval}</span>
            </p>
            <ul className="billing-feature-list">
              {Object.entries(plan.features)
                .slice(0, 4)
                .map(([name, value]) => (
                  <li key={name}>
                    <span aria-hidden="true">✓</span> {name}:{" "}
                    {typeof value === "string" ||
                    typeof value === "number" ||
                    typeof value === "boolean"
                      ? String(value)
                      : "Included"}
                  </li>
                ))}
              {plan.trialPeriodDays > 0 && (
                <li>
                  <span aria-hidden="true">✓</span> {plan.trialPeriodDays}-day
                  trial
                </li>
              )}
            </ul>
            <Button
              type="button"
              size="sm"
              variant={isAvailable ? "outline" : "ghost"}
              disabled={!isAvailable}
              aria-label={`Select ${plan.name} plan`}
              onClick={() => onSelect(plan.id)}
            >
              Select plan
            </Button>
          </li>
        );
      })}
    </ul>
  );
}

function SubscriptionRows({
  subscriptions,
  selected,
  onSelect,
}: {
  subscriptions: readonly Subscription[];
  selected: string;
  onSelect: (subscription: Subscription) => void;
}) {
  if (!subscriptions.length)
    return <p className="ws-notice">No subscriptions are available.</p>;
  return (
    <ul className="billing-record-list">
      {subscriptions.map((subscription) => (
        <li className="billing-record" key={subscription.id}>
          <div>
            <span className={`billing-pill status-${subscription.status}`}>
              {subscription.status.replaceAll("_", " ")}
            </span>
            <strong>
              {typeof subscription.plan?.["name"] === "string"
                ? subscription.plan["name"]
                : `Plan ${subscription.planId.slice(0, 8)}`}
            </strong>
            <span className="billing-record-date">
              {subscription.currentPeriodEnd
                ? `Renews ${formatDate(subscription.currentPeriodEnd)}`
                : `Created ${formatDate(subscription.createdAt)}`}
            </span>
          </div>
          <Button
            type="button"
            size="sm"
            variant="ghost"
            aria-pressed={subscription.id === selected}
            onClick={() => onSelect(subscription)}
          >
            {subscription.id === selected ? "Selected" : "Manage"}
          </Button>
        </li>
      ))}
    </ul>
  );
}

function PaymentRows({
  payments,
  onSelect,
}: {
  payments: readonly Payment[];
  onSelect: (id: string) => void;
}) {
  if (!payments.length)
    return (
      <p className="ws-notice">
        No payments are available for this subscription.
      </p>
    );
  return (
    <ul className="ws-values">
      {payments.map((payment) => (
        <li key={payment.id}>
          <strong>{payment.status}</strong> —{" "}
          {formatMoney(payment.amount, payment.currency)}
          <br />
          <span>{payment.id}</span>{" "}
          <Button
            type="button"
            size="sm"
            variant="ghost"
            onClick={() => onSelect(payment.id)}
          >
            Inspect
          </Button>
        </li>
      ))}
    </ul>
  );
}

function InvoiceRows({
  invoices,
  onSelect,
}: {
  invoices: readonly Invoice[];
  onSelect: (id: string) => void;
}) {
  if (!invoices.length)
    return <p className="ws-notice">No invoices are available.</p>;
  return (
    <ul className="ws-values">
      {invoices.map((invoice) => (
        <li key={invoice.id}>
          <strong>{invoice.invoiceNumber}</strong> — {invoice.status} —{" "}
          {formatRupees(invoice.total, invoice.currency)}
          <br />
          <span>{invoice.id}</span>{" "}
          <Button
            type="button"
            size="sm"
            variant="ghost"
            onClick={() => onSelect(invoice.id)}
          >
            Inspect
          </Button>
        </li>
      ))}
    </ul>
  );
}

function Reconciliation({
  subscription,
  payment,
}: {
  subscription: Subscription;
  payment: Payment | null;
}) {
  const view = reconcileBilling(subscription, payment);
  const checkout = safePaymentUrl(subscription.paymentUrl);
  return (
    <div aria-live="polite">
      <dl className="ws-details">
        <div>
          <dt>Subscription</dt>
          <dd>{view.subscriptionId}</dd>
        </div>
        <div>
          <dt>Status</dt>
          <dd>{view.label}</dd>
        </div>
        <div>
          <dt>Backend status</dt>
          <dd>{view.subscriptionStatus}</dd>
        </div>
        <div>
          <dt>Version</dt>
          <dd>{subscription.version}</dd>
        </div>
        <div>
          <dt>Period ends</dt>
          <dd>{formatDate(subscription.currentPeriodEnd)}</dd>
        </div>
        <div>
          <dt>Remote sync</dt>
          <dd>{subscription.remoteSync}</dd>
        </div>
        {view.paymentId && (
          <div>
            <dt>Payment</dt>
            <dd>
              {view.paymentId} — {view.paymentStatus ?? "unknown"}
            </dd>
          </div>
        )}
      </dl>
      {checkout && view.tone === "pending" ? (
        <p className="ws-notice">
          <a href={checkout} target="_blank" rel="noopener noreferrer">
            Continue to hosted checkout
          </a>{" "}
          Checkout opens in a new tab. This page checks the latest billing
          status when you return.
        </p>
      ) : view.tone === "pending" ? (
        <p className="ws-notice">
          No approved checkout link was returned. Refresh the authoritative
          state to confirm whether payment completed.
        </p>
      ) : null}
    </div>
  );
}

function AuthorizedListResult<T>({
  state,
  render,
}: {
  state: OperationState<T>;
  render: (value: T) => ReactNode;
}) {
  if (state.kind === "success") return <>{render(state.data)}</>;
  return <ResultView state={state} />;
}

export default function Billing({
  initialSubscriptionId,
  canAdminister = false,
}: { initialSubscriptionId?: string; canAdminister?: boolean } = {}) {
  const plans = useDecodedOperation<readonly Plan[]>();
  const subscriptions =
    useDecodedOperation<Schema.Schema.Type<typeof subscriptionListSchema>>();
  const detail = useDecodedOperation<Subscription>();
  const payments = useDecodedOperation<readonly Payment[]>();
  const invoices =
    useDecodedOperation<Schema.Schema.Type<typeof invoiceListSchema>>();
  const adminInvoice = useDecodedOperation<CreditInvoiceTarget>();
  const payment = useDecodedOperation<Payment>();
  const invoice = useDecodedOperation<Invoice>();
  const preview = useDecodedOperation<Proration>();
  const admin = useDecodedOperation<unknown>();
  const mutation = useDecodedOperation<unknown>();
  const [billingView, dispatchBillingView] = useReducer(
    transitionBillingView,
    initialBillingView,
  );
  const statusRequestId = useRef(0);

  const [draft, setDraft] = useState<BillingDraft>(() => ({
    ...emptyBillingDraft,
    subscriptionId: initialSubscriptionId ?? "",
  }));
  const [lastAction, setLastAction] = useState("");
  const lastCommand = useRef<{
    path: string;
    options: RequestInit;
    schema: Schema.ConstraintDecoder<unknown>;
  } | null>(null);
  const [trialDays, setTrialDays] = useState("7");
  const [invoiceVoidReason, setInvoiceVoidReason] =
    useState("incorrect_amount");
  const [creditApplyMessage, setCreditApplyMessage] = useState("");
  const [creditAttemptedInvoiceId, setCreditAttemptedInvoiceId] = useState("");
  const creditSelectionGeneration = useRef(0);
  const [planName, setPlanName] = useState("");
  const [planAmount, setPlanAmount] = useState("");
  const [planInterval, setPlanInterval] = useState("monthly");

  const setField = useCallback(
    <K extends keyof BillingDraft>(key: K, value: BillingDraft[K]) => {
      if (key === "invoiceId") creditSelectionGeneration.current += 1;
      setDraft((current) => ({ ...current, [key]: value }));
    },
    [],
  );

  const subscriptionId = draft.subscriptionId.trim();

  const readStatus = useCallback(
    async (id: string) => {
      const requestId = ++statusRequestId.current;
      dispatchBillingView(
        BillingViewEventCase["Select"]({ subscriptionId: id, requestId }),
      );
      const outcome = await detail.runDecoded(
        subscriptionPath(id),
        subscriptionSchema,
      );
      if (outcome.kind === "success") {
        const subscription = outcome.data;
        dispatchBillingView(
          subscription?.id === id
            ? BillingViewEventCase["Loaded"]({
                subscriptionId: id,
                requestId,
                subscription,
              })
            : BillingViewEventCase["InvalidResponse"]({
                subscriptionId: id,
                requestId,
              }),
        );
      } else if (outcome.error.kind !== "cancelled") {
        dispatchBillingView(
          BillingViewEventCase["Failed"]({
            subscriptionId: id,
            requestId,
            message: outcome.error.message,
          }),
        );
      }
    },
    [detail.runDecoded],
  );

  useEffect(() => {
    if (!initialSubscriptionId) return;
    void readStatus(initialSubscriptionId);
    void payments.runDecoded(
      paymentsPath(initialSubscriptionId),
      paymentListSchema,
    );
  }, [initialSubscriptionId, readStatus, payments.runDecoded]);

  useEffect(() => {
    if (!subscriptionId) {
      dispatchBillingView(BillingViewEventCase["Clear"]());
      return;
    }
    function recheckAfterCheckout() {
      if (document.visibilityState !== "visible") return;
      void readStatus(subscriptionId);
      void payments.runDecoded(paymentsPath(subscriptionId), paymentListSchema);
    }
    document.addEventListener("visibilitychange", recheckAfterCheckout);
    return () =>
      document.removeEventListener("visibilitychange", recheckAfterCheckout);
  }, [subscriptionId, readStatus, payments.runDecoded]);

  useEffect(() => {
    const clearIdentityBoundState = () => {
      statusRequestId.current += 1;
      creditSelectionGeneration.current += 1;
      dispatchBillingView(BillingViewEventCase["Clear"]());
      setDraft({ ...emptyBillingDraft });
      setLastAction("");
      lastCommand.current = null;
      setCreditApplyMessage("");
      setCreditAttemptedInvoiceId("");
    };
    window.addEventListener(
      "workspace:identity-changed",
      clearIdentityBoundState,
    );
    return () =>
      window.removeEventListener(
        "workspace:identity-changed",
        clearIdentityBoundState,
      );
  }, []);

  useEffect(() => {
    setCreditApplyMessage("");
    setCreditAttemptedInvoiceId("");
  }, [draft.invoiceId]);

  const ambiguous =
    mutation.state.kind === "failure" &&
    mutation.state.error.kind === "ambiguous";
  const blocked = mutation.state.kind === "pending" || ambiguous;

  async function runWrite<T>(
    label: string,
    path: string,
    options: RequestInit,
    idempotent = false,
    schema: Schema.ConstraintDecoder<T> = objectResponseSchema as Schema.ConstraintDecoder<T>,
  ): Promise<Outcome<T>> {
    const headers = new Headers(options.headers);
    if (idempotent) headers.set("Idempotency-Key", crypto.randomUUID());
    const command = {
      path,
      options: { ...options, headers },
      schema: schema as Schema.ConstraintDecoder<unknown>,
    };
    const result = await mutation.runDecoded(
      command.path,
      schema,
      command.options,
    );
    const outcome: Outcome<T> =
      result.kind === "success"
        ? { ...result, data: result.data as T }
        : result;
    if (
      outcome.kind === "failure" &&
      ["busy", "cancelled"].includes(outcome.error.kind)
    )
      return outcome;
    setLastAction(label);
    lastCommand.current = idempotent ? command : null;
    return outcome;
  }

  function reconcile() {
    if (subscriptionId) {
      void readStatus(subscriptionId);
      void payments.runDecoded(paymentsPath(subscriptionId), paymentListSchema);
    }
    void subscriptions.runDecoded(
      listSubscriptionsPath,
      subscriptionListSchema,
    );
    void invoices.runDecoded(listInvoicesPath, invoiceListSchema);
  }

  async function resolveAmbiguous() {
    const command = lastCommand.current;
    if (!command) return;
    const outcome = await mutation.runDecoded(
      command.path,
      command.schema,
      command.options,
    );
    if (outcome.kind === "success") {
      reconcile();
      if (command.schema === subscriptionSchema)
        selectSubscription(outcome.data as Subscription);
      void plans.runDecoded(listPlansPath, planListSchema);
    }
  }

  function selectSubscription(value: Subscription) {
    setField("subscriptionId", value.id);
    void readStatus(value.id);
    void payments.runDecoded(paymentsPath(value.id), paymentListSchema);
  }

  async function afterWrite(outcome: Outcome<unknown>) {
    if (outcome.kind === "success") reconcile();
  }

  async function createSubscription() {
    const body: Record<string, unknown> = {
      plan_id: draft.planId.trim(),
      customer_email: draft.customerEmail.trim(),
      customer_notify: true,
    };
    if (draft.customerPhone.trim())
      body["customer_phone"] = draft.customerPhone.trim();
    const outcome = await runWrite<Subscription>(
      "Create subscription",
      listSubscriptionsPath,
      json("POST", body),
      true,
      subscriptionSchema,
    );
    if (outcome.kind === "success") {
      setField("subscriptionId", outcome.data.id);
      void readStatus(outcome.data.id);
    }
    await afterWrite(outcome);
  }

  async function cancelSubscription() {
    const body: Record<string, unknown> = {
      cancel_at_period_end: draft.cancelAtPeriodEnd,
    };
    if (draft.reason.trim()) body["reason"] = draft.reason.trim();
    await afterWrite(
      await runWrite(
        "Cancel subscription",
        `${subscriptionPath(subscriptionId)}/cancel`,
        json("POST", body),
        true,
        subscriptionSchema,
      ),
    );
  }

  async function pauseSubscription() {
    const days = Number(draft.pauseDays);
    const body =
      Number.isSafeInteger(days) && days >= 1
        ? { pause_duration_days: days }
        : {};
    await afterWrite(
      await runWrite(
        "Pause subscription",
        `${subscriptionPath(subscriptionId)}/pause`,
        json("POST", body),
        true,
        subscriptionSchema,
      ),
    );
  }

  async function resumeSubscription() {
    await afterWrite(
      await runWrite(
        "Resume subscription",
        `${subscriptionPath(subscriptionId)}/resume`,
        json("POST"),
        true,
        subscriptionSchema,
      ),
    );
  }

  async function changePlan() {
    await afterWrite(
      await runWrite(
        "Change plan",
        `${subscriptionPath(subscriptionId)}/change-plan`,
        json("POST", { new_plan_id: draft.newPlanId.trim() }),
        true,
        subscriptionSchema,
      ),
    );
  }

  async function requestTrialExtension() {
    const days = Number(trialDays);
    if (!Number.isInteger(days) || days < 1 || days > 30) return;
    const query = new URLSearchParams({ days: String(days) });
    if (draft.reason.trim()) query.set("reason", draft.reason.trim());
    await afterWrite(
      await runWrite(
        "Request trial extension",
        `${subscriptionPath(subscriptionId)}/trial-extension?${query}`,
        json("POST"),
      ),
    );
  }

  async function refundPayment() {
    const amount = Number(draft.refundAmount);
    if (!Number.isSafeInteger(amount) || amount <= 0) return;
    const body: Record<string, unknown> = { amount };
    if (draft.reason.trim()) body["reason"] = draft.reason.trim();
    await afterWrite(
      await runWrite(
        "Refund payment",
        refundPath(draft.paymentId.trim()),
        json("POST", body),
        true,
        refundResponseSchema,
      ),
    );
  }

  async function voidInvoice() {
    await afterWrite(
      await runWrite(
        "Void invoice",
        `${invoicePath(draft.invoiceId.trim())}/void`,
        json("POST", { reason: invoiceVoidReason }),
        false,
        invoiceSchema,
      ),
    );
  }

  async function applyCreditsToInvoice() {
    const invoiceId = draft.invoiceId.trim();
    if (
      creditTarget?.id !== invoiceId ||
      creditAttemptedInvoiceId === invoiceId
    )
      return;
    const generation = creditSelectionGeneration.current;
    const previousCreditApplied = creditTarget.creditAppliedPaisa;
    setCreditAttemptedInvoiceId(invoiceId);
    const outcome = await runWrite<CreditApplication>(
      "Apply invoice credits",
      adminCreditApplicationPath(invoiceId),
      json("POST"),
      false,
      creditApplicationSchema,
    );
    if (creditSelectionGeneration.current !== generation) return;
    if (outcome.kind === "success") {
      setCreditApplyMessage(
        outcome.data.creditApplied === 0
          ? "No available credits were applied."
          : `Confirmed: ${formatMoney(outcome.data.creditApplied, creditTarget.currency)} applied; ${formatMoney(outcome.data.cashDue, creditTarget.currency)} remains due.`,
      );
      await loadAdminCreditInvoice(invoiceId);
      if (creditSelectionGeneration.current === generation) reconcile();
    } else if (outcome.error.kind === "ambiguous") {
      const observed = await loadAdminCreditInvoice(invoiceId);
      if (creditSelectionGeneration.current !== generation) return;
      if (
        observed?.kind === "success" &&
        observed.data.id === invoiceId &&
        observed.data.creditAppliedPaisa > previousCreditApplied
      ) {
        const newlyApplied =
          observed.data.creditAppliedPaisa - previousCreditApplied;
        setCreditApplyMessage(
          `Reconciled: the invoice now records ${formatMoney(newlyApplied, observed.data.currency)} newly applied. The command was not retried.`,
        );
        mutation.reset();
        reconcile();
      } else {
        setCreditApplyMessage(
          observed?.kind === "success" && observed.data.id === invoiceId
            ? `Outcome remains unknown. Current invoice state reports ${formatMoney(observed.data.creditAppliedPaisa, observed.data.currency)} credits applied; the command was not retried.`
            : "Outcome remains unknown and the invoice could not be reconciled. The command was not retried.",
        );
      }
    } else if (
      outcome.error.kind !== "cancelled" &&
      outcome.error.kind !== "busy"
    ) {
      setCreditApplyMessage(
        `Credit application was rejected: ${outcome.error.message}`,
      );
    }
  }

  async function replayWebhook() {
    await afterWrite(
      await runWrite(
        "Replay webhook",
        webhookReplayPath(draft.eventId.trim()),
        json("POST"),
      ),
    );
  }

  async function runDunning() {
    await afterWrite(
      await runWrite("Run dunning", `${dunningPath}/run`, json("POST")),
    );
  }

  const planInputValid =
    planName.trim() &&
    Number.isInteger(Number(planAmount)) &&
    Number(planAmount) >= 100;

  async function savePlan(action: "create" | "edit" | "archive") {
    const selectedPlan = planPath(draft.planId.trim());
    const archive = action === "archive";
    if (!archive && !planInputValid) return;
    const outcome = await runWrite(
      `${action[0]?.toUpperCase()}${action.slice(1)} plan`,
      archive
        ? `${selectedPlan}/archive`
        : action === "edit"
          ? selectedPlan
          : listPlansPath,
      archive
        ? json("POST")
        : json(action === "edit" ? "PATCH" : "POST", {
            name: planName.trim(),
            amount: Number(planAmount),
            interval: planInterval,
          }),
      !archive,
      planSchema,
    );
    if (outcome.kind === "success")
      await plans.runDecoded(listPlansPath, planListSchema);
  }

  async function grantCredit() {
    const body = parseJsonBody(draft.adminBody);
    if (!body) return;
    await afterWrite(
      await runWrite("Grant credit", creditsPath, json("POST", body)),
    );
  }

  function loadPayment(id: string) {
    const trimmed = id.trim();
    if (!trimmed) return;
    void payment.runDecoded(paymentPath(trimmed), paymentSchema);
  }

  function loadInvoice(id: string) {
    const trimmed = id.trim();
    if (!trimmed) return Promise.resolve(null);
    return invoice.runDecoded(invoicePath(trimmed), invoiceSchema);
  }

  function loadAdminCreditInvoice(id: string) {
    const trimmed = id.trim();
    if (!trimmed) return Promise.resolve(null);
    return adminInvoice.runDecoded(
      adminCreditInvoiceTargetPath(trimmed),
      creditInvoiceTargetSchema,
    );
  }

  const detailState =
    billingView._tag === "Ready" &&
    billingView.subscriptionId === subscriptionId
      ? billingView.subscription
      : null;
  const observedPayment =
    payment.state.kind === "success" ? payment.state.data : null;
  const paymentState =
    observedPayment?.subscriptionId === subscriptionId ? observedPayment : null;
  const invoiceState =
    invoice.state.kind === "success" &&
    invoice.state.data.id === draft.invoiceId
      ? invoice.state.data
      : null;
  const creditTarget =
    canAdminister &&
    adminInvoice.state.kind === "success" &&
    adminInvoice.state.data.id === draft.invoiceId.trim()
      ? adminInvoice.state.data
      : null;
  const actions = detailState ? availableActions(detailState.status) : [];
  const billingStatusLabel = (() => {
    switch (billingView._tag) {
      case "Empty":
        return subscriptionId ? "Checking status" : "No subscription selected";
      case "Loading":
        return billingView.subscriptionId === subscriptionId
          ? "Checking status"
          : "No subscription selected";
      case "Ready":
        return billingView.subscriptionId === subscriptionId
          ? billingView.subscription.status.replaceAll("_", " ")
          : "Checking status";
      case "Invalid":
        return billingView.subscriptionId === subscriptionId
          ? "Status unavailable"
          : "Checking status";
      case "Failed":
        return billingView.subscriptionId === subscriptionId
          ? "Could not confirm"
          : "Checking status";
    }
  })();

  return (
    <Page
      className="billing-page"
      title="Billing"
      description="Manage your plans, subscription, and payment history. Changes are confirmed against the billing service."
    >
      <section className="billing-hero" aria-label="Billing overview">
        <div>
          <span className="billing-eyebrow">ACCOUNT BILLING</span>
          <h2>Stay in control of your plan</h2>
          <p>
            Review your current access, compare available plans, and keep
            payment records in one place.
          </p>
        </div>
        <div className="billing-hero-status" aria-live="polite">
          <span className="billing-status-dot" aria-hidden="true" />
          {detailState ? (
            <>
              <strong>{detailState.status.replaceAll("_", " ")}</strong>
              <span>Current subscription</span>
            </>
          ) : (
            <>
              <strong>{billingStatusLabel}</strong>
              <span>Billing status</span>
            </>
          )}
        </div>
      </section>
      <Panel
        title="Plans"
        description="Compare available plans and select one for a new subscription or plan change."
      >
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={plans.state.kind === "pending"}
          onClick={() => void plans.runDecoded(listPlansPath, planListSchema)}
        >
          Load plans
        </Button>
        <AuthorizedListResult
          state={plans.state}
          render={(value) => (
            <PlanRows plans={value} onSelect={(id) => setField("planId", id)} />
          )}
        />
      </Panel>

      <Panel
        title="Subscriptions"
        description="Choose a subscription to review its status and available management actions."
      >
        <Field label="Limit">
          <Input
            value={draft.limit}
            onChange={(event) => setField("limit", event.target.value)}
            inputMode="numeric"
          />
        </Field>
        <Field label="Offset">
          <Input
            value={draft.offset}
            onChange={(event) => setField("offset", event.target.value)}
            inputMode="numeric"
          />
        </Field>
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={subscriptions.state.kind === "pending"}
          onClick={() =>
            void subscriptions.runDecoded(
              `${listSubscriptionsPath}?limit=${Number(draft.limit) || 20}&offset=${Number(draft.offset) || 0}`,
              subscriptionListSchema,
            )
          }
        >
          Load subscriptions
        </Button>
        <AuthorizedListResult
          state={subscriptions.state}
          render={(value) => (
            <SubscriptionRows
              subscriptions={value.items}
              selected={subscriptionId}
              onSelect={selectSubscription}
            />
          )}
        />
      </Panel>

      <Panel
        title="Billing status reconciled"
        description="Success is shown only after the backend confirms the subscription, optionally enriched with a payment read."
      >
        <Field label="Subscription id">
          <Input
            value={draft.subscriptionId}
            onChange={(event) => setField("subscriptionId", event.target.value)}
          />
        </Field>
        <span className="ws-inline">
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={
              !subscriptionId ||
              (billingView._tag === "Loading" &&
                billingView.subscriptionId === subscriptionId)
            }
            onClick={() => void readStatus(subscriptionId)}
          >
            Read status
          </Button>
          <Button type="button" size="sm" variant="ghost" onClick={reconcile}>
            Reconcile now
          </Button>
        </span>
        {billingView._tag === "Loading" &&
          billingView.subscriptionId === subscriptionId && (
            <p className="ws-notice billing-state-message" role="status">
              Checking the latest subscription state…
            </p>
          )}
        {billingView._tag === "Failed" &&
          billingView.subscriptionId === subscriptionId && (
            <p className="ws-notice ws-notice-error" role="alert">
              {billingView.message}
            </p>
          )}
        {billingView._tag === "Invalid" &&
          billingView.subscriptionId === subscriptionId && (
            <p className="ws-notice ws-notice-error" role="alert">
              The subscription response was not in the expected shape.
            </p>
          )}
        {detailState && (
          <Reconciliation subscription={detailState} payment={paymentState} />
        )}
        {billingView._tag === "Empty" && (
          <p className="ws-notice billing-empty">
            Select or enter a subscription to see its authoritative status.
          </p>
        )}
      </Panel>

      <Panel
        title="New subscription and hosted checkout"
        description="Checkout uses the backend-returned hosted URL; a return is a signal to reconcile, never to display success locally."
      >
        <Field label="Plan id">
          <Input
            value={draft.planId}
            onChange={(event) => setField("planId", event.target.value)}
          />
        </Field>
        <Field label="Customer email">
          <Input
            type="email"
            value={draft.customerEmail}
            onChange={(event) => setField("customerEmail", event.target.value)}
          />
        </Field>
        <Field label="Customer phone (optional)">
          <Input
            value={draft.customerPhone}
            onChange={(event) => setField("customerPhone", event.target.value)}
          />
        </Field>
        <Button
          type="button"
          disabled={
            blocked || !draft.planId.trim() || !draft.customerEmail.trim()
          }
          onClick={() => void createSubscription()}
        >
          Create subscription
        </Button>
        <p className="ws-notice">
          Creates a pending subscription when the provider needs hosted payment;
          confirm the result with a status read.
        </p>
      </Panel>

      <Panel
        title="Lifecycle actions"
        description="Available actions follow the server-reported subscription status; each destructive command identifies its consequence."
      >
        <Field label="New plan id (for plan change)">
          <Input
            value={draft.newPlanId}
            onChange={(event) => setField("newPlanId", event.target.value)}
          />
        </Field>
        <Field label="Reason (optional)">
          <Input
            value={draft.reason}
            onChange={(event) => setField("reason", event.target.value)}
          />
        </Field>
        <Field label="Pause duration in days (optional)">
          <Input
            value={draft.pauseDays}
            onChange={(event) => setField("pauseDays", event.target.value)}
            inputMode="numeric"
          />
        </Field>
        <Field label="Trial extension days">
          <Input
            type="number"
            min={1}
            max={30}
            value={trialDays}
            onChange={(event) => setTrialDays(event.target.value)}
          />
        </Field>
        <span className="ws-inline">
          {actions.map((action) => (
            <ConfirmedButton
              key={action}
              action={actionLabel(action)}
              target={subscriptionId || "selected subscription"}
              consequence={actionConsequence(action)}
              disabled={
                blocked ||
                !subscriptionId ||
                (action === "change-plan" && !draft.newPlanId.trim())
              }
              destructive={action === "cancel"}
              onConfirm={() => {
                switch (action) {
                  case "cancel":
                    void cancelSubscription();
                    break;
                  case "pause":
                    void pauseSubscription();
                    break;
                  case "resume":
                    void resumeSubscription();
                    break;
                  case "change-plan":
                    void changePlan();
                    break;
                  case "trial-extension":
                    void requestTrialExtension();
                    break;
                }
              }}
            />
          ))}
        </span>
        {!detailState && (
          <p className="ws-notice">
            Inspect a subscription to see its available transitions.
          </p>
        )}
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={
            !subscriptionId ||
            !draft.newPlanId.trim() ||
            preview.state.kind === "pending"
          }
          onClick={() =>
            void preview.runDecoded(
              `${changePreviewPath(subscriptionId)}?newPlanId=${encodeURIComponent(draft.newPlanId.trim())}`,
              prorationSchema,
            )
          }
        >
          Preview plan change
        </Button>
        <ResultView state={preview.state} />
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={!subscriptionId || payments.state.kind === "pending"}
          onClick={() =>
            void payments.runDecoded(
              paymentsPath(subscriptionId),
              paymentListSchema,
            )
          }
        >
          Load payments
        </Button>
        <AuthorizedListResult
          state={payments.state}
          render={(value) => (
            <PaymentRows
              payments={value}
              onSelect={(id) => {
                setField("paymentId", id);
                loadPayment(id);
              }}
            />
          )}
        />
        <ResultView state={payment.state} />
        {paymentState && (
          <p className="ws-notice" role="status">
            Payment {paymentState.id}: {paymentState.status}
          </p>
        )}
      </Panel>

      <Panel
        title="Invoices"
        description="Invoice reads and the void action require the corresponding backend authority."
      >
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={invoices.state.kind === "pending"}
          onClick={() =>
            void invoices.runDecoded(listInvoicesPath, invoiceListSchema)
          }
        >
          Load invoices
        </Button>
        <AuthorizedListResult
          state={invoices.state}
          render={(value) => (
            <InvoiceRows
              invoices={value.items}
              onSelect={(id) => {
                setField("invoiceId", id);
                loadInvoice(id);
              }}
            />
          )}
        />
        <ResultView state={invoice.state} />
        {invoiceState && invoiceState.pdfUrl && (
          <p className="ws-notice">
            <a href={invoiceState.pdfUrl} rel="noopener noreferrer">
              Open invoice PDF
            </a>
          </p>
        )}
        {invoiceState && (
          <div className="ws-details" aria-live="polite">
            <p>
              Selected invoice {invoiceState.invoiceNumber}:{" "}
              {invoiceState.status}; total{" "}
              {formatRupees(invoiceState.total, invoiceState.currency)}; already
              applied{" "}
              {formatRupees(invoiceState.creditApplied, invoiceState.currency)}.
            </p>
          </div>
        )}
      </Panel>

      {canAdminister && (
        <Panel
          title="Administrative billing actions"
          description="These operations are authorized and enforced by the backend; a forbidden response is shown as a typed failure."
        >
          <Field label="Payment id (refund)">
            <Input
              value={draft.paymentId}
              onChange={(event) => setField("paymentId", event.target.value)}
            />
          </Field>
          <Field label="Refund amount in paisa">
            <Input
              value={draft.refundAmount}
              onChange={(event) => setField("refundAmount", event.target.value)}
              inputMode="numeric"
            />
          </Field>
          <Field label="Invoice id (void)">
            <Input
              value={draft.invoiceId}
              onChange={(event) => setField("invoiceId", event.target.value)}
            />
          </Field>
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={
              !draft.invoiceId.trim() || adminInvoice.state.kind === "pending"
            }
            onClick={() => void loadAdminCreditInvoice(draft.invoiceId)}
          >
            Load invoice credit target
          </Button>
          <ResultView state={adminInvoice.state} />
          {creditTarget && (
            <div className="ws-details" aria-live="polite">
              <p>
                Invoice {creditTarget.invoiceNumber}: {creditTarget.status};
                total{" "}
                {formatMoney(creditTarget.totalPaisa, creditTarget.currency)};
                already applied{" "}
                {formatMoney(
                  creditTarget.creditAppliedPaisa,
                  creditTarget.currency,
                )}
                .
              </p>
              <p>
                Applying credits consumes the owner’s available balance up to
                this server-recorded invoice total. No amount or owner is
                supplied by this form.
              </p>
              {creditTarget.creditAppliedPaisa > 0 && (
                <p className="ws-notice" role="status">
                  This invoice already has a persisted credit application; the
                  operation will not consume credits again.
                </p>
              )}
              <ConfirmedButton
                action="Apply available credits"
                target={`invoice ${creditTarget.invoiceNumber}`}
                consequence={`up to ${formatMoney(creditTarget.totalPaisa, creditTarget.currency)} in available owner credits may be consumed`}
                disabled={
                  blocked ||
                  adminInvoice.state.kind === "pending" ||
                  creditAttemptedInvoiceId === creditTarget.id ||
                  creditTarget.creditAppliedPaisa > 0 ||
                  !["issued", "paid"].includes(creditTarget.status)
                }
                onConfirm={() => void applyCreditsToInvoice()}
              />
              {creditApplyMessage && (
                <p
                  className={`ws-notice ${creditApplyMessage.startsWith("Outcome remains unknown") ? "ws-notice-error" : ""}`}
                  role={
                    creditApplyMessage.startsWith("Outcome remains unknown")
                      ? "alert"
                      : "status"
                  }
                >
                  {creditApplyMessage}
                </p>
              )}
            </div>
          )}
          <Field label="Webhook event id (replay)">
            <Input
              value={draft.eventId}
              onChange={(event) => setField("eventId", event.target.value)}
            />
          </Field>
          <Field label="Reason for voiding the invoice">
            <select
              value={invoiceVoidReason}
              onChange={(event) => setInvoiceVoidReason(event.target.value)}
            >
              <option value="incorrect_amount">Incorrect amount</option>
              <option value="incorrect_tax">Incorrect tax</option>
              <option value="duplicate_invoice">Duplicate invoice</option>
              <option value="customer_request">Customer request</option>
              <option value="plan_changed">Plan changed</option>
              <option value="other">Other</option>
            </select>
          </Field>
          <Field label="Credit grant details (JSON)">
            <Input
              value={draft.adminBody}
              onChange={(event) => setField("adminBody", event.target.value)}
            />
          </Field>
          <Field label="User id (credit balance and history)">
            <Input
              value={draft.userId}
              onChange={(event) => setField("userId", event.target.value)}
            />
          </Field>
          <span className="ws-inline">
            <ConfirmedButton
              action="Refund payment"
              target={draft.paymentId || "selected payment"}
              consequence="a refund is issued to the customer through the provider"
              disabled={
                blocked ||
                !draft.paymentId.trim() ||
                !Number.isSafeInteger(Number(draft.refundAmount))
              }
              destructive
              onConfirm={() => void refundPayment()}
            />
            <ConfirmedButton
              action="Void invoice"
              target={draft.invoiceId || "selected invoice"}
              consequence="the invoice is permanently voided"
              disabled={blocked || !draft.invoiceId.trim()}
              destructive
              onConfirm={() => void voidInvoice()}
            />
            <ConfirmedButton
              action="Replay webhook"
              target={draft.eventId || "selected event"}
              consequence="the provider event is replayed through the application workflow"
              disabled={blocked || !draft.eventId.trim()}
              onConfirm={() => void replayWebhook()}
            />
            <ConfirmedButton
              action="Run dunning"
              target="all eligible subscriptions"
              consequence="dunning attempts are started immediately"
              disabled={blocked}
              onConfirm={() => void runDunning()}
            />
            <ConfirmedButton
              action="Grant credit"
              target="the JSON body recipient"
              consequence="a credit note is issued to the identified account"
              disabled={blocked || !parseJsonBody(draft.adminBody)}
              onConfirm={() => void grantCredit()}
            />
          </span>
          <span className="ws-inline">
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={admin.state.kind === "pending"}
              onClick={() =>
                void admin.runDecoded(dunningPath, objectResponseSchema)
              }
            >
              Read dunning config
            </Button>
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={admin.state.kind === "pending" || !draft.userId.trim()}
              onClick={() =>
                void admin.runDecoded(
                  creditBalancePath(draft.userId.trim()),
                  objectResponseSchema,
                )
              }
            >
              Read credit balance
            </Button>
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={admin.state.kind === "pending" || !draft.userId.trim()}
              onClick={() =>
                void admin.runDecoded(
                  creditHistoryPath(draft.userId.trim()),
                  objectResponseSchema,
                )
              }
            >
              Read credit history
            </Button>
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={admin.state.kind === "pending" || !draft.planId.trim()}
              onClick={() =>
                void admin.runDecoded(planPath(draft.planId.trim()), planSchema)
              }
            >
              Read plan detail
            </Button>
          </span>
          <ResultView state={admin.state} />
          <Field label="Plan name">
            <Input
              value={planName}
              maxLength={128}
              onChange={(event) => setPlanName(event.target.value)}
            />
          </Field>
          <Field label="Plan price in paisa">
            <Input
              value={planAmount}
              type="number"
              min={100}
              onChange={(event) => setPlanAmount(event.target.value)}
            />
          </Field>
          <Field label="Billing interval">
            <select
              value={planInterval}
              onChange={(event) => setPlanInterval(event.target.value)}
            >
              <option value="monthly">Monthly</option>
              <option value="quarterly">Quarterly</option>
              <option value="yearly">Yearly</option>
            </select>
          </Field>
          <span className="ws-inline">
            <Button
              type="button"
              disabled={blocked || !planInputValid}
              onClick={() => void savePlan("create")}
            >
              Create plan
            </Button>
            <ConfirmedButton
              action="Update plan"
              target={draft.planId}
              consequence="a new version is used for future plan selections"
              disabled={blocked || !draft.planId || !planInputValid}
              onConfirm={() => void savePlan("edit")}
            />
            <ConfirmedButton
              action="Archive plan"
              target={draft.planId}
              consequence="the plan is removed from future selections"
              disabled={blocked || !draft.planId}
              onConfirm={() => void savePlan("archive")}
            />
          </span>
        </Panel>
      )}

      {ambiguous && (
        <div className="ws-notice ws-notice-error" role="alert">
          <span>
            The result of “{lastAction}” is unknown because the response was
            lost. Conflicting commands are blocked until an authoritative read
            confirms the state.{" "}
          </span>
          {lastCommand.current ? (
            <Button
              type="button"
              size="sm"
              onClick={() => void resolveAmbiguous()}
            >
              Recover this request
            </Button>
          ) : (
            <span>
              Refresh the affected resource to inspect it. This request will not
              be sent again from this session.
            </span>
          )}
        </div>
      )}
      <Panel
        title="Last mutation"
        description={lastAction || "No mutation submitted in this session."}
      >
        <ResultView state={mutation.state} />
      </Panel>
    </Page>
  );
}
