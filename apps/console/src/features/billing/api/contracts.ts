import * as Schema from "effect/Schema";

export const apiRoot = "/api/v2";

export const subscriptionStatuses = [
  "created",
  "authenticated",
  "active",
  "past_due",
  "halted",
  "cancelled",
  "paused",
  "expired",
] as const;

const decimalish = Schema.Union([Schema.Number, Schema.String]);
const attributes = Schema.Record(Schema.String, Schema.Unknown);

export const planSchema = Schema.Struct({
  id: Schema.String,
  parentPlanId: Schema.optionalKey(Schema.NullOr(Schema.String)),
  razorpayPlanId: Schema.optionalKey(Schema.NullOr(Schema.String)),
  name: Schema.String,
  description: Schema.optionalKey(Schema.NullOr(Schema.String)),
  amount: Schema.Int,
  currency: Schema.String,
  interval: Schema.String,
  intervalCount: Schema.Int,
  trialPeriodDays: Schema.Int,
  taxRate: decimalish,
  refundPolicy: Schema.String,
  isActive: Schema.Boolean,
  features: attributes,
  metadata: attributes,
  createdAt: Schema.String,
  updatedAt: Schema.String,
});

export const subscriptionSchema = Schema.Struct({
  id: Schema.String,
  userId: Schema.String,
  planId: Schema.String,
  plan: Schema.optionalKey(Schema.NullOr(attributes)),
  razorpaySubscriptionId: Schema.optionalKey(Schema.NullOr(Schema.String)),
  status: Schema.Literals(subscriptionStatuses),
  currentPeriodStart: Schema.optionalKey(Schema.NullOr(Schema.String)),
  currentPeriodEnd: Schema.optionalKey(Schema.NullOr(Schema.String)),
  trialEnd: Schema.optionalKey(Schema.NullOr(Schema.String)),
  cancelAtPeriodEnd: Schema.Boolean,
  pauseStart: Schema.optionalKey(Schema.NullOr(Schema.String)),
  pauseEnd: Schema.optionalKey(Schema.NullOr(Schema.String)),
  retryCount: Schema.Int,
  currencyDisplay: Schema.String,
  version: Schema.Int,
  remoteSync: Schema.Literals([
    "synced",
    "pending",
    "retryable_failure",
    "permanent_failure",
  ]),
  observedPlanId: Schema.optionalKey(Schema.NullOr(Schema.String)),
  entitlementUntil: Schema.optionalKey(Schema.NullOr(Schema.String)),
  cancellationRequestedAt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  paymentUrl: Schema.optionalKey(Schema.NullOr(Schema.String)),
  createdAt: Schema.String,
  updatedAt: Schema.String,
});

export const paymentSchema = Schema.Struct({
  id: Schema.String,
  subscriptionId: Schema.String,
  invoiceId: Schema.optionalKey(Schema.NullOr(Schema.String)),
  razorpayPaymentId: Schema.String,
  amount: Schema.Int,
  currency: Schema.String,
  status: Schema.String,
  method: Schema.optionalKey(Schema.NullOr(Schema.String)),
  capturedAt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  failedAt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  errorCode: Schema.optionalKey(Schema.NullOr(Schema.String)),
  errorDescription: Schema.optionalKey(Schema.NullOr(Schema.String)),
  refundAmount: decimalish,
  createdAt: Schema.String,
});

export const refundResponseSchema = Schema.Struct({
  id: Schema.String,
  razorpayRefundId: Schema.String,
  paymentId: Schema.String,
  amount: Schema.Int,
  currency: Schema.String,
  status: Schema.String,
  createdAt: Schema.String,
});
export const objectResponseSchema = Schema.Record(
  Schema.String,
  Schema.Unknown,
);

export const invoiceSchema = Schema.Struct({
  id: Schema.String,
  invoiceNumber: Schema.String,
  subscriptionId: Schema.String,
  paymentId: Schema.optionalKey(Schema.NullOr(Schema.String)),
  status: Schema.String,
  subtotal: decimalish,
  taxRate: decimalish,
  taxAmount: decimalish,
  total: decimalish,
  creditApplied: decimalish,
  currency: Schema.String,
  sellerGstin: Schema.String,
  buyerGstin: Schema.optionalKey(Schema.NullOr(Schema.String)),
  placeOfSupply: Schema.String,
  sacCode: Schema.String,
  cgstAmount: decimalish,
  sgstAmount: decimalish,
  igstAmount: decimalish,
  issuedAt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  dueAt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  paidAt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  pdfUrl: Schema.optionalKey(Schema.NullOr(Schema.String)),
  lineItems: Schema.Array(
    Schema.Struct({
      planName: Schema.String,
      description: Schema.optionalKey(Schema.NullOr(Schema.String)),
      quantity: Schema.Int,
      unitPrice: decimalish,
      amount: decimalish,
      taxAmount: decimalish,
      sacCode: Schema.String,
    }),
  ),
  createdAt: Schema.String,
});

export const subscriptionListSchema = Schema.Struct({
  items: Schema.Array(subscriptionSchema),
  total: Schema.Int,
  limit: Schema.Int,
  offset: Schema.Int,
});
export const invoiceListSchema = Schema.Struct({
  items: Schema.Array(invoiceSchema),
  total: Schema.Int,
  limit: Schema.Int,
  offset: Schema.Int,
});
export const creditApplicationSchema = Schema.Struct({
  creditApplied: Schema.Int,
  creditAppliedRupees: Schema.Number,
  cashDue: Schema.Int,
  cashDueRupees: Schema.Number,
  creditsConsumed: Schema.Array(
    Schema.Struct({
      creditId: Schema.String,
      consumedAmount: Schema.Int,
      remainingBalance: Schema.Int,
    }),
  ),
  invoicePaidInFull: Schema.Boolean,
});
export const creditInvoiceTargetSchema = Schema.Struct({
  id: Schema.String,
  invoiceNumber: Schema.String,
  status: Schema.String,
  totalPaisa: Schema.Int,
  creditAppliedPaisa: Schema.Int,
  currency: Schema.String,
});
export const planListSchema = Schema.Array(planSchema);
export const paymentListSchema = Schema.Array(paymentSchema);
export const prorationSchema = Schema.Struct({
  subscriptionId: Schema.String,
  currentPlanId: Schema.String,
  newPlanId: Schema.String,
  effectiveDate: Schema.String,
  remainingFraction: decimalish,
  currentPlanProrated: Schema.Int,
  newPlanProrated: Schema.Int,
  prorationAmount: Schema.Int,
  taxAmount: Schema.Int,
  totalAmount: Schema.Int,
  direction: Schema.Literals(["upgrade", "downgrade", "no_change"]),
});

export type Plan = Schema.Schema.Type<typeof planSchema>;
export type Subscription = Schema.Schema.Type<typeof subscriptionSchema>;
export type Payment = Schema.Schema.Type<typeof paymentSchema>;
export type Invoice = Schema.Schema.Type<typeof invoiceSchema>;
export type CreditApplication = Schema.Schema.Type<
  typeof creditApplicationSchema
>;
export type CreditInvoiceTarget = Schema.Schema.Type<
  typeof creditInvoiceTargetSchema
>;
export type Proration = Schema.Schema.Type<typeof prorationSchema>;
export type SubscriptionStatus = Subscription["status"];

export type BillingTone =
  "pending" | "active" | "attention" | "closed" | "unknown";

export type ReconciledBilling = {
  subscriptionId: string;
  subscriptionStatus: string;
  paymentId?: string;
  paymentStatus?: string;
  label: string;
  tone: BillingTone;
};

export function reconcileBilling(
  subscription: Subscription,
  payment: Payment | null,
): ReconciledBilling {
  const attached = payment
    ? { paymentId: payment.id, paymentStatus: payment.status }
    : {};
  const base = {
    subscriptionId: subscription.id,
    subscriptionStatus: subscription.status,
    ...attached,
  };
  switch (subscription.status) {
    case "active":
      return { ...base, label: "Active — backend confirmed", tone: "active" };
    case "created":
    case "authenticated":
      return {
        ...base,
        label:
          payment?.status === "captured"
            ? "Payment captured — awaiting subscription confirmation"
            : "Pending payment — refresh to confirm",
        tone: "pending",
      };
    case "past_due":
    case "halted":
      return { ...base, label: "Payment needs attention", tone: "attention" };
    case "paused":
      return { ...base, label: "Paused", tone: "pending" };
    case "cancelled":
    case "expired":
      return { ...base, label: "Closed — no active billing", tone: "closed" };
  }
}

export type SubscriptionAction =
  "change-plan" | "trial-extension" | "pause" | "resume" | "cancel";

export function availableActions(
  status: SubscriptionStatus,
): SubscriptionAction[] {
  switch (status) {
    case "active":
      return ["change-plan", "trial-extension", "pause", "cancel"];
    case "paused":
      return ["resume", "cancel"];
    case "created":
    case "authenticated":
    case "past_due":
    case "halted":
      return ["cancel"];
    case "cancelled":
    case "expired":
      return [];
  }
}

export function actionLabel(action: SubscriptionAction): string {
  switch (action) {
    case "change-plan":
      return "Change plan";
    case "trial-extension":
      return "Request trial extension";
    case "pause":
      return "Pause";
    case "resume":
      return "Resume";
    case "cancel":
      return "Cancel";
  }
}

export function actionConsequence(action: SubscriptionAction): string {
  switch (action) {
    case "change-plan":
      return "the current subscription moves to the selected plan after preview";
    case "trial-extension":
      return "the trial end date may change; the backend decides eligibility";
    case "pause":
      return "billing pauses for the requested duration";
    case "resume":
      return "billing resumes on the backend-confirmed schedule";
    case "cancel":
      return "the subscription stops according to the selected cancellation timing";
  }
}

export function numeric(value: number | string | null | undefined): number {
  if (value === null || value === undefined) return 0;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

export function formatMoney(
  value: number | string | null | undefined,
  currency: string,
): string {
  return formatCurrencyValue(numeric(value) / 100, currency);
}

export function formatRupees(
  value: number | string | null | undefined,
  currency: string,
): string {
  return formatCurrencyValue(numeric(value), currency);
}

function formatCurrencyValue(value: number, currency: string): string {
  try {
    return new Intl.NumberFormat(undefined, {
      style: "currency",
      currency,
    }).format(value);
  } catch {
    return `${value} ${currency}`;
  }
}

export function formatDate(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? "Unavailable" : date.toLocaleString();
}

export function safePaymentUrl(
  value: string | null | undefined,
): string | null {
  if (!value) return null;
  try {
    const target = new URL(value);
    if (target.protocol !== "https:" || target.username || target.password)
      return null;
    return target.toString();
  } catch {
    return null;
  }
}

export function parseJsonBody(value: string): Record<string, unknown> | null {
  if (!value.trim()) return {};
  try {
    const parsed: unknown = JSON.parse(value);
    if (
      typeof parsed === "object" &&
      parsed !== null &&
      !Array.isArray(parsed)
    ) {
      return parsed as Record<string, unknown>;
    }
    return null;
  } catch {
    return null;
  }
}

export const listPlansPath = `${apiRoot}/plans`;
export const listSubscriptionsPath = `${apiRoot}/subscriptions`;
export const listInvoicesPath = `${apiRoot}/invoices`;
export const creditsPath = `${apiRoot}/credits`;
export const dunningPath = `${apiRoot}/admin/billing/dunning`;

export function planPath(planId: string): string {
  return `${apiRoot}/plans/${encodeURIComponent(planId)}`;
}

export function subscriptionPath(subscriptionId: string): string {
  return `${apiRoot}/subscriptions/${encodeURIComponent(subscriptionId)}`;
}

export function changePreviewPath(subscriptionId: string): string {
  return `${subscriptionPath(subscriptionId)}/change-preview`;
}

export function paymentsPath(subscriptionId: string): string {
  return `${subscriptionPath(subscriptionId)}/payments`;
}

export function paymentPath(paymentId: string): string {
  return `${apiRoot}/payments/${encodeURIComponent(paymentId)}`;
}

export function invoicePath(invoiceId: string): string {
  return `${apiRoot}/invoices/${encodeURIComponent(invoiceId)}`;
}

export function adminCreditApplicationPath(invoiceId: string): string {
  const query = new URLSearchParams({ invoice_id: invoiceId });
  return `${apiRoot}/admin/billing/credits/apply-to-invoice?${query}`;
}

export function adminCreditInvoiceTargetPath(invoiceId: string): string {
  return `${apiRoot}/admin/billing/credits/invoices/${encodeURIComponent(invoiceId)}`;
}

export function refundPath(paymentId: string): string {
  return `${paymentPath(paymentId)}/refund`;
}

export function webhookReplayPath(eventId: string): string {
  return `${apiRoot}/admin/billing/webhooks/${encodeURIComponent(eventId)}/replay`;
}

export function creditBalancePath(userId: string): string {
  return `${apiRoot}/credits/balance/${encodeURIComponent(userId)}`;
}

export function creditHistoryPath(userId: string): string {
  return `${apiRoot}/credits/history/${encodeURIComponent(userId)}`;
}

export type BillingDraft = {
  customerEmail: string;
  customerPhone: string;
  planId: string;
  newPlanId: string;
  subscriptionId: string;
  paymentId: string;
  invoiceId: string;
  eventId: string;
  userId: string;
  cancelAtPeriodEnd: boolean;
  reason: string;
  pauseDays: string;
  refundAmount: string;
  adminBody: string;
  limit: string;
  offset: string;
};

export const emptyBillingDraft: BillingDraft = {
  customerEmail: "",
  customerPhone: "",
  planId: "",
  newPlanId: "",
  subscriptionId: "",
  paymentId: "",
  invoiceId: "",
  eventId: "",
  userId: "",
  cancelAtPeriodEnd: true,
  reason: "",
  pauseDays: "",
  refundAmount: "",
  adminBody: "",
  limit: "20",
  offset: "0",
};
