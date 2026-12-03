import { describe, expect, test } from "bun:test";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import {
  availableActions,
  creditBalancePath,
  formatMoney,
  parseJsonBody,
  reconcileBilling,
  safePaymentUrl,
  subscriptionListSchema,
  subscriptionSchema,
  paymentSchema,
  type Payment,
  type Subscription,
} from "./BillingContracts";

function subscription(
  status: string,
  extra: Record<string, unknown> = {},
): Subscription {
  const parsed = Schema.decodeUnknownResult(subscriptionSchema)({
    id: "sub-1",
    userId: "user-1",
    planId: "plan-1",
    status,
    cancelAtPeriodEnd: false,
    retryCount: 0,
    currencyDisplay: "INR",
    version: 1,
    remoteSync: "synced",
    createdAt: "2026-01-01T00:00:00Z",
    updatedAt: "2026-01-01T00:00:00Z",
    ...extra,
  });
  if (Result.isFailure(parsed)) throw new Error("Invalid subscription fixture");
  return parsed.success;
}

function payment(status: string): Payment {
  const parsed = Schema.decodeUnknownResult(paymentSchema)({
    id: "pay-1",
    subscriptionId: "sub-1",
    razorpayPaymentId: "rp-1",
    amount: 10000,
    currency: "INR",
    status,
    refundAmount: 0,
    createdAt: "2026-01-01T00:00:00Z",
  });
  if (Result.isFailure(parsed)) throw new Error("Invalid payment fixture");
  return parsed.success;
}

describe("billing reconciliation views", () => {
  test("pending payment is never displayed as success", () => {
    const created = reconcileBilling(
      subscription("created"),
      payment("captured"),
    );
    expect(created.tone).toBe("pending");
    expect(created.paymentId).toBe("pay-1");
    expect(created.paymentStatus).toBe("captured");
    expect(created.label.includes("awaiting subscription confirmation")).toBe(
      true,
    );

    const active = reconcileBilling(
      subscription("active"),
      payment("captured"),
    );
    expect(active.tone).toBe("active");
    expect(active.label.includes("backend confirmed")).toBe(true);
  });

  test("attention and closed states are distinct", () => {
    expect(reconcileBilling(subscription("past_due"), null).tone).toBe(
      "attention",
    );
    expect(reconcileBilling(subscription("halted"), null).tone).toBe(
      "attention",
    );
    expect(reconcileBilling(subscription("cancelled"), null).tone).toBe(
      "closed",
    );
    expect(reconcileBilling(subscription("expired"), null).tone).toBe("closed");
  });

  test("available actions follow the server status", () => {
    expect(availableActions("active").includes("change-plan")).toBe(true);
    expect(availableActions("active").includes("cancel")).toBe(true);
    expect(availableActions("paused").join(",")).toBe("resume,cancel");
    expect(availableActions("cancelled").length).toBe(0);
  });

  test("checkout handoff accepts only safe https destinations", () => {
    expect(
      safePaymentUrl("https://checkout.example.com/pay")?.includes("https://"),
    ).toBe(true);
    expect(safePaymentUrl("http://checkout.example.com/pay") === null).toBe(
      true,
    );
    expect(safePaymentUrl("javascript:alert(1)") === null).toBe(true);
    expect(
      safePaymentUrl("https://user:pass@checkout.example.com") === null,
    ).toBe(true);
    expect(safePaymentUrl(null) === null).toBe(true);
  });

  test("json bodies reject non-objects and malformed input", () => {
    expect(Object.keys(parseJsonBody("") ?? {}).length).toBe(0);
    expect(parseJsonBody('{"days":7}')?.["days"]).toBe(7);
    expect(parseJsonBody("[1,2]") === null).toBe(true);
    expect(parseJsonBody("{") === null).toBe(true);
  });

  test("decodes subscription list envelopes and rejects malformed lists", () => {
    const raw = subscription("active");
    expect(
      Result.isSuccess(
        Schema.decodeUnknownResult(subscriptionListSchema)({
          items: [raw],
          total: 1,
          limit: 20,
          offset: 0,
        }),
      ),
    ).toBe(true);
    expect(
      Result.isFailure(
        Schema.decodeUnknownResult(subscriptionListSchema)({ nope: [] }),
      ),
    ).toBe(true);
    expect(creditBalancePath("a b")).toBe("/api/v2/credits/balance/a%20b");
    expect(formatMoney(12345, "INR").includes("123.45")).toBe(true);
  });
});
