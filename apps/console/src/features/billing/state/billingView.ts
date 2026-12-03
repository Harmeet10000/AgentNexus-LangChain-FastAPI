import * as Data from "effect/Data";
import type { Plan, Subscription } from "../api/contracts";

export type PlanAvailability = Data.TaggedEnum<{
  Available: { readonly plan: Plan };
  Archived: { readonly plan: Plan };
}>;

export const PlanAvailabilityCase = Data.taggedEnum<PlanAvailability>();

export function planAvailability(plan: Plan): PlanAvailability {
  return plan.isActive
    ? PlanAvailabilityCase["Available"]({ plan })
    : PlanAvailabilityCase["Archived"]({ plan });
}

export type BillingView = Data.TaggedEnum<{
  Empty: {};
  Loading: { readonly subscriptionId: string; readonly requestId: number };
  Ready: {
    readonly subscriptionId: string;
    readonly requestId: number;
    readonly subscription: Subscription;
  };
  Invalid: { readonly subscriptionId: string; readonly requestId: number };
  Failed: {
    readonly subscriptionId: string;
    readonly requestId: number;
    readonly message: string;
  };
}>;

export const BillingViewCase = Data.taggedEnum<BillingView>();

export type BillingViewEvent = Data.TaggedEnum<{
  Select: { readonly subscriptionId: string; readonly requestId: number };
  Loaded: {
    readonly subscriptionId: string;
    readonly requestId: number;
    readonly subscription: Subscription;
  };
  InvalidResponse: {
    readonly subscriptionId: string;
    readonly requestId: number;
  };
  Failed: {
    readonly subscriptionId: string;
    readonly requestId: number;
    readonly message: string;
  };
  Clear: {};
}>;

export const BillingViewEventCase = Data.taggedEnum<BillingViewEvent>();

export function transitionBillingView(
  state: BillingView,
  event: BillingViewEvent,
): BillingView {
  switch (event._tag) {
    case "Select":
      return BillingViewCase["Loading"]({
        subscriptionId: event.subscriptionId,
        requestId: event.requestId,
      });
    case "Loaded":
      return state._tag === "Loading" &&
        state.subscriptionId === event.subscriptionId &&
        state.requestId === event.requestId
        ? BillingViewCase["Ready"](event)
        : state;
    case "InvalidResponse":
      return state._tag === "Loading" &&
        state.subscriptionId === event.subscriptionId &&
        state.requestId === event.requestId
        ? BillingViewCase["Invalid"](event)
        : state;
    case "Failed":
      return state._tag === "Loading" &&
        state.subscriptionId === event.subscriptionId &&
        state.requestId === event.requestId
        ? BillingViewCase["Failed"](event)
        : state;
    case "Clear":
      return BillingViewCase["Empty"]();
  }
  return assertNever(event);
}

function assertNever(value: never): never {
  throw new Error(`Unhandled billing view event: ${String(value)}`);
}
