import { createFileRoute } from "@tanstack/react-router";
import Billing from "../../../features/billing/pages/Billing";
import {
  RouteError,
  RouteNotFound,
  RoutePending,
} from "../../-RouteBoundaries";

function BillingRoute() {
  const { session } = Route.useRouteContext();
  if (session.kind !== "authenticated") return null;
  return <Billing canAdminister={session.identity.role === "admin"} />;
}

export const Route = createFileRoute("/_workspace/billing/")({
  component: BillingRoute,
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
