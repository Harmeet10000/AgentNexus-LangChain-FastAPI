import { createFileRoute, notFound } from "@tanstack/react-router";
import Billing from "../../../features/billing/pages/Billing";
import {
  RouteError,
  RouteNotFound,
  RoutePending,
} from "../../-RouteBoundaries";

function BillingDetailRoute() {
  const { subscriptionId } = Route.useParams();
  const { session } = Route.useRouteContext();
  if (session.kind !== "authenticated") return null;
  return (
    <Billing
      canAdminister={session.identity.role === "admin"}
      initialSubscriptionId={subscriptionId}
    />
  );
}

export const Route = createFileRoute("/_workspace/billing/$subscriptionId")({
  beforeLoad: ({ params }) => {
    if (
      !/^[a-z\d._:-]{1,255}$/i.test(params.subscriptionId) ||
      [".", ".."].includes(params.subscriptionId)
    )
      throw notFound();
  },
  component: BillingDetailRoute,
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
