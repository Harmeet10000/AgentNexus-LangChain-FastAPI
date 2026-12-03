import { createFileRoute } from "@tanstack/react-router";
import { AccountRouteView } from "./-AccountRouteView";

export const Route = createFileRoute("/verify-email")({
  component: () => <AccountRouteView route="account" />,
});
