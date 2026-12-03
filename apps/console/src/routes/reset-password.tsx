import { createFileRoute } from "@tanstack/react-router";
import { AccountRouteView } from "./-AccountRouteView";

export const Route = createFileRoute("/reset-password")({
  component: () => <AccountRouteView route="account" />,
});
