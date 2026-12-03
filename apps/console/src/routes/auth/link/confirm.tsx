import { createFileRoute } from "@tanstack/react-router";
import { AccountRouteView } from "../../-AccountRouteView";

export const Route = createFileRoute("/auth/link/confirm")({
  component: () => <AccountRouteView route="auth" />,
});
