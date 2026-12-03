import { createFileRoute } from "@tanstack/react-router";
import { AccountRouteView } from "../-AccountRouteView";

export const Route = createFileRoute("/auth/error")({
  component: () => <AccountRouteView route="auth" />,
});
