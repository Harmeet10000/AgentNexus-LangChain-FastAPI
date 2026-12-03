import { createFileRoute } from "@tanstack/react-router";
import { AccountRouteView } from "./-AccountRouteView";
import { validateReturnTo } from "./navigation";

export const Route = createFileRoute("/account")({
  validateSearch: (search: Record<string, unknown>) => ({
    return_to: validateReturnTo(search["return_to"]),
  }),
  component: AccountRouteView,
});
