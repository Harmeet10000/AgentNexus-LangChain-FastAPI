import { createFileRoute, Outlet } from "@tanstack/react-router";
import { RunProvider } from "../../../features/agent-saul/components/RunProvider";
import {
  RouteError,
  RouteNotFound,
  RoutePending,
} from "../../-RouteBoundaries";

export const Route = createFileRoute("/_workspace/agent-saul")({
  component: () => (
    <RunProvider>
      <Outlet />
    </RunProvider>
  ),
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
