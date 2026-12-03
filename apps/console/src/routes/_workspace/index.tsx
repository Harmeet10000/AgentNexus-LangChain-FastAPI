import { createFileRoute } from "@tanstack/react-router";
import Overview from "../../features/home/pages/Overview";
import { RouteError, RouteNotFound, RoutePending } from "../-RouteBoundaries";

function OverviewRoute() {
  const { session } = Route.useRouteContext();
  if (session.kind !== "authenticated") return null;
  return <Overview identity={session.identity} />;
}

export const Route = createFileRoute("/_workspace/")({
  component: OverviewRoute,
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
