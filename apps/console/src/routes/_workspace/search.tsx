import { createFileRoute } from "@tanstack/react-router";
import Search from "../../features/search/pages/Search";
import { RouteError, RouteNotFound, RoutePending } from "../-RouteBoundaries";

export const Route = createFileRoute("/_workspace/search")({
  component: Search,
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
