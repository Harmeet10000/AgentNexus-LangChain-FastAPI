import { createFileRoute } from "@tanstack/react-router";
import RetrievalFeedback from "../../features/retrieval-feedback/pages/RetrievalFeedback";
import { RouteError, RouteNotFound, RoutePending } from "../-RouteBoundaries";

export const Route = createFileRoute("/_workspace/retrieval-feedback")({
  component: RetrievalFeedback,
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
