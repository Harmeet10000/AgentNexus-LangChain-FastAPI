import { createFileRoute } from "@tanstack/react-router";
import AgentSaul from "../../../features/agent-saul/pages/AgentSaul";
import {
  RouteError,
  RouteNotFound,
  RoutePending,
} from "../../-RouteBoundaries";

export const Route = createFileRoute("/_workspace/agent-saul/")({
  component: () => <AgentSaul />,
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
