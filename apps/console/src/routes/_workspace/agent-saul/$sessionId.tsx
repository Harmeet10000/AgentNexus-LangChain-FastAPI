import { createFileRoute, notFound } from "@tanstack/react-router";
import AgentSaul from "../../../features/agent-saul/pages/AgentSaul";
import {
  RouteError,
  RouteNotFound,
  RoutePending,
} from "../../-RouteBoundaries";

export const Route = createFileRoute("/_workspace/agent-saul/$sessionId")({
  beforeLoad: ({ params }) => {
    if (
      !/^[a-z\d._:-]{1,255}$/i.test(params.sessionId) ||
      [".", ".."].includes(params.sessionId)
    )
      throw notFound();
  },
  component: () => <AgentSaul initialSessionId={Route.useParams().sessionId} />,
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
