import { createFileRoute, notFound } from "@tanstack/react-router";
import Documents from "../../../features/documents/pages/Documents";
import {
  RouteError,
  RouteNotFound,
  RoutePending,
} from "../../-RouteBoundaries";

export const Route = createFileRoute("/_workspace/documents/$documentId")({
  beforeLoad: ({ params }) => {
    if (
      !/^[a-z\d._:-]{1,255}$/i.test(params.documentId) ||
      [".", ".."].includes(params.documentId)
    )
      throw notFound();
  },
  component: () => (
    <Documents initialDocumentId={Route.useParams().documentId} />
  ),
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
