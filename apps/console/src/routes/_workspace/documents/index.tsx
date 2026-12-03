import { createFileRoute } from "@tanstack/react-router";
import Documents from "../../../features/documents/pages/Documents";
import {
  RouteError,
  RouteNotFound,
  RoutePending,
} from "../../-RouteBoundaries";

export const Route = createFileRoute("/_workspace/documents/")({
  component: () => <Documents />,
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
