import { createFileRoute } from "@tanstack/react-router";
import Crawler from "../../../features/crawler/pages/Crawler";
import {
  RouteError,
  RouteNotFound,
  RoutePending,
} from "../../-RouteBoundaries";

export const Route = createFileRoute("/_workspace/crawler/")({
  component: Crawler,
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
