import { createFileRoute } from "@tanstack/react-router";
import { RouteNotFound } from "./-RouteBoundaries";

export const Route = createFileRoute("/$")({
  component: RouteNotFound,
});
