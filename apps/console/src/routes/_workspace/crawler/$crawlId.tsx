import { createFileRoute, notFound } from "@tanstack/react-router";
import Crawler from "../../../features/crawler/pages/Crawler";
import {
  RouteError,
  RouteNotFound,
  RoutePending,
} from "../../-RouteBoundaries";

export const Route = createFileRoute("/_workspace/crawler/$crawlId")({
  beforeLoad: ({ params }) => {
    if (
      !/^[a-z\d._:-]{1,255}$/i.test(params.crawlId) ||
      [".", ".."].includes(params.crawlId)
    )
      throw notFound();
  },
  component: () => <Crawler initialCrawlId={Route.useParams().crawlId} />,
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
