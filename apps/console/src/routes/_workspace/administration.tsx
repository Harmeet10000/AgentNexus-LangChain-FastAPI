import { createFileRoute } from "@tanstack/react-router";
import { useTenantIdentity } from "../../features/account/components/TenantSelector";
import { Administration } from "../../features/account/pages/Account";
import { Page } from "../../components/common/Page";
import { RouteError, RouteNotFound, RoutePending } from "../-RouteBoundaries";

function AdministrationRoute() {
  const { session } = Route.useRouteContext();
  const { options, tenantId } = useTenantIdentity();
  if (session.kind !== "authenticated") return null;
  const canManageCorpus = options.some(
    (entry) => entry.tenantId === tenantId && entry.canManageCorpus === true,
  );
  if (canManageCorpus || ["admin", "moderator"].includes(session.identity.role))
    return <Administration role={session.identity.role} />;
  return (
    <Page
      title="Access restricted"
      description="This account does not have access to Administration."
    />
  );
}

export const Route = createFileRoute("/_workspace/administration")({
  component: AdministrationRoute,
  pendingComponent: RoutePending,
  errorComponent: RouteError,
  notFoundComponent: RouteNotFound,
});
