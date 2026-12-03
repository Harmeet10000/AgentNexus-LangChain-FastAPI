import { createRootRouteWithContext, Outlet } from "@tanstack/react-router";
import { useSyncExternalStore } from "react";
import { Page } from "../components/common/Page";
import { TenantIdentityProvider } from "../features/account/components/TenantSelector";
import type { ConsoleRouterContext } from "../routerContext";
import {
  getIdentityEpoch,
  getSessionSnapshot,
  subscribeSession,
} from "../workspace/sessionCoordinator";

export const Route = createRootRouteWithContext<ConsoleRouterContext>()({
  component: RootLayout,
  pendingComponent: () => (
    <Page title="Workspace" description="Loading the requested page…">
      <div className="ws-skeleton" role="status">
        Loading…
      </div>
    </Page>
  ),
  errorComponent: ({ reset }) => (
    <Page
      title="Page unavailable"
      description="The requested page could not be loaded. Retry the route or reload this page."
    >
      <button type="button" onClick={reset}>
        Retry
      </button>
    </Page>
  ),
  notFoundComponent: () => (
    <Page
      title="Page unavailable"
      description="Find a workspace tool in the navigation."
    />
  ),
});

function RootLayout() {
  const session = useSyncExternalStore(
    subscribeSession,
    getSessionSnapshot,
    getSessionSnapshot,
  );
  if (session.kind !== "authenticated") return <Outlet />;

  return (
    <TenantIdentityProvider key={getIdentityEpoch()}>
      <Outlet />
    </TenantIdentityProvider>
  );
}
