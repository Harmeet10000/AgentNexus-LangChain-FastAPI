import {
  createFileRoute,
  Link,
  Outlet,
  redirect,
  useRouterState,
} from "@tanstack/react-router";
import { useSyncExternalStore } from "react";
import { Button } from "../components/ui/button";
import { Page } from "../components/common/Page";
import WorkspaceFrame from "../layouts/workspace/WorkspaceFrame";
import {
  getIdentityEpoch,
  invalidateIdentity,
  resolveSession,
  subscribeSession,
  getSessionSnapshot,
} from "../workspace/sessionCoordinator";
import { validateReturnTo, workspaceCapabilities } from "./navigation";

export const Route = createFileRoute("/_workspace")({
  beforeLoad: async ({ abortController, context }) => {
    const startEpoch = context.identityEpoch;
    const session = await resolveSession(abortController.signal);
    abortController.signal.throwIfAborted();
    if (startEpoch !== getIdentityEpoch()) {
      throw new DOMException("Session identity changed", "AbortError");
    }
    if (session.kind === "anonymous") {
      throw redirect({
        to: "/account",
        search: { return_to: validateReturnTo(window.location.pathname) },
        replace: true,
      });
    }
    return { session, identityEpoch: getIdentityEpoch() };
  },
  component: WorkspaceLayout,
  pendingComponent: () => (
    <Page title="Workspace" description="Checking your session.">
      <div className="ws-skeleton" role="status">
        Loading workspace…
      </div>
    </Page>
  ),
  errorComponent: ({ reset }) => (
    <Page
      title="Workspace unavailable"
      description="The requested workspace could not be loaded."
    >
      <Button onClick={reset}>Retry</Button>
    </Page>
  ),
  notFoundComponent: () => (
    <Page
      title="Page unavailable"
      description="Find a workspace tool in the navigation."
    />
  ),
});

function WorkspaceLayout() {
  const { session } = Route.useRouteContext();
  const pathname = useRouterState({
    select: (state) => state.location.pathname,
  });
  const route =
    pathname
      .replace(/^\/console\/?/, "")
      .replace(/^\/+/, "")
      .split("/")[0] ?? "";
  const current = useSyncExternalStore(
    subscribeSession,
    getSessionSnapshot,
    getSessionSnapshot,
  );
  const capabilities = workspaceCapabilities();
  const feedbackRoute = route === "retrieval-feedback";

  if (current !== session) {
    return (
      <WorkspaceFrame route={route} user={null}>
        <Page title="Workspace" description="Checking your session.">
          <div className="ws-skeleton" role="status">
            Loading workspace…
          </div>
        </Page>
      </WorkspaceFrame>
    );
  }

  const activeSession = session;
  const user =
    activeSession.kind === "authenticated" ? activeSession.identity : null;
  const unavailable =
    (feedbackRoute && !capabilities.feedback) ||
    (!feedbackRoute && !capabilities.workspace);

  const body = unavailable ? (
    <Page
      title="Page unavailable"
      description="This workspace tool is disabled in this deployment."
    />
  ) : activeSession.kind === "unavailable" ? (
    <Page title="Workspace unavailable" description={activeSession.message}>
      <Button
        onClick={() => {
          invalidateIdentity();
          void resolveSession();
        }}
      >
        Retry connection
      </Button>
    </Page>
  ) : activeSession.kind === "restricted" ? (
    <Page
      title="Workspace access restricted"
      description={activeSession.message}
    >
      <Button asChild>
        <Link to="/account" search={{ return_to: undefined }}>
          Manage account access
        </Link>
      </Button>
    </Page>
  ) : (
    <Outlet />
  );

  return (
    <WorkspaceFrame route={route} user={user}>
      {body}
    </WorkspaceFrame>
  );
}
