import { Button } from "../components/ui/button";
import { Page } from "../components/common/Page";

export function RoutePending() {
  return (
    <Page title="Workspace" description="Loading the requested page…">
      <div className="ws-skeleton" role="status">
        Loading…
      </div>
    </Page>
  );
}

export function RouteError({ reset }: { reset: () => void }) {
  return (
    <Page
      title="Page unavailable"
      description="The requested page could not be loaded. Retry the route or reload this page."
    >
      <Button onClick={reset}>Retry</Button>
    </Page>
  );
}

export function RouteNotFound() {
  return (
    <Page
      title="Page unavailable"
      description="Find a workspace tool in the navigation."
    />
  );
}
