import { useEffect, useSyncExternalStore } from "react";
import Account from "../features/account/pages/Account";
import WorkspaceFrame from "../layouts/workspace/WorkspaceFrame";
import {
  getSessionSnapshot,
  notifyIdentityChanged,
  resolveSession,
  subscribeSession,
} from "../workspace/sessionCoordinator";

export function AccountRouteView({ route = "account" }: { route?: string }) {
  const session = useSyncExternalStore(
    subscribeSession,
    getSessionSnapshot,
    getSessionSnapshot,
  );

  useEffect(() => {
    void resolveSession().catch(() => undefined);
  }, []);

  const signedIn = session.kind === "authenticated";
  return (
    <WorkspaceFrame route={route} user={signedIn ? session.identity : null}>
      <Account
        signedIn={signedIn}
        signedOut={
          session.kind === "anonymous" && session.reason === "signed-out"
        }
        onIdentityChanged={notifyIdentityChanged}
      />
    </WorkspaceFrame>
  );
}
