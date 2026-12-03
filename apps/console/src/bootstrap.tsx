import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { RouterProvider } from "@tanstack/react-router";
import { createConsoleRouter } from "@/router";
import { cleanWorkspaceLocation } from "@/features/account/api/session";
import { Toaster } from "@/components/ui/sonner";
import { clearNotifications } from "@/lib/notifications";
import {
  getIdentityEpoch,
  subscribeSession,
} from "@/workspace/sessionCoordinator";
import "@/styles.css";
import "sonner/dist/styles.css";

const locationBeforeRouter =
  window.location.pathname + window.location.search + window.location.hash;
const cleanedLocation = cleanWorkspaceLocation(new URL(window.location.href));
if (cleanedLocation !== locationBeforeRouter) {
  window.history.replaceState(null, "", cleanedLocation);
}
let identityEpoch = getIdentityEpoch();
const router = createConsoleRouter({ identityEpoch });

router.subscribe("onRendered", ({ fromLocation, pathChanged }) => {
  if (!fromLocation || !pathChanged) return;
  document.getElementById("workspace-content")?.focus({ preventScroll: true });
});

subscribeSession(() => {
  const nextEpoch = getIdentityEpoch();
  if (nextEpoch === identityEpoch) return;
  identityEpoch = nextEpoch;
  router.update({ context: { identityEpoch } });
  void router.invalidate();
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <RouterProvider router={router} />
    <Toaster />
  </StrictMode>,
);

for (const eventName of [
  "tenant:changed",
  "workspace:identity-changed",
  "auth:logout",
  "auth:expired",
  "auth:forbidden",
]) {
  window.addEventListener(eventName, clearNotifications);
}
