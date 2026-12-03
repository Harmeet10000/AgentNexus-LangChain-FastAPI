import { setActiveTenantId } from "./consoleApi";

export const TENANT_CHANGED_EVENT = "tenant:changed";

type TenantEventTarget = Pick<
  EventTarget,
  "addEventListener" | "dispatchEvent" | "removeEventListener"
>;

export function activateTenant(
  tenantId: string,
  target: TenantEventTarget = window,
): void {
  setActiveTenantId(tenantId);
  target.dispatchEvent(
    new CustomEvent<{ tenantId: string }>(TENANT_CHANGED_EVENT, {
      detail: { tenantId },
    }),
  );
}

export function subscribeToTenantChanged(
  callback: () => void,
  target: TenantEventTarget = window,
): () => void {
  const listener = () => callback();
  target.addEventListener(TENANT_CHANGED_EVENT, listener);
  return () => target.removeEventListener(TENANT_CHANGED_EVENT, listener);
}
