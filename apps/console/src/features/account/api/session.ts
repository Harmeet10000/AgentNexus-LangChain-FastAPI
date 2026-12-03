import * as Schema from "effect/Schema";
import { apiRequest, apiRequestDecoded, json } from "../../../lib/http/outcome";

const identityPath = "/api/v2/auth/me";
const refreshPath = "/api/v2/auth/refresh";

export async function withSessionCookieLock<T>(
  action: () => Promise<T>,
): Promise<T> {
  return navigator.locks
    ? navigator.locks.request("saul-console-session", action)
    : action();
}

export async function loadWorkspaceIdentity(
  signal: AbortSignal,
  allowRefresh = true,
) {
  const read = () =>
    apiRequestDecoded(identityPath, identitySchema, { signal });
  const first = await read();
  if (
    !allowRefresh ||
    first.kind === "success" ||
    first.error.status !== 401 ||
    signal.aborted
  )
    return first;

  // Refresh rotation is single-use. Serialize across tabs and recheck the
  // shared access cookie before spending the refresh credential.
  if (!navigator.locks) return first;
  return withSessionCookieLock(async () => {
    if (signal.aborted) return first;
    const current = await read();
    if (
      current.kind === "success" ||
      current.error.status !== 401 ||
      signal.aborted
    )
      return current;
    const refreshed = await apiRequest(refreshPath, {
      ...json("POST"),
      signal,
    });
    if (refreshed.kind === "failure") return refreshed;
    return read();
  });
}

export function cleanWorkspaceLocation(url: URL): string {
  const path = url.pathname.replace(/\/$/, "");
  if (path === "/console/auth/error") return url.pathname;
  if (path === "/console/auth/link/confirm") {
    const token = new URLSearchParams(url.hash.slice(1)).get("action_token");
    return token
      ? `${url.pathname}#${new URLSearchParams({ action_token: token })}`
      : url.pathname;
  }
  if (path === "/console/reset-password" || path === "/console/verify-email") {
    const token = new URLSearchParams(url.search).get("token");
    return token
      ? `${url.pathname}?${new URLSearchParams({ token })}`
      : url.pathname;
  }
  const params = new URLSearchParams(url.search);
  const previous = params.size;
  for (const key of Array.from(params.keys())) {
    if (/token|authorization|credential|password|secret|^code$/i.test(key))
      params.delete(key);
  }
  const query =
    params.size === previous ? url.search : params.size ? `?${params}` : "";
  const anchor = url.hash === "#workspace-content" ? url.hash : "";
  return url.pathname + query + anchor;
}

export const identitySchema = Schema.Struct({
  id: Schema.NonEmptyString,
  role: Schema.NonEmptyString,
  email: Schema.NonEmptyString,
  full_name: Schema.optionalKey(Schema.NullishOr(Schema.String)),
  fullName: Schema.optionalKey(Schema.NullishOr(Schema.String)),
});
export type Identity = Schema.Schema.Type<typeof identitySchema>;
