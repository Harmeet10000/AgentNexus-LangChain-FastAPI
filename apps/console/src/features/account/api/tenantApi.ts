import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import { ApiRequestError, requestConsole } from "../../../lib/http/consoleApi";

const tenantOptionSchema = Schema.Struct({
  tenantId: Schema.String,
  displayName: Schema.String,
  canManageCorpus: Schema.Boolean,
});
export type TenantOption = {
  tenantId: string;
  displayName: string;
  canManageCorpus?: boolean;
};

const tenantOptionsSchema = Schema.Struct({
  tenants: Schema.Array(tenantOptionSchema),
});

export async function listTenantOptions(): Promise<TenantOption[]> {
  const value = await requestConsole<unknown>("/api/v2/auth/tenants", {
    cache: "no-store",
  });
  const decoded = Schema.decodeUnknownResult(tenantOptionsSchema)(value);
  if (Result.isFailure(decoded))
    throw new ApiRequestError(
      "The server returned an unexpected workspace response.",
      502,
    );
  return [...decoded.success.tenants];
}
