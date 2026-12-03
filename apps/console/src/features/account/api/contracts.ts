import * as Schema from "effect/Schema";

export const profileSchema = Schema.Struct({
  id: Schema.String,
  email: Schema.String,
  fullName: Schema.NullOr(Schema.String),
  avatarUrl: Schema.NullOr(Schema.String),
  role: Schema.String,
  isVerified: Schema.Boolean,
  isActive: Schema.Boolean,
  createdAt: Schema.String,
});

export const sessionsSchema = Schema.Array(
  Schema.Struct({
    sessionId: Schema.String,
    deviceName: Schema.NullOr(Schema.String),
    ipAddress: Schema.NullOr(Schema.String),
    createdAt: Schema.String,
    expiresAt: Schema.String,
    isCurrent: Schema.Boolean,
  }),
);

export const adminUserSchema = Schema.Struct({
  id: Schema.String,
  email: Schema.String,
  fullName: Schema.NullOr(Schema.String),
  role: Schema.String,
  isVerified: Schema.Boolean,
  isActive: Schema.Boolean,
  createdAt: Schema.String,
  updatedAt: Schema.String,
  oauthProviders: Schema.Array(Schema.String),
});

export const usersSchema = Schema.Struct({
  items: Schema.Array(adminUserSchema),
  total: Schema.Number,
  page: Schema.Number,
  pages: Schema.Number,
});

export const oauthPreviewSchema = Schema.Struct({
  provider: Schema.String,
  providerEmail: Schema.String,
  fullName: Schema.NullOr(Schema.String),
  expiresAt: Schema.String,
});

export const impersonationSchema = Schema.Struct({
  accessToken: Schema.String.check(Schema.isMinLength(1)),
  expiresIn: Schema.Number.check(Schema.isGreaterThan(0)),
  impersonatingUserId: Schema.String,
});

export const oauthStartSchema = Schema.Struct({
  authorizationUrl: Schema.String,
  provider: Schema.String,
});
export type AccountProfile = Schema.Schema.Type<typeof profileSchema>;
export type AdminUser = Schema.Schema.Type<typeof adminUserSchema>;

export const api = "/api/v2";
export const auth = `${api}/auth`;
export const accountPath = "/console/account";

type AccountHandoff =
  | { kind: "account" }
  | { kind: "oauth-error" }
  | { kind: "oauth-callback" }
  | { kind: "oauth-link"; token: string }
  | { kind: "verify"; token: string }
  | { kind: "reset"; token: string };

export function readAccountHandoff(
  location: Pick<Location, "pathname" | "search" | "hash">,
): AccountHandoff {
  const path = location.pathname.replace(/\/$/, "");
  const query = new URLSearchParams(location.search);
  const fragment = new URLSearchParams(location.hash.slice(1));
  switch (path) {
    case "/console/auth/callback":
      return { kind: "oauth-callback" };
    case "/console/auth/link/confirm":
      return { kind: "oauth-link", token: fragment.get("action_token") ?? "" };
    case "/console/auth/error":
      return { kind: "oauth-error" };
    case "/console/verify-email":
      return { kind: "verify", token: query.get("token") ?? "" };
    case "/console/reset-password":
      return { kind: "reset", token: query.get("token") ?? "" };
    default:
      return { kind: "account" };
  }
}

export function oauthDestination(provider: string, value: string): URL | null {
  try {
    const target = new URL(value);
    const host =
      provider === "google"
        ? "accounts.google.com"
        : provider === "github"
          ? "github.com"
          : null;
    if (
      target.protocol === "https:" &&
      target.hostname === host &&
      !target.port &&
      !target.username &&
      !target.password
    ) {
      return target;
    }
  } catch {
    return null;
  }
  return null;
}

export function accountDate(date: string): string {
  const value = new Date(date);
  return Number.isNaN(value.valueOf())
    ? "Unavailable"
    : value.toLocaleDateString(undefined, { dateStyle: "medium" });
}
