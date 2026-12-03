import { describe, expect, test } from "bun:test";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import {
  impersonationSchema,
  oauthDestination,
  readAccountHandoff,
} from "./AccountContracts";

function expectHandoff(
  actual: ReturnType<typeof readAccountHandoff>,
  expected: ReturnType<typeof readAccountHandoff>,
) {
  expect(actual.kind).toBe(expected.kind);
  expect("token" in actual && actual.token).toBe(
    "token" in expected && expected.token,
  );
}

describe("account handoffs", () => {
  test("ignores refresh tokens in OAuth callback URLs and accepts link codes only from fragments", () => {
    expectHandoff(
      readAccountHandoff({
        pathname: "/console/auth/callback",
        search: "?refresh_token=query",
        hash: "#refresh_token=provider",
      }),
      { kind: "oauth-callback" },
    );
    expectHandoff(
      readAccountHandoff({
        pathname: "/console/auth/link/confirm",
        search: "?action_token=query",
        hash: "",
      }),
      { kind: "oauth-link", token: "" },
    );
  });

  test("reads emailed reset and verification token routes under the console", () => {
    expectHandoff(
      readAccountHandoff({
        pathname: "/console/reset-password/",
        search: "?token=encoded%2Bvalue",
        hash: "",
      }),
      { kind: "reset", token: "encoded+value" },
    );
    expectHandoff(
      readAccountHandoff({
        pathname: "/console/verify-email",
        search: "?token=verify",
        hash: "",
      }),
      { kind: "verify", token: "verify" },
    );
  });

  test("limits provider navigations to expected HTTPS hosts", () => {
    expect(
      oauthDestination("google", "https://accounts.google.com/o/oauth2/v2/auth")
        ?.hostname,
    ).toBe("accounts.google.com");
    expect(
      oauthDestination("github", "https://github.com/login/oauth/authorize")
        ?.hostname,
    ).toBe("github.com");
    expect(
      oauthDestination("google", "http://accounts.google.com/o/oauth2/v2/auth"),
    ).toBe(null);
    expect(
      oauthDestination("google", "https://accounts.google.com.example.test/"),
    ).toBe(null);
    expect(oauthDestination("github", "https://github.com:8443/")).toBe(null);
    expect(oauthDestination("github", "https://user@github.com/")).toBe(null);
  });

  test("requires an expiring credential and account identity for the handoff", () => {
    expect(
      Result.isSuccess(
        Schema.decodeUnknownResult(impersonationSchema)({
          accessToken: "fixture",
          expiresIn: 60,
          impersonatingUserId: "test",
        }),
      ),
    ).toBe(true);
    expect(
      Result.isSuccess(
        Schema.decodeUnknownResult(impersonationSchema)({
          accessToken: "fixture",
          expiresIn: 0,
          impersonatingUserId: "test",
        }),
      ),
    ).toBe(false);
    expect(
      Result.isSuccess(
        Schema.decodeUnknownResult(impersonationSchema)({
          accessToken: "fixture",
          expiresIn: 60,
        }),
      ),
    ).toBe(false);
  });
});
