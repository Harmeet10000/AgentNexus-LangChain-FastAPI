import { expect, test } from "bun:test";
import { parseWorkspacePath } from "./navigation";
import { cleanWorkspaceLocation } from "./session";

test("known tool paths carry one opaque, decoded resource identifier", () => {
  expect(parseWorkspacePath("/console/documents/source%3A1").section).toBe(
    "documents",
  );
  expect(parseWorkspacePath("/console/documents/source%3A1").detail).toBe(
    "source:1",
  );
  expect(parseWorkspacePath("/console/crawler/job-1/extra").detail).toBe(
    undefined,
  );
  expect(parseWorkspacePath("/console/billing/path%2Fsegment").detail).toBe(
    undefined,
  );
  expect(parseWorkspacePath("/console/agent-saul/%E0%A4%A").detail).toBe(
    undefined,
  );
});

test("protected paths and OAuth returns scrub credential parameters", () => {
  expect(
    cleanWorkspaceLocation(
      new URL(
        "https://workspace.test/console/documents/source?access_token=fixture&tab=status#refresh_token=fixture",
      ),
    ),
  ).toBe("/console/documents/source?tab=status");
  expect(
    cleanWorkspaceLocation(
      new URL(
        "https://workspace.test/console/auth/callback#refresh_token=fixture",
      ),
    ),
  ).toBe("/console/auth/callback");
});

test("only account handoffs preserve one-time inputs for the form", () => {
  expect(
    cleanWorkspaceLocation(
      new URL("https://workspace.test/console/reset-password?token=fixture"),
    ),
  ).toBe("/console/reset-password?token=fixture");
  expect(
    cleanWorkspaceLocation(
      new URL(
        "https://workspace.test/console/auth/link/confirm#action_token=fixture",
      ),
    ),
  ).toBe("/console/auth/link/confirm#action_token=fixture");
});
