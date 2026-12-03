import { expect, test } from "bun:test";
import { act } from "react";
import { Window } from "happy-dom";
import { TenantIdentityProvider } from "../TenantSelector";
import { Administration } from "./AccountAdministration";

const account = {
  id: "fixture-account",
  email: "person@example.test",
  fullName: "Fixture Person",
  role: "user",
  isVerified: true,
  isActive: true,
  createdAt: "2026-01-01T00:00:00Z",
  updatedAt: "2026-01-01T00:00:00Z",
  oauthProviders: [],
};

function envelope(data: unknown): Response {
  return Response.json({ success: true, data });
}

async function withDirectory(
  role: string,
  exercise: (container: HTMLElement, issueCount: () => number) => Promise<void>,
) {
  const dom = new Window({
    url: "https://workspace.example.test/console/administration",
  });
  let issued = 0;
  const fetchFixture = async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = String(input);
    if (path === "/api/v2/auth/tenants") return envelope([]);
    if (path.startsWith("/api/v2/users/?"))
      return envelope({ items: [account], total: 1, page: 1, pages: 1 });
    if (path === "/api/v2/users/fixture-account") return envelope(account);
    if (
      path === "/api/v2/users/fixture-account/impersonate" &&
      init?.method === "POST"
    ) {
      issued += 1;
      return envelope({
        accessToken: "fixture-bearer",
        expiresIn: 60,
        impersonatingUserId: account.id,
      });
    }
    throw new Error("Unexpected isolated request");
  };
  const replacements = {
    window: dom,
    document: dom.document,
    navigator: dom.navigator,
    HTMLElement: dom.HTMLElement,
    Element: dom.Element,
    Node: dom.Node,
    Event: dom.Event,
    requestAnimationFrame: dom.requestAnimationFrame.bind(dom),
    IS_REACT_ACT_ENVIRONMENT: true,
    fetch: fetchFixture,
  };
  const previous = Object.fromEntries(
    Object.keys(replacements).map((key) => [
      key,
      Object.getOwnPropertyDescriptor(globalThis, key),
    ]),
  );
  for (const [key, replacement] of Object.entries(replacements)) {
    Object.defineProperty(globalThis, key, {
      configurable: true,
      writable: true,
      value: replacement,
    });
  }

  const { createRoot } = await import("react-dom/client");
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  try {
    await act(async () => {
      root.render(
        <TenantIdentityProvider>
          <Administration role={role} />
        </TenantIdentityProvider>,
      );
    });
    await exercise(container, () => issued);
  } finally {
    await act(async () => root.unmount());
    container.remove();
    for (const [key, descriptor] of Object.entries(previous)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else Reflect.deleteProperty(globalThis, key);
    }
    await dom.happyDOM.close();
  }
}

function button(container: HTMLElement, text: string): HTMLButtonElement {
  const button = [...container.querySelectorAll("button")].find(
    (entry) => entry.textContent?.trim() === text,
  );
  if (!button) throw new Error(`Missing button: ${text}`);
  return button;
}

test("moderator can see the server user detail and has no write controls", async () => {
  await withDirectory("moderator", async (container, issueCount) => {
    await act(async () => button(container, "View").click());
    expect(container.textContent?.includes(account.email)).toBe(true);
    expect(
      container.textContent?.includes("Issue impersonation credential"),
    ).toBe(false);
    expect(container.textContent?.includes("Delete user")).toBe(false);
    expect(issueCount()).toBe(0);
  });
});

test("credential issuance awaits confirmation and clears the token on identity change", async () => {
  await withDirectory("admin", async (container, issueCount) => {
    await act(async () => button(container, "View").click());
    await act(async () =>
      button(container, "Issue impersonation credential").click(),
    );
    expect(issueCount()).toBe(0);
    expect(container.textContent?.includes(`for ${account.email}`)).toBe(true);

    await act(async () => {
      const confirmation = button(container, "Confirm");
      confirmation.click();
      confirmation.click();
    });
    expect(issueCount()).toBe(1);
    expect(
      [...container.querySelectorAll("input")].some(
        (input) => input.value === "fixture-bearer",
      ),
    ).toBe(true);
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
    expect(window.location.href.includes("fixture-bearer")).toBe(false);

    await act(async () =>
      window.dispatchEvent(new Event("workspace:identity-changed")),
    );
    expect(
      [...container.querySelectorAll("input")].some(
        (input) => input.value === "fixture-bearer",
      ),
    ).toBe(false);
  });
});
