import { test } from "bun:test";
import { renderToStaticMarkup } from "react-dom/server";
import type { ReactElement } from "react";
import { isAuthorizedTenantSelection, TenantPicker } from "./TenantSelector";
import type { TenantOption } from "./api";

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function pickerElement(
  options: TenantOption[],
  choice: string,
  onSelect: (tenantId: string) => void,
): ReactElement {
  return TenantPicker({ options, choice, loading: false, error: "", onSelect });
}

test("empty membership state explains that no workspace can be selected", () => {
  const picker = pickerElement([], "", () => undefined);
  const markup = renderToStaticMarkup(picker);

  assert(markup.includes('for="console-tenant-choice"'), "select has a label");
  assert(
    markup.includes('disabled=""'),
    "empty membership selector is disabled",
  );
  assert(
    markup.includes("No authorized workspaces are available."),
    "empty membership state explains why the selector is unavailable",
  );
});

test("single membership announces the current workspace and remains non-editable", () => {
  const options = [{ tenantId: "opaque-id", displayName: "Personal" }];
  const markup = renderToStaticMarkup(
    pickerElement(options, "opaque-id", () => {}),
  );
  const visibleText = markup.replace(/<[^>]*>/g, "");

  assert(
    markup.includes("Current authorized workspace"),
    "single workspace is announced",
  );
  assert(
    !visibleText.includes("opaque-id"),
    "tenant identifiers are not exposed as text",
  );
  assert(
    markup.includes('disabled=""'),
    "a single membership needs no picker action",
  );
});

test("multiple memberships expose a keyboard-operable native select with live status", () => {
  const options: TenantOption[] = [
    { tenantId: "tenant-one", displayName: "First workspace" },
    { tenantId: "tenant-two", displayName: "Second workspace" },
  ];
  let selected = "";
  const picker = pickerElement(options, "tenant-one", (tenantId) => {
    selected = tenantId;
  }) as ReactElement<{
    children: ReactElement<{ children: ReactElement[] }>;
  }>;
  const markup = renderToStaticMarkup(picker);

  assert(markup.includes('for="console-tenant-choice"'), "select has a label");
  assert(
    markup.includes('<select id="console-tenant-choice"'),
    "picker is a native select",
  );
  assert(
    markup.includes('aria-describedby="console-tenant-status"'),
    "picker exposes its status description",
  );
  assert(markup.includes('role="status"'), "a polite live region is mounted");
  assert(
    markup.includes('aria-atomic="true"'),
    "the complete workspace status is announced",
  );
  assert(
    markup.includes("Current workspace: First workspace."),
    "the selected workspace is announced",
  );

  const select = picker.props.children.props.children[1] as ReactElement<{
    onChange: (event: { currentTarget: { value: string } }) => void;
  }>;
  select.props.onChange({ currentTarget: { value: "tenant-two" } });
  assert(
    selected === "tenant-two",
    "keyboard selection change reaches the provider",
  );

  const changedMarkup = renderToStaticMarkup(
    pickerElement(options, selected, () => {}),
  );
  assert(
    changedMarkup.includes("Current workspace: Second workspace."),
    "the persistent live region reflects the user-selected workspace",
  );
});

test("workspace live region exists empty before tenant data resolves", () => {
  const markup = renderToStaticMarkup(
    TenantPicker({
      options: [],
      choice: "",
      loading: true,
      error: "",
      onSelect: () => {},
    }),
  );

  assert(
    /<p[^>]*role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"[^>]*><\/p>/.test(
      markup,
    ),
    "the polite status region is present and empty while memberships load",
  );
  assert(
    markup.includes('aria-relevant="additions text"'),
    "the live region observes text updates",
  );
});

test("selection fails closed for a tenant outside the live membership choices", () => {
  const options: TenantOption[] = [
    { tenantId: "tenant-one", displayName: "First workspace" },
  ];

  assert(
    isAuthorizedTenantSelection(options, "tenant-one"),
    "a listed membership can be selected",
  );
  assert(
    !isAuthorizedTenantSelection(options, "tenant-not-listed"),
    "an unlisted tenant cannot become the active selection",
  );
});

test("loading and error states are announced", () => {
  const options = [{ tenantId: "tenant-one", displayName: "Personal" }];
  const loading = renderToStaticMarkup(
    TenantPicker({
      options,
      choice: "",
      loading: true,
      error: "",
      onSelect: () => {},
    }),
  );
  const error = renderToStaticMarkup(
    TenantPicker({
      options,
      choice: "",
      loading: false,
      error: "Workspace choices are unavailable.",
      onSelect: () => {},
    }),
  );

  assert(
    loading.includes("Loading authorized workspaces"),
    "loading is announced",
  );
  assert(error.includes('role="alert"'), "errors are announced assertively");
});
