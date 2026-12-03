import { useEffect, useState } from "react";
import type * as Schema from "effect/Schema";
import { useTenantIdentity } from "../components/TenantSelector";
import { subscribeToTenantChanged } from "../../../lib/http/tenantContext";
import { Button } from "../../../components/ui/button";
import { Field, Input } from "../../../components/ui/form";
import { Page, Panel } from "../../../components/common/Page";
import { json } from "../../../lib/http/outcome";
import {
  accountDate,
  adminUserSchema,
  api,
  impersonationSchema,
  usersSchema,
  type AdminUser,
} from "../api/contracts";
import {
  ConfirmAction,
  Form,
  ReadStatus,
  Status,
  call,
  useAccountCommand,
  useAccountRead,
  useRevision,
  value,
} from "../components/AccountControls";

type UserFilters = {
  search: string;
  role: string;
  status: string;
  page: number;
};
const initialFilters: UserFilters = {
  search: "",
  role: "",
  status: "",
  page: 1,
};
const userRoles = ["user", "moderator", "admin"] as const;
const tenantRoles = [
  ["analyst", "Analyst"],
  ["reviewer", "Reviewer"],
  ["corpus_admin", "Corpus administrator"],
] as const;

function UserDetail({
  id,
  canWrite,
  onChanged,
  onClose,
}: {
  id: string;
  canWrite: boolean;
  onChanged: () => void;
  onClose: () => void;
}) {
  const [revision, reload] = useRevision();
  const path = `${api}/users/${encodeURIComponent(id)}`;
  const user = useAccountRead(path, adminUserSchema, revision);
  const command = useAccountCommand();
  const [credential, setCredential] = useState<{
    token: string;
    expiresAt: number;
  } | null>(null);
  const [role, setRole] = useState("");
  useEffect(() => {
    if (!credential) return;
    const timeout = window.setTimeout(
      () => setCredential(null),
      Math.max(0, credential.expiresAt - Date.now()),
    );
    const clear = () => setCredential(null);
    const unsubscribe = subscribeToTenantChanged(clear);
    window.addEventListener("workspace:identity-changed", clear);
    return () => {
      window.clearTimeout(timeout);
      unsubscribe();
      window.removeEventListener("workspace:identity-changed", clear);
    };
  }, [credential]);
  function runUser<T>(options: {
    suffix: string;
    method: string;
    body?: unknown;
    schema?: Schema.ConstraintDecoder<T>;
    completed: (payload: T) => string;
  }) {
    void command.submit(
      (signal) =>
        call(
          `${path}${options.suffix}`,
          signal,
          json(options.method, options.body),
          options.schema,
        ),
      options.completed,
    );
  }
  function refresh(): void {
    reload();
    onChanged();
  }
  return (
    <Panel
      title="User details"
      description="Review account status and the available administrative actions."
    >
      <div className="grid gap-4">
        <ReadStatus state={user} retry={reload} />
        {user.kind === "ready" && (
          <>
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="font-semibold">
                  {user.data.fullName ?? user.data.email}
                </p>
                <p className="text-sm text-slate-500">{user.data.email}</p>
                <p className="text-xs text-slate-500">
                  Updated {accountDate(user.data.updatedAt)}
                </p>
              </div>
              <Button type="button" size="sm" variant="ghost" onClick={onClose}>
                Close details
              </Button>
            </div>
            <dl className="grid gap-4 border-y border-slate-200 py-4 text-sm sm:grid-cols-3">
              <div>
                <dt className="text-slate-500">Platform role</dt>
                <dd className="capitalize">{user.data.role}</dd>
              </div>
              <div>
                <dt className="text-slate-500">Account status</dt>
                <dd>
                  {user.data.isActive ? "Active" : "Inactive"} ·{" "}
                  {user.data.isVerified ? "Verified" : "Unverified"}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500">Sign-in providers</dt>
                <dd>{user.data.oauthProviders.join(", ") || "None linked"}</dd>
              </div>
            </dl>
            {canWrite && (
              <div className="grid gap-4">
                <Field label="Platform role">
                  <select
                    className={selectStyle}
                    value={role || user.data.role}
                    onChange={(event) => setRole(event.target.value)}
                    disabled={command.pending}
                  >
                    {userRoles.map((option) => (
                      <option key={option} value={option}>
                        {option}
                      </option>
                    ))}
                  </select>
                </Field>
                <ConfirmAction
                  title="Update platform role"
                  description={`Change ${user.data.email} to the ${role} role. This changes the permissions available to this user.`}
                  disabled={command.pending || !role || role === user.data.role}
                  onConfirm={() => {
                    runUser({
                      suffix: "/role",
                      method: "PATCH",
                      body: { role },
                      schema: adminUserSchema,
                      completed: () => {
                        setRole("");
                        refresh();
                        return "Platform role updated.";
                      },
                    });
                  }}
                />
                <div className="flex flex-wrap items-start gap-2">
                  <ConfirmAction
                    title={user.data.isActive ? "Deactivate" : "Activate"}
                    description={
                      user.data.isActive
                        ? `${user.data.email} will lose access until reactivated.`
                        : `${user.data.email} can sign in again once activated.`
                    }
                    disabled={command.pending}
                    onConfirm={() =>
                      runUser({
                        suffix: user.data.isActive
                          ? "/deactivate"
                          : "/activate",
                        method: "PATCH",
                        schema: adminUserSchema,
                        completed: () => {
                          refresh();
                          return "Account status updated.";
                        },
                      })
                    }
                  />
                  <ConfirmAction
                    title="Issue impersonation credential"
                    description={`Issue a short-lived bearer credential for ${user.data.email}. Your console session will remain unchanged.`}
                    disabled={
                      command.pending || !!credential || !user.data.isActive
                    }
                    onConfirm={() => {
                      runUser({
                        suffix: "/impersonate",
                        method: "POST",
                        schema: impersonationSchema,
                        completed: (data) => {
                          if (data.impersonatingUserId !== id)
                            throw new Error("Mismatched impersonation account");
                          setCredential({
                            token: data.accessToken,
                            expiresAt: Date.now() + data.expiresIn * 1000,
                          });
                          return "Credential issued for the selected user.";
                        },
                      });
                    }}
                  />
                  <ConfirmAction
                    title="Delete user"
                    description={`Permanently delete ${user.data.email}. This removes the account and revokes its access.`}
                    disabled={command.pending}
                    destructive
                    onConfirm={() => {
                      runUser({
                        suffix: "",
                        method: "DELETE",
                        completed: () => {
                          onChanged();
                          onClose();
                          return "User deleted.";
                        },
                      });
                    }}
                  />
                </div>
              </div>
            )}
            {credential && (
              <div className="grid gap-3 rounded-lg border border-amber-200 bg-amber-50 p-4">
                <h3 className="text-sm font-semibold">Ephemeral credential</h3>
                <p className="text-sm">
                  Use this with the intended operator workflow. It clears when
                  this detail closes or the credential expires.
                </p>
                <Field label="Bearer credential">
                  <Input
                    value={credential.token}
                    readOnly
                    autoComplete="off"
                    spellCheck={false}
                  />
                </Field>
                <div>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => setCredential(null)}
                  >
                    Clear credential
                  </Button>
                </div>
              </div>
            )}
          </>
        )}
        <Status state={command.state} />
      </div>
    </Panel>
  );
}

const selectStyle =
  "block h-9 w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2";

function Directory({ canWrite }: { canWrite: boolean }) {
  const [filters, setFilters] = useState(initialFilters);
  const [selected, setSelected] = useState<string | null>(null);
  const [revision, reload] = useRevision();
  const params = new URLSearchParams({
    page: String(filters.page),
    per_page: "20",
  });
  if (filters.search) params.set("search", filters.search);
  if (filters.role) params.set("role", filters.role);
  if (filters.status) params.set("is_active", filters.status);
  const users = useAccountRead(
    `${api}/users/?${params}`,
    usersSchema,
    revision,
  );
  return (
    <>
      <Panel
        title="User directory"
        description="Find an account by name or email, then inspect its access."
      >
        <Form
          onSubmit={(data) => {
            setFilters({
              search: value(data, "search").trim(),
              role: value(data, "role"),
              status: value(data, "status"),
              page: 1,
            });
          }}
        >
          <Field label="Search users">
            <Input name="search" placeholder="Name or email" maxLength={100} />
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Role">
              <select className={selectStyle} name="role">
                <option value="">All roles</option>
                {userRoles.map((role) => (
                  <option key={role}>{role}</option>
                ))}
              </select>
            </Field>
            <Field label="Status">
              <select className={selectStyle} name="status">
                <option value="">All statuses</option>
                <option value="true">Active</option>
                <option value="false">Inactive</option>
              </select>
            </Field>
          </div>
          <div>
            <Button>Apply filters</Button>
          </div>
        </Form>
        <div className="mt-4">
          <ReadStatus state={users} retry={reload} />
          {users.kind === "ready" && (
            <>
              {users.data.items.length ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <caption className="sr-only">
                      User directory results
                    </caption>
                    <thead className="border-b border-slate-200 text-slate-500">
                      <tr>
                        <th scope="col" className="py-3">
                          User
                        </th>
                        <th scope="col">Role</th>
                        <th scope="col">Status</th>
                        <th scope="col">
                          <span className="sr-only">View user</span>
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {users.data.items.map((user: AdminUser) => (
                        <tr key={user.id}>
                          <th scope="row" className="py-3 pr-3 font-medium">
                            {user.fullName ?? user.email}
                            {user.fullName && (
                              <span className="block font-normal text-slate-500">
                                {user.email}
                              </span>
                            )}
                          </th>
                          <td className="pr-3 capitalize">{user.role}</td>
                          <td className="pr-3">
                            {user.isActive ? "Active" : "Inactive"}
                          </td>
                          <td className="text-right">
                            <Button
                              type="button"
                              variant={
                                selected === user.id ? "default" : "ghost"
                              }
                              size="sm"
                              aria-label={`View ${user.email}`}
                              onClick={() => setSelected(user.id)}
                            >
                              View
                            </Button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="py-4 text-sm text-slate-500">
                  No users match these filters.
                </p>
              )}
              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-4">
                <p className="text-sm text-slate-500">
                  {users.data.total} {users.data.total === 1 ? "user" : "users"}{" "}
                  · Page {users.data.page} of {Math.max(1, users.data.pages)}
                </p>
                <div className="flex gap-2">
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    disabled={filters.page <= 1}
                    onClick={() =>
                      setFilters({ ...filters, page: filters.page - 1 })
                    }
                  >
                    Previous
                  </Button>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    disabled={filters.page >= users.data.pages}
                    onClick={() =>
                      setFilters({ ...filters, page: filters.page + 1 })
                    }
                  >
                    Next
                  </Button>
                </div>
              </div>
            </>
          )}
        </div>
      </Panel>
      {selected && (
        <UserDetail
          key={selected}
          id={selected}
          canWrite={canWrite}
          onChanged={reload}
          onClose={() => setSelected(null)}
        />
      )}
    </>
  );
}

type TenantChange =
  | { kind: "self-review"; allowed: boolean }
  | { kind: "roles"; userId: string; roles: string[]; revision: number | null };

function TenantControls({ tenantId }: { tenantId: string }) {
  const [draft, setDraft] = useState<TenantChange | null>(null);
  const action = useAccountCommand();
  const path = `${api}/tenants/${encodeURIComponent(tenantId)}`;
  function confirm(change: TenantChange) {
    setDraft(null);
    void action.submit(
      (signal) =>
        change.kind === "self-review"
          ? call(
              `${path}/settings/self-review`,
              signal,
              json("PATCH", { allowed: change.allowed }),
            )
          : call(
              `${path}/members/${encodeURIComponent(change.userId)}/legal-roles`,
              signal,
              json("PATCH", {
                legal_roles: change.roles,
                expected_revision: change.revision,
              }),
            ),
      () =>
        change.kind === "self-review"
          ? "Self-review policy updated."
          : "Tenant membership roles replaced.",
    );
  }
  return (
    <Panel
      title="Tenant policy"
      description="Manage legal workflow roles and the self-review policy for the selected workspace."
    >
      <div className="grid gap-5">
        <Form
          onSubmit={(data) => {
            const revision = value(data, "revision");
            const userId = value(data, "user").trim();
            if (userId)
              setDraft({
                kind: "roles",
                userId,
                roles: data.getAll("roles").map(String),
                revision: revision ? Number(revision) : null,
              });
          }}
        >
          <Field label="Member user ID">
            <Input name="user" required maxLength={255} />
          </Field>
          <Field label="Expected membership revision (optional)">
            <Input name="revision" type="number" min={0} step={1} />
          </Field>
          <fieldset className="grid gap-2">
            <legend className="mb-2 text-sm font-semibold">
              Legal roles to apply
            </legend>
            {tenantRoles.map(([name, label]) => (
              <label className="flex items-center gap-2 text-sm" key={name}>
                <input type="checkbox" name="roles" value={name} /> {label}
              </label>
            ))}
          </fieldset>
          <div>
            <Button disabled={action.pending || draft !== null}>
              Review membership change
            </Button>
          </div>
        </Form>
        <Form
          onSubmit={(data) =>
            setDraft({
              kind: "self-review",
              allowed: value(data, "allowed") === "true",
            })
          }
        >
          <Field label="Self-review policy">
            <select className={selectStyle} name="allowed" defaultValue="false">
              <option value="false">Disallow self-review</option>
              <option value="true">Allow self-review</option>
            </select>
          </Field>
          <div>
            <Button
              variant="outline"
              disabled={action.pending || draft !== null}
            >
              Review policy change
            </Button>
          </div>
        </Form>
        {draft && (
          <div
            role="group"
            aria-label="Confirm tenant change"
            className="grid gap-3 rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm"
          >
            <p>
              {draft.kind === "roles"
                ? `Replace legal roles for member ${draft.userId} in ${tenantId} with ${draft.roles.join(", ") || "no roles"}.`
                : `${draft.allowed ? "Allow" : "Disallow"} reviewers in ${tenantId} to review their own work.`}
            </p>
            <div className="flex gap-2">
              <Button
                type="button"
                size="sm"
                autoFocus
                onClick={() => confirm(draft)}
              >
                Confirm change
              </Button>
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => setDraft(null)}
              >
                Cancel
              </Button>
            </div>
          </div>
        )}
        <Status state={action.state} />
      </div>
    </Panel>
  );
}

export function Administration({ role = "" }: { role?: string }) {
  const { tenantId, options } = useTenantIdentity();
  const isAdmin = role === "admin";
  const canManageCorpus = options.some(
    (option) => option.tenantId === tenantId && option.canManageCorpus === true,
  );
  return (
    <Page
      title="Administration"
      description="Inspect user accounts and manage authorized workspace policies."
    >
      <div className="grid gap-5">
        {(isAdmin || role === "moderator") && (
          <Directory key={tenantId} canWrite={isAdmin} />
        )}
        {(isAdmin || canManageCorpus) && tenantId && (
          <TenantControls key={tenantId} tenantId={tenantId} />
        )}
        {isAdmin && !tenantId && (
          <Panel title="Tenant policy">
            <p className="text-sm text-slate-500">
              Select a workspace to manage its legal roles and review policy.
            </p>
          </Panel>
        )}
        {!isAdmin && !canManageCorpus && role !== "moderator" && (
          <Panel title="Access required">
            <p className="text-sm text-slate-500">
              Your account does not have platform administration access.
            </p>
          </Panel>
        )}
      </div>
    </Page>
  );
}
