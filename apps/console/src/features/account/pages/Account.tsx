import { useEffect, useState } from "react";
import { Link } from "@tanstack/react-router";
import { useNavigate } from "@tanstack/react-router";
import { Button } from "../../../components/ui/button";
import { Field, Input } from "../../../components/ui/form";
import { Page, Panel } from "../../../components/common/Page";
import { json, apiRequest } from "../../../lib/http/outcome";
import { withSessionCookieLock } from "../api/session";
import {
  validateReturnTo,
  workspaceCapabilities,
} from "../../../routes/navigation";
import {
  accountDate,
  api,
  auth,
  oauthDestination,
  oauthPreviewSchema,
  oauthStartSchema,
  profileSchema,
  readAccountHandoff,
  sessionsSchema,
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

export { Administration } from "./AccountAdministration";

export type IdentityChange = (reason?: "signed-out") => void;

const strongPassword = {
  minLength: 8,
  maxLength: 128,
  pattern: "(?=.*\\p{Lu})(?=.*\\p{Nd}).{8,128}",
  title: "Use at least 8 characters, one uppercase letter, and one number.",
};

function OAuthButtons({ link = false }: { link?: boolean }) {
  const action = useAccountCommand();
  const start = (provider: string) => {
    void action.submit(
      async (signal) => {
        const returnTo =
          validateReturnTo(
            new URLSearchParams(window.location.search).get("return_to"),
          ) ?? window.location.pathname;
        const query = link
          ? ""
          : `?${new URLSearchParams({ return_to: returnTo })}`;
        const outcome = await call(
          `${auth}/oauth/${provider}/${link ? "link/" : ""}authorize${query}`,
          signal,
          undefined,
          oauthStartSchema,
        );
        if (outcome.kind === "failure") return outcome;
        const destination = oauthDestination(
          provider,
          outcome.data.authorizationUrl,
        );
        return destination
          ? { kind: "success", data: destination }
          : {
              kind: "failure",
              message:
                "The service did not return an approved provider address.",
            };
      },
      (destination) => {
        window.location.assign(destination.href);
        return "Opening the provider…";
      },
    );
  };
  return (
    <div className="grid gap-3">
      <div className="flex flex-wrap gap-2">
        <Button
          type="button"
          disabled={action.pending}
          onClick={() => start("google")}
        >
          {link ? "Link" : "Continue with"} Google
        </Button>
        <Button
          type="button"
          disabled={action.pending}
          onClick={() => start("github")}
        >
          {link ? "Link" : "Continue with"} GitHub
        </Button>
      </div>
      <Status state={action.state} />
    </div>
  );
}

type GuestMode = "login" | "register" | "forgot" | "resend";
const guestModes: Record<GuestMode, string> = {
  login: "Sign in",
  register: "Create account",
  forgot: "Reset password",
  resend: "Resend verification",
};

function GuestAccount({
  onIdentityChanged,
  signedOut,
}: {
  onIdentityChanged: IdentityChange;
  signedOut: boolean;
}) {
  const navigate = useNavigate();
  const [mode, setMode] = useState<GuestMode>("login");
  const action = useAccountCommand();
  function submit(data: FormData, form: HTMLFormElement) {
    const email = value(data, "email").trim();
    if (mode === "login") {
      const password = value(data, "password");
      const deviceName = value(data, "device_name").trim();
      void action.submit(
        (signal) =>
          withSessionCookieLock(() =>
            call(
              `${auth}/login`,
              signal,
              json("POST", {
                email,
                password,
                device_name: deviceName || null,
              }),
            ),
          ),
        () => {
          form.reset();
          const returnTo = validateReturnTo(
            new URLSearchParams(window.location.search).get("return_to"),
          );
          onIdentityChanged();
          if (returnTo) void navigate({ href: returnTo, replace: true });
          return "You’re signed in.";
        },
      );
      return;
    }
    if (mode === "register") {
      const password = value(data, "password");
      const name = value(data, "full_name").trim();
      void action.submit(
        (signal) =>
          call(
            `${auth}/register`,
            signal,
            json("POST", { email, password, full_name: name || null }),
          ),
        () => {
          form.reset();
          return "Account created. Check your inbox for the verification link.";
        },
      );
      return;
    }
    const endpoint =
      mode === "forgot" ? "forgot-password" : "resend-verification";
    void action.submit(
      (signal) => call(`${auth}/${endpoint}`, signal, json("POST", { email })),
      () =>
        mode === "forgot"
          ? "If this email has an account, a reset link will be sent."
          : "If this email needs verification, a link will be sent.",
    );
  }
  return (
    <Page
      title="Account"
      description="Sign in to your workspace or manage access to your account."
    >
      {signedOut && (
        <p className="ws-notice" role="status">
          You signed out of this workspace.
        </p>
      )}
      <div className="ws-auth-grid">
        <Panel title={guestModes[mode]}>
          <Form key={mode} onSubmit={submit}>
            <Field label="Email address">
              <Input name="email" type="email" autoComplete="email" required />
            </Field>
            {mode === "register" && (
              <Field label="Full name (optional)">
                <Input name="full_name" autoComplete="name" maxLength={256} />
              </Field>
            )}
            {(mode === "login" || mode === "register") && (
              <Field label="Password">
                <Input
                  name="password"
                  type="password"
                  autoComplete={
                    mode === "login" ? "current-password" : "new-password"
                  }
                  required
                  {...(mode === "register"
                    ? strongPassword
                    : { maxLength: 128 })}
                />
              </Field>
            )}
            {mode === "login" && (
              <Field label="Device name (optional)">
                <Input
                  name="device_name"
                  maxLength={128}
                  placeholder="Work laptop"
                />
              </Field>
            )}
            <div>
              <Button disabled={action.pending}>{guestModes[mode]}</Button>
            </div>
            <Status state={action.state} />
          </Form>
          <div className="mt-6 flex flex-wrap gap-4 border-t border-slate-200 pt-4">
            {(Object.keys(guestModes) as GuestMode[])
              .filter((option) => option !== mode)
              .map((option) => (
                <button
                  key={option}
                  type="button"
                  disabled={action.pending}
                  className="text-sm font-semibold text-slate-700 underline underline-offset-4"
                  onClick={() => {
                    action.clear();
                    setMode(option);
                  }}
                >
                  {guestModes[option]}
                </button>
              ))}
          </div>
        </Panel>
        <Panel
          title="Continue with a provider"
          description="Use a linked Google or GitHub identity to start your session."
        >
          <OAuthButtons />
        </Panel>
      </div>
    </Page>
  );
}

function LinkConfirmation({ token }: { token: string }) {
  const path = `${auth}/oauth/link/${encodeURIComponent(token)}`;
  const result = useAccountRead(path, oauthPreviewSchema);
  const action = useAccountCommand();
  const [decision, setDecision] = useState<
    "pending" | "confirmed" | "declined"
  >("pending");
  function resolve() {
    void action.submit(
      (signal) =>
        call(`${path}/confirm`, signal, json("POST", { confirm: true })),
      () => {
        setDecision("confirmed");
        return "The provider is now linked.";
      },
    );
  }
  return (
    <Panel
      title="Confirm provider link"
      description="Review the provider identity before allowing it to sign in to this account."
    >
      <ReadStatus state={result} />
      {decision === "declined" && (
        <p role="status">The link request was declined.</p>
      )}
      {result.kind === "ready" && decision === "pending" && (
        <div className="grid gap-3">
          <p className="text-sm">
            <strong>{result.data.providerEmail}</strong> on{" "}
            {result.data.provider}
          </p>
          <div className="flex flex-wrap gap-2">
            <Button type="button" disabled={action.pending} onClick={resolve}>
              Link account
            </Button>
            <Button
              type="button"
              disabled={action.pending}
              onClick={() => {
                action.clear();
                setDecision("declined");
              }}
            >
              Decline
            </Button>
          </div>
        </div>
      )}
      <Status state={action.state} />
    </Panel>
  );
}

function AccountHandoff({
  handoff,
}: {
  handoff: Exclude<ReturnType<typeof readAccountHandoff>, { kind: "account" }>;
}) {
  const action = useAccountCommand();
  const [initial] = useState(handoff);
  const [finished, setFinished] = useState(false);
  const { kind } = initial;
  useEffect(() => {
    if (window.location.search || window.location.hash)
      window.history.replaceState(
        window.history.state,
        "",
        window.location.pathname,
      );
  }, []);
  const token = "token" in initial ? initial.token : "";
  function submit(data: FormData, form: HTMLFormElement) {
    const body =
      kind === "reset"
        ? { token, new_password: value(data, "password") }
        : { token };
    void action.submit(
      (signal) =>
        call(
          `${auth}/${kind === "reset" ? "reset-password" : "verify-email"}`,
          signal,
          json("POST", body),
        ),
      () => {
        form.reset();
        setFinished(true);
        return kind === "reset"
          ? "Password reset. Sign in with your new password."
          : "Email verified. You can now sign in.";
      },
    );
  }
  return (
    <Page
      title="Account access"
      description="Finish the requested account action."
    >
      {kind === "oauth-error" && (
        <Panel title="Provider sign-in failed">
          <p role="alert">Return to Account and try again.</p>
        </Panel>
      )}
      {kind !== "oauth-error" && kind !== "oauth-callback" && !token && (
        <Panel title="This link is incomplete">
          <p role="alert">
            Return to Account to start again or request a fresh link.
          </p>
        </Panel>
      )}
      {token && kind === "oauth-link" && <LinkConfirmation token={token} />}
      {kind === "oauth-callback" && (
        <Panel
          title="Continue to your workspace"
          description="Confirm that you want to continue with the provider account you just selected."
        >
          <Button
            type="button"
            onClick={() => {
              const { workspace, feedback } = workspaceCapabilities();
              const destination = workspace
                ? "/console/"
                : feedback
                  ? "/console/retrieval-feedback"
                  : "/console/account";
              window.location.replace(destination);
            }}
          >
            Open workspace
          </Button>
        </Panel>
      )}
      {token && (kind === "verify" || kind === "reset") && (
        <Panel
          title={
            kind === "reset" ? "Choose a new password" : "Verify email address"
          }
        >
          {!finished && (
            <Form onSubmit={submit}>
              {kind === "reset" && (
                <Field label="New password">
                  <Input
                    name="password"
                    type="password"
                    autoComplete="new-password"
                    required
                    {...strongPassword}
                  />
                </Field>
              )}
              <div>
                <Button disabled={action.pending}>
                  {kind === "reset" ? "Save new password" : "Verify email"}
                </Button>
              </div>
            </Form>
          )}
          <Status state={action.state} />
        </Panel>
      )}
      <p>
        <Link
          to="/account"
          search={{ return_to: undefined }}
          className="text-sm font-semibold underline underline-offset-4"
        >
          Back to Account
        </Link>
      </p>
    </Page>
  );
}

function ProfilePanel() {
  const [revision, reload] = useRevision();
  const profile = useAccountRead(`${api}/profile/`, profileSchema, revision);
  const profileAction = useAccountCommand();
  const avatarAction = useAccountCommand();
  function update(data: FormData) {
    const name = value(data, "full_name").trim();
    void profileAction.submit(
      (signal) =>
        call(
          `${api}/profile/`,
          signal,
          json("PATCH", { full_name: name || null }),
          profileSchema,
        ),
      () => {
        reload();
        return "Profile saved.";
      },
    );
  }
  function upload(data: FormData, form: HTMLFormElement) {
    const file = data.get("file");
    if (!(file instanceof File) || !file.size) return;
    void avatarAction.submit(
      (signal) =>
        call(`${api}/profile/avatar`, signal, { method: "POST", body: data }),
      () => {
        form.reset();
        reload();
        return "Profile image uploaded.";
      },
    );
  }
  return (
    <Panel
      title="Profile"
      description="Manage the name and image associated with your account."
    >
      <ReadStatus state={profile} retry={reload} />
      {profile.kind === "ready" && (
        <div className="grid gap-6">
          <div className="flex items-center gap-4">
            {profile.data.avatarUrl?.startsWith("/") &&
            !profile.data.avatarUrl.startsWith("//") ? (
              <img
                src={profile.data.avatarUrl}
                className="h-12 w-12 rounded-full object-cover"
                alt=""
              />
            ) : (
              <div
                aria-hidden="true"
                className="grid h-12 w-12 place-items-center rounded-full bg-slate-100 text-base font-semibold text-slate-700"
              >
                {(profile.data.fullName ?? profile.data.email)
                  .slice(0, 1)
                  .toUpperCase()}
              </div>
            )}
            <div>
              <p className="text-sm font-semibold">
                {profile.data.fullName ?? profile.data.email}
              </p>
              <p className="text-sm text-slate-500">
                {profile.data.email} · Joined{" "}
                {accountDate(profile.data.createdAt)}
              </p>
            </div>
          </div>
          <Form key={revision} onSubmit={update}>
            <Field label="Display name">
              <Input
                name="full_name"
                autoComplete="name"
                maxLength={256}
                defaultValue={profile.data.fullName ?? ""}
              />
            </Field>
            <div>
              <Button disabled={profileAction.pending}>Save profile</Button>
            </div>
          </Form>
          <Status state={profileAction.state} />
          <Form onSubmit={upload}>
            <Field label="Profile image">
              <Input
                name="file"
                type="file"
                accept="image/jpeg,image/png,image/webp"
                required
              />
            </Field>
            <div>
              <Button variant="outline" disabled={avatarAction.pending}>
                Upload image
              </Button>
            </div>
          </Form>
          <Status state={avatarAction.state} />
        </div>
      )}
    </Panel>
  );
}

function PasswordPanel() {
  const action = useAccountCommand();
  function submit(data: FormData, form: HTMLFormElement) {
    const revoke = data.has("revoke");
    void action.submit(
      (signal) =>
        call(
          `${api}/profile/change-password`,
          signal,
          json("POST", {
            current_password: value(data, "current"),
            new_password: value(data, "password"),
            revoke_other_sessions: revoke,
          }),
        ),
      () => {
        form.reset();
        return revoke
          ? "Password changed and other sessions revoked."
          : "Password changed.";
      },
    );
  }
  return (
    <Panel
      title="Password"
      description="Choose a strong password and decide whether to keep your other sessions active."
    >
      <Form onSubmit={submit}>
        <Field label="Current password">
          <Input
            name="current"
            type="password"
            required
            autoComplete="current-password"
            maxLength={128}
          />
        </Field>
        <Field label="New password">
          <Input
            name="password"
            type="password"
            required
            autoComplete="new-password"
            {...strongPassword}
          />
        </Field>
        <label className="flex items-center gap-2 text-sm">
          <input name="revoke" type="checkbox" defaultChecked /> Revoke other
          sessions
        </label>
        <div>
          <Button disabled={action.pending}>Change password</Button>
        </div>
        <Status state={action.state} />
      </Form>
    </Panel>
  );
}

function ProvidersPanel() {
  const action = useAccountCommand();
  function unlink(provider: string) {
    void action.submit(
      (signal) =>
        call(`${auth}/oauth/${provider}/link`, signal, json("DELETE")),
      () => `${provider === "google" ? "Google" : "GitHub"} was disconnected.`,
    );
  }
  return (
    <Panel
      title="Sign-in providers"
      description="Connect a provider or remove its access to this account."
    >
      <div className="grid gap-4">
        <OAuthButtons link />
        <div className="grid gap-3 border-t border-slate-200 pt-4">
          <ConfirmAction
            title="Disconnect Google"
            description="Google will no longer sign in to this account."
            onConfirm={() => unlink("google")}
            disabled={action.pending}
          />
          <ConfirmAction
            title="Disconnect GitHub"
            description="GitHub will no longer sign in to this account."
            onConfirm={() => unlink("github")}
            disabled={action.pending}
          />
        </div>
        <Status state={action.state} />
      </div>
    </Panel>
  );
}

function SessionsPanel({
  onIdentityChanged,
}: {
  onIdentityChanged: IdentityChange;
}) {
  const [revision, reload] = useRevision();
  const sessions = useAccountRead(`${auth}/sessions`, sessionsSchema, revision);
  const action = useAccountCommand();
  function clearIdentity() {
    onIdentityChanged("signed-out");
  }
  function revoke(path: string, current: boolean, message: string) {
    void action.submit(
      (signal) => call(path, signal, json("DELETE")),
      () => {
        if (current) clearIdentity();
        else reload();
        return message;
      },
    );
  }
  function logout() {
    void action.submit(
      async (signal) => {
        const result = await withSessionCookieLock(() =>
          call(`${auth}/logout`, signal, json("POST")),
        );
        if (result.kind === "success") return result;
        const check = await apiRequest(`${auth}/me`, { signal });
        return check.kind === "failure" && check.error.status === 401
          ? { kind: "success" as const, data: null }
          : result;
      },
      () => {
        clearIdentity();
        return "Signed out.";
      },
    );
  }
  return (
    <Panel
      title="Sessions"
      description="Review active sessions, revoke access, or sign out on this device."
    >
      <div className="grid gap-5">
        <ReadStatus state={sessions} retry={reload} />
        {sessions.kind === "ready" &&
          (sessions.data.length ? (
            <ul className="divide-y divide-slate-200">
              {sessions.data.map((session) => (
                <li
                  key={session.sessionId}
                  className="flex flex-wrap items-center justify-between gap-3 py-3"
                >
                  <div>
                    <p className="text-sm font-semibold">
                      {session.deviceName ?? "Unnamed device"}
                      {session.isCurrent && " · This session"}
                    </p>
                    <p className="text-xs text-slate-500">
                      Started {accountDate(session.createdAt)} · Expires{" "}
                      {accountDate(session.expiresAt)}
                    </p>
                  </div>
                  <ConfirmAction
                    title="Revoke session"
                    description={`${session.deviceName ?? "This device"} will need to sign in again.`}
                    onConfirm={() =>
                      revoke(
                        `${auth}/sessions/${encodeURIComponent(session.sessionId)}`,
                        session.isCurrent,
                        "Session revoked.",
                      )
                    }
                    disabled={action.pending}
                  />
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-slate-500">No active sessions found.</p>
          ))}
        <div className="flex flex-wrap items-start gap-3">
          <ConfirmAction
            title="Revoke other sessions"
            description="All other devices will need to sign in again. This session will remain active."
            onConfirm={() =>
              revoke(
                `${auth}/sessions?keep_current=true`,
                false,
                "Other sessions revoked.",
              )
            }
            disabled={action.pending}
          />
          <ConfirmAction
            title="Revoke every session"
            description="All devices, including this one, will need to sign in again."
            onConfirm={() =>
              revoke(
                `${auth}/sessions?keep_current=false`,
                true,
                "All sessions revoked.",
              )
            }
            disabled={action.pending}
            destructive
          />
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={action.pending}
            onClick={logout}
          >
            Sign out
          </Button>
        </div>
        <Status state={action.state} />
      </div>
    </Panel>
  );
}

const noIdentityChange = () => undefined;

export default function Account({
  signedIn = false,
  signedOut = false,
  onIdentityChanged = noIdentityChange,
}: {
  signedIn?: boolean;
  signedOut?: boolean;
  onIdentityChanged?: IdentityChange;
}) {
  const handoff = readAccountHandoff(window.location);
  if (handoff.kind !== "account")
    return <AccountHandoff key={handoff.kind} handoff={handoff} />;
  if (!signedIn)
    return (
      <GuestAccount
        onIdentityChanged={onIdentityChanged}
        signedOut={signedOut}
      />
    );
  return (
    <Page
      title="Account"
      description="Manage your profile, sign-in methods, and active sessions."
    >
      <div className="grid gap-5 xl:grid-cols-2">
        <ProfilePanel />
        <PasswordPanel />
        <ProvidersPanel />
        <SessionsPanel onIdentityChanged={onIdentityChanged} />
      </div>
    </Page>
  );
}
