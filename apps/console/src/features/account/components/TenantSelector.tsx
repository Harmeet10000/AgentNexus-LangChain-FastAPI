import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useState,
  type PropsWithChildren,
} from "react";
import {
  getActiveTenantId,
  setActiveTenantId,
} from "../../../lib/http/consoleApi";
import { listTenantOptions, type TenantOption } from "../api/tenantApi";
import { activateTenant } from "../../../lib/http/tenantContext";
import { LiveAnnouncement } from "../../../components/common/LiveAnnouncement";

type TenantIdentity = {
  options: TenantOption[];
  tenantId: string | null;
  choice: string;
  loading: boolean;
  error: string;
  chooseTenant: (tenantId: string) => boolean;
};

const TenantIdentityContext = createContext<TenantIdentity | null>(null);

export function isAuthorizedTenantSelection(
  options: TenantOption[],
  tenantId: string,
): boolean {
  return options.some((option) => option.tenantId === tenantId);
}

export function TenantIdentityProvider({
  children,
}: PropsWithChildren): React.JSX.Element {
  const [options, setOptions] = useState<TenantOption[]>([]);
  const [tenantId, setTenantId] = useState<string | null>(null);
  const [choice, setChoice] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  function chooseTenant(nextTenantId: string): boolean {
    if (!isAuthorizedTenantSelection(options, nextTenantId)) {
      setError("That workspace is not available to this account.");
      return false;
    }
    setError("");
    setChoice(nextTenantId);
    if (tenantId === nextTenantId) return true;

    // The request client aborts old tenant work synchronously before listeners
    // clear route state and start their next authorized read.
    activateTenant(nextTenantId);
    setTenantId(nextTenantId);
    return true;
  }

  useEffect(() => {
    let active = true;
    const previouslySelectedTenantId = getActiveTenantId();
    setActiveTenantId(null);
    void listTenantOptions()
      .then((memberships) => {
        if (!active) return;
        setOptions(memberships);
        setError(
          memberships.length ? "" : "No authorized workspaces are available.",
        );

        const current = memberships.find(
          (option) => option.tenantId === previouslySelectedTenantId,
        );
        const initial =
          current ?? (memberships.length === 1 ? memberships[0] : null);
        if (initial) {
          setChoice(initial.tenantId);
          if (getActiveTenantId() !== initial.tenantId) {
            activateTenant(initial.tenantId);
          }
          setTenantId(initial.tenantId);
        } else {
          setTenantId(null);
          setChoice("");
          setActiveTenantId(null);
        }
      })
      .catch(() => {
        if (active) {
          setOptions([]);
          setTenantId(null);
          setChoice("");
          setActiveTenantId(null);
          setError(
            "Workspace choices are unavailable. Retry after the service recovers.",
          );
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const value = useMemo<TenantIdentity>(
    () => ({
      options,
      tenantId,
      choice,
      loading,
      error,
      chooseTenant,
    }),
    [options, tenantId, choice, loading, error],
  );

  return (
    <TenantIdentityContext.Provider value={value}>
      {children}
    </TenantIdentityContext.Provider>
  );
}

export function useTenantIdentity(): TenantIdentity {
  const value = useContext(TenantIdentityContext);
  if (!value) throw new Error("TenantIdentityProvider is required");
  return value;
}

export function TenantSelector(): React.JSX.Element {
  const { options, choice, loading, error, chooseTenant } = useTenantIdentity();

  return (
    <TenantPicker
      options={options}
      choice={choice}
      loading={loading}
      error={error}
      onSelect={(next) => {
        if (next) chooseTenant(next);
      }}
    />
  );
}

type TenantPickerProps = {
  options: TenantOption[];
  choice: string;
  loading: boolean;
  error: string;
  onSelect: (tenantId: string) => void;
};

export function TenantPicker({
  options,
  choice,
  loading,
  error,
  onSelect,
}: TenantPickerProps): React.JSX.Element {
  const statusMessage = loading
    ? "Loading authorized workspaces…"
    : options.length === 0
      ? "No authorized workspaces are available."
      : options.length < 2
        ? "Current authorized workspace"
        : choice
          ? `Current workspace: ${options.find((option) => option.tenantId === choice)?.displayName ?? "selected"}.`
          : "Choose a workspace to load tenant-scoped data.";

  return (
    <div className="border-b border-line bg-white px-4 py-3 text-ink sm:px-6 lg:px-10">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center gap-x-4 gap-y-2">
        <label
          htmlFor="console-tenant-choice"
          className="text-sm font-semibold"
        >
          Workspace
        </label>
        <select
          id="console-tenant-choice"
          aria-describedby="console-tenant-status"
          aria-busy={loading}
          value={choice}
          onChange={(event) => onSelect(event.currentTarget.value)}
          disabled={loading || options.length < 2}
          className="min-h-10 min-w-48 rounded-lg border border-line px-3 text-sm disabled:opacity-70"
        >
          {!choice && (
            <option value="" disabled>
              Choose an authorized workspace
            </option>
          )}
          {options.map((option) => (
            <option key={option.tenantId} value={option.tenantId}>
              {option.displayName}
            </option>
          ))}
        </select>
        <p
          id="console-tenant-status"
          aria-live="off"
          className="text-sm text-muted"
        >
          {error || statusMessage}
        </p>
        <LiveAnnouncement message={error ? "" : loading ? "" : statusMessage} />
        <LiveAnnouncement message={error} urgency="assertive" />
      </div>
    </div>
  );
}
