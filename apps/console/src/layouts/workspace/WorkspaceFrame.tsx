import {
  BookOpen,
  Compass,
  CreditCard,
  FileStack,
  Gavel,
  LayoutGrid,
  Menu,
  Radar,
  Search,
  ShieldCheck,
  UserRound,
  X,
} from "lucide-react";
import { Link, useRouterState } from "@tanstack/react-router";
import { Suspense, useEffect, useRef, type ReactNode } from "react";
import { Button } from "../../components/ui/button";
import { SheetTrigger } from "../../components/ui/sheet";
import { Page } from "../../components/common/Page";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarHeader,
  SidebarProvider,
  useSidebar,
} from "../../components/ui/sidebar";
import { TenantSelector } from "../../features/account/components/TenantSelector";
import type { Identity } from "../../features/account/api/session";
import { accountRoute, workspaceCapabilities } from "../../routes/navigation";
import "./workspace.css";

const work = [
  { key: "", to: "/", label: "Overview", icon: LayoutGrid },
  { key: "documents", to: "/documents", label: "Documents", icon: FileStack },
  { key: "agent-saul", to: "/agent-saul", label: "Agent Saul", icon: Gavel },
  { key: "search", to: "/search", label: "Search", icon: Search },
  { key: "crawler", to: "/crawler", label: "Crawler", icon: Radar },
];
const settings = [
  { key: "account", to: "/account", label: "Account", icon: UserRound },
  { key: "billing", to: "/billing", label: "Billing", icon: CreditCard },
  {
    key: "administration",
    to: "/administration",
    label: "Administration",
    icon: ShieldCheck,
  },
];
export default function WorkspaceFrame({
  route,
  user,
  children,
  canManageCorpus = false,
}: {
  route: string;
  user: Identity | null;
  children: ReactNode;
  canManageCorpus?: boolean;
}) {
  return (
    <SidebarProvider>
      <WorkspaceFrameContent
        route={route}
        user={user}
        canManageCorpus={canManageCorpus}
      >
        {children}
      </WorkspaceFrameContent>
    </SidebarProvider>
  );
}

function WorkspaceFrameContent({
  route,
  user,
  children,
  canManageCorpus = false,
}: {
  route: string;
  user: Identity | null;
  children: ReactNode;
  canManageCorpus?: boolean;
}) {
  const { openMobile, setOpenMobile } = useSidebar();
  const pathname = useRouterState({
    select: (state) => state.location.pathname,
  });
  const previousPath = useRef(pathname);
  const routeDismissal = useRef(false);
  const capabilities = workspaceCapabilities();
  const canAdmin =
    user && (canManageCorpus || ["admin", "moderator"].includes(user.role));
  const activeKey = accountRoute.test(route) ? "account" : route;
  const label =
    [...work, ...settings].find((entry) => entry.key === activeKey)?.label ??
    "Workspace";
  const userLabel = user?.full_name ?? user?.fullName ?? user?.email;

  useEffect(() => {
    if (previousPath.current === pathname) return;
    previousPath.current = pathname;
    routeDismissal.current = openMobile;
    setOpenMobile(false);
  }, [openMobile, pathname, setOpenMobile]);

  function navItem({
    key,
    to,
    label: itemLabel,
    icon: Icon,
  }: (typeof work)[number] | (typeof settings)[number]) {
    return (
      <Link
        key={key}
        to={to}
        aria-current={activeKey === key ? "page" : undefined}
        className="ws-nav-item"
      >
        <Icon size={18} />
        <span>{itemLabel}</span>
      </Link>
    );
  }

  function sidebarContent() {
    return (
      <>
        <SidebarHeader>
          <Link
            to={capabilities.workspace ? "/" : "/retrieval-feedback"}
            className="ws-brand"
          >
            <span>
              <Compass size={23} />
            </span>
            Saul Workspace
          </Link>
        </SidebarHeader>
        <SidebarContent>
          <nav aria-label="Workspace navigation">
            {user && capabilities.workspace && (
              <SidebarGroup label="Workspace">{work.map(navItem)}</SidebarGroup>
            )}
            <SidebarGroup label="Settings">
              {settings
                .filter(
                  (entry) =>
                    entry.key === "account" ||
                    (user &&
                      capabilities.workspace &&
                      (entry.key !== "administration" || canAdmin)),
                )
                .map(navItem)}
            </SidebarGroup>
          </nav>
        </SidebarContent>
        {user && capabilities.feedback && (
          <SidebarFooter className="ws-sidebar-footer">
            <Link
              className="ws-nav-item"
              to="/retrieval-feedback"
              aria-current={route === "retrieval-feedback" ? "page" : undefined}
            >
              <BookOpen size={17} /> Retrieval feedback
            </Link>
          </SidebarFooter>
        )}
      </>
    );
  }

  return (
    <div className="ws-frame">
      <a className="ws-skip" href="#workspace-content">
        Skip to content
      </a>
      <Sidebar
        aria-label="Workspace sidebar"
        onCloseAutoFocus={(event) => {
          if (!routeDismissal.current) return;
          routeDismissal.current = false;
          event.preventDefault();
          requestAnimationFrame(() =>
            document
              .getElementById("workspace-content")
              ?.focus({ preventScroll: true }),
          );
        }}
      >
        {sidebarContent()}
      </Sidebar>
      <div className="ws-body">
        <div className="ws-topbar">
          <SheetTrigger asChild>
            <Button
              className="ws-mobile-menu"
              variant="ghost"
              type="button"
              aria-label={openMobile ? "Close navigation" : "Open navigation"}
            >
              {openMobile ? <X size={21} /> : <Menu size={21} />}
            </Button>
          </SheetTrigger>
          <div className="ws-breadcrumb">
            <span>Workspace</span>
            <span aria-hidden="true">/</span>
            <strong>{label}</strong>
          </div>
          {user && (
            <div className="ws-topbar-account">
              <div className="ws-tenant">
                <TenantSelector />
              </div>
              <Link
                to="/account"
                search={{ return_to: undefined }}
                className="ws-user-chip"
                aria-label={userLabel ?? "Account"}
              >
                {userLabel?.slice(0, 1).toUpperCase() ?? "A"}
              </Link>
            </div>
          )}
        </div>
        <Suspense
          fallback={
            <Page title={label} description="Loading workspace tool…">
              <div className="ws-skeleton" role="status">
                Loading…
              </div>
            </Page>
          }
        >
          {children}
        </Suspense>
      </div>
    </div>
  );
}
