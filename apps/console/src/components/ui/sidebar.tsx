import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ComponentProps,
  type ReactNode,
} from "react";
import {
  Sheet,
  SheetContent as RadixSheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "./sheet";

type SidebarContextValue = {
  isMobile: boolean;
  openMobile: boolean;
  setOpenMobile: (open: boolean) => void;
};

const SidebarContext = createContext<SidebarContextValue | null>(null);

export function SidebarProvider({ children }: { children: ReactNode }) {
  const [isMobile, setIsMobile] = useState(false);
  const [openMobile, setOpenMobile] = useState(false);

  useEffect(() => {
    const media = window.matchMedia("(max-width: 680px)");
    const updateIsMobile = () => setIsMobile(media.matches);
    updateIsMobile();
    media.addEventListener("change", updateIsMobile);
    return () => media.removeEventListener("change", updateIsMobile);
  }, []);

  useEffect(() => {
    if (!isMobile && openMobile) setOpenMobile(false);
  }, [isMobile, openMobile]);

  const contextValue = useMemo(
    () => ({ isMobile, openMobile, setOpenMobile }),
    [isMobile, openMobile],
  );

  return (
    <Sheet open={openMobile} onOpenChange={setOpenMobile}>
      <SidebarContext.Provider value={contextValue}>
        {children}
      </SidebarContext.Provider>
    </Sheet>
  );
}

export function useSidebar() {
  const context = useContext(SidebarContext);
  if (!context) {
    throw new Error("useSidebar must be used within a SidebarProvider.");
  }
  return context;
}

export function Sidebar({
  children,
  className,
  onCloseAutoFocus,
  ...props
}: ComponentProps<"aside"> & {
  onCloseAutoFocus?: ComponentProps<
    typeof RadixSheetContent
  >["onCloseAutoFocus"];
}) {
  const { isMobile } = useSidebar();

  if (isMobile) {
    return (
      <RadixSheetContent
        side="left"
        className="ws-mobile-sheet"
        aria-label={props["aria-label"]}
        onCloseAutoFocus={onCloseAutoFocus}
      >
        <SheetHeader className="sr-only">
          <SheetTitle>Workspace navigation</SheetTitle>
          <SheetDescription>Navigate the workspace.</SheetDescription>
        </SheetHeader>
        <aside
          data-slot="sidebar"
          data-mobile="true"
          className={[
            "ws-sidebar flex h-full flex-col border-r border-line bg-white p-4",
            className,
          ]
            .filter(Boolean)
            .join(" ")}
          {...props}
        >
          {children}
        </aside>
      </RadixSheetContent>
    );
  }

  return (
    <aside
      data-slot="sidebar"
      className={[
        "ws-sidebar flex h-dvh flex-col border-r border-line bg-white p-4",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      {...props}
    >
      {children}
    </aside>
  );
}

export function SidebarHeader({
  children,
  className,
  ...props
}: ComponentProps<"div">) {
  return (
    <div
      data-slot="sidebar-header"
      className={["shrink-0", className].filter(Boolean).join(" ")}
      {...props}
    >
      {children}
    </div>
  );
}

export function SidebarContent({
  children,
  className,
  ...props
}: ComponentProps<"div">) {
  return (
    <div
      data-slot="sidebar-content"
      className={["min-h-0 flex-1 overflow-y-auto", className]
        .filter(Boolean)
        .join(" ")}
      {...props}
    >
      {children}
    </div>
  );
}

export function SidebarFooter({
  children,
  className,
  ...props
}: ComponentProps<"div">) {
  return (
    <div
      data-slot="sidebar-footer"
      className={["mt-auto shrink-0", className].filter(Boolean).join(" ")}
      {...props}
    >
      {children}
    </div>
  );
}

export function SidebarGroup({
  children,
  className,
  label,
  ...props
}: ComponentProps<"section"> & { label: string; children: ReactNode }) {
  return (
    <section
      data-slot="sidebar-group"
      className={["ws-nav-group", className].filter(Boolean).join(" ")}
      {...props}
    >
      <p>{label}</p>
      {children}
    </section>
  );
}
