import * as DialogPrimitive from "@radix-ui/react-dialog";
import type { ComponentProps } from "react";
import { twMerge } from "tailwind-merge";

export const Dialog = DialogPrimitive.Root;
export const DialogTrigger = DialogPrimitive.Trigger;
export const DialogPortal = DialogPrimitive.Portal;
export const DialogClose = DialogPrimitive.Close;

export function DialogOverlay({
  className,
  ...props
}: ComponentProps<typeof DialogPrimitive.Overlay>) {
  return (
    <DialogPrimitive.Overlay
      data-slot="dialog-overlay"
      className={twMerge(
        "fixed inset-0 z-50 bg-black/40 data-[state=closed]:hidden",
        className,
      )}
      {...props}
    />
  );
}

export function DialogContent({
  className,
  children,
  portal = true,
  overlay = true,
  forceMount = false,
  ...props
}: Omit<ComponentProps<typeof DialogPrimitive.Content>, "forceMount"> & {
  portal?: boolean;
  overlay?: boolean;
  forceMount?: boolean;
}) {
  const content = (
    <>
      {overlay && (
        <DialogOverlay {...(forceMount ? { forceMount: true } : {})} />
      )}
      <DialogPrimitive.Content
        {...(forceMount ? { forceMount: true } : {})}
        data-slot="dialog-content"
        className={twMerge(
          "fixed left-1/2 top-1/2 z-50 grid max-h-[calc(100dvh-2rem)] w-[calc(100%-2rem)] max-w-xl -translate-x-1/2 -translate-y-1/2 gap-4 overflow-y-auto border border-line bg-white p-5 text-ink shadow-panel outline-none data-[state=closed]:hidden sm:p-7",
          className,
        )}
        {...props}
      >
        {children}
      </DialogPrimitive.Content>
    </>
  );
  return portal ? (
    <DialogPortal {...(forceMount ? { forceMount: true } : {})}>
      {content}
    </DialogPortal>
  ) : (
    content
  );
}

export function DialogHeader({ className, ...props }: ComponentProps<"div">) {
  return (
    <div
      data-slot="dialog-header"
      className={["flex flex-col gap-1.5 text-left", className]
        .filter(Boolean)
        .join(" ")}
      {...props}
    />
  );
}

export function DialogTitle({
  className,
  ...props
}: ComponentProps<typeof DialogPrimitive.Title>) {
  return (
    <DialogPrimitive.Title
      data-slot="dialog-title"
      className={["font-display text-xl font-semibold", className]
        .filter(Boolean)
        .join(" ")}
      {...props}
    />
  );
}

export function DialogDescription({
  className,
  ...props
}: ComponentProps<typeof DialogPrimitive.Description>) {
  return (
    <DialogPrimitive.Description
      data-slot="dialog-description"
      className={["text-sm leading-6 text-muted", className]
        .filter(Boolean)
        .join(" ")}
      {...props}
    />
  );
}
