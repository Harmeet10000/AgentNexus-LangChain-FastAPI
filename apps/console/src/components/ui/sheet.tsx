import type { ComponentProps } from "react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "./dialog";

export const Sheet = Dialog;
export const SheetTrigger = DialogTrigger;

export function SheetContent({
  side = "right",
  portal = true,
  overlay = true,
  forceMount = false,
  className,
  ...props
}: ComponentProps<typeof DialogContent> & {
  side?: "top" | "right" | "bottom" | "left";
  portal?: boolean;
  overlay?: boolean;
  forceMount?: boolean;
}) {
  const sideClass = {
    top: "inset-x-0 top-0 max-h-[85dvh] w-full translate-x-0 translate-y-0",
    right:
      "inset-y-0 right-0 left-auto h-dvh max-h-dvh w-[min(30rem,94vw)] translate-x-0 translate-y-0",
    bottom:
      "inset-x-0 bottom-0 max-h-[85dvh] w-full translate-x-0 translate-y-0",
    left: "inset-y-0 left-0 right-auto h-dvh max-h-dvh w-[min(30rem,94vw)] translate-x-0 translate-y-0",
  }[side];
  return (
    <DialogContent
      data-slot="sheet-content"
      portal={portal}
      overlay={overlay}
      forceMount={forceMount}
      className={[
        "rounded-none border-0 bg-[#f5f4f0] p-4 shadow-2xl sm:p-6",
        sideClass,
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      {...props}
    />
  );
}

export function SheetHeader(props: ComponentProps<typeof DialogHeader>) {
  return <DialogHeader data-slot="sheet-header" {...props} />;
}

export function SheetTitle(props: ComponentProps<typeof DialogTitle>) {
  return <DialogTitle data-slot="sheet-title" {...props} />;
}

export function SheetDescription(
  props: ComponentProps<typeof DialogDescription>,
) {
  return <DialogDescription data-slot="sheet-description" {...props} />;
}
