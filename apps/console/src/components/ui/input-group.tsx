import type { ComponentProps } from "react";
import { twMerge } from "tailwind-merge";

// Adapted from https://github.com/shadcn-ui/ui/blob/main/apps/v4/registry/new-york-v4/ui/input-group.tsx,
// retaining only the textarea composer exports used by Agent Saul.
export function InputGroup({ className, ...props }: ComponentProps<"div">) {
  return (
    <div
      data-slot="input-group"
      role="group"
      className={twMerge(
        "group/input-group relative flex w-full min-w-0 flex-col overflow-hidden rounded-xl border border-line bg-[#fcfcfa] transition-[color,box-shadow] outline-none focus-within:border-forest focus-within:ring-1 focus-within:ring-forest",
        className,
      )}
      {...props}
    />
  );
}

export function InputGroupTextarea({
  className,
  ...props
}: ComponentProps<"textarea">) {
  return (
    <textarea
      data-slot="input-group-control"
      className={twMerge(
        "w-full resize-y border-0 bg-transparent px-4 py-3 text-sm leading-6 placeholder:text-[#929d9a] focus:outline-none focus:ring-0 disabled:cursor-not-allowed disabled:opacity-60",
        className,
      )}
      {...props}
    />
  );
}

export function InputGroupAddon({
  align = "block-end",
  className,
  ...props
}: ComponentProps<"div"> & { align?: "block-start" | "block-end" }) {
  return (
    <div
      role="group"
      data-slot="input-group-addon"
      data-align={align}
      className={twMerge(
        "flex h-auto w-full cursor-text items-center justify-between gap-3 border-line px-3 py-2 text-sm",
        align === "block-start"
          ? "order-first border-b pb-3"
          : "order-last border-t pt-2",
        className,
      )}
      onClick={(event) => {
        if ((event.target as HTMLElement).closest("button")) return;
        event.currentTarget.parentElement?.querySelector("textarea")?.focus();
      }}
      {...props}
    />
  );
}
