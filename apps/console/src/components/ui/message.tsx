import type { ComponentProps } from "react";
import { twMerge } from "tailwind-merge";

// Adapted from https://github.com/shadcn-ui/ui/blob/main/apps/v4/registry/new-york-v4/ui/message.tsx.
export function Message({
  align = "start",
  className,
  ...props
}: ComponentProps<"article"> & { align?: "start" | "end" }) {
  return (
    <article
      data-slot="message"
      data-align={align}
      className={twMerge(
        "group/message relative flex w-full min-w-0 gap-2 text-sm data-[align=end]:flex-row-reverse",
        className,
      )}
      {...props}
    />
  );
}

export function MessageContent({ className, ...props }: ComponentProps<"div">) {
  return (
    <div
      data-slot="message-content"
      className={twMerge(
        "flex w-full min-w-0 flex-col gap-2.5 [overflow-wrap:anywhere] group-data-[align=end]/message:*:data-slot:self-end",
        className,
      )}
      {...props}
    />
  );
}
