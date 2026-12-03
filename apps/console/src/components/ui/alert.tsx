import type { ComponentProps } from "react";

export function Alert({ className, role, ...props }: ComponentProps<"p">) {
  return (
    <p
      {...props}
      data-slot="alert"
      role={role ?? "alert"}
      className={["ws-notice ws-notice-error", className]
        .filter(Boolean)
        .join(" ")}
    />
  );
}
