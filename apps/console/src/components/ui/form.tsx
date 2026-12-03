import type { ComponentProps, ReactNode } from "react";

export function Field({
  label,
  children,
}: {
  label: string;
  children: ReactNode;
}) {
  return (
    <label className="ws-field">
      <span>{label}</span>
      {children}
    </label>
  );
}

export function Input(props: ComponentProps<"input">) {
  return (
    <input
      {...props}
      data-slot="input"
      className={["ws-input", props.className].filter(Boolean).join(" ")}
    />
  );
}
