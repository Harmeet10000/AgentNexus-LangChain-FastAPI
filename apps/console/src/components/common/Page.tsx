import type { ReactNode } from "react";

export function Page({
  title,
  description,
  className,
  children,
}: {
  title: string;
  description: string;
  className?: string;
  children?: ReactNode;
}) {
  return (
    <main
      className={["ws-page", className].filter(Boolean).join(" ")}
      id="workspace-content"
      tabIndex={-1}
    >
      <header className="ws-page-heading">
        <h1>{title}</h1>
        <p>{description}</p>
      </header>
      {children}
    </main>
  );
}

export function Panel({
  title,
  description,
  children,
}: {
  title: string;
  description?: string;
  children: ReactNode;
}) {
  return (
    <section className="ws-panel">
      <header className="ws-panel-heading">
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </header>
      {children}
    </section>
  );
}
