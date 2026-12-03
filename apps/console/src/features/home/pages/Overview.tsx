import {
  ArrowDownRight,
  ArrowUpRight,
  FileStack,
  FolderUp,
  Gavel,
  Radar,
  Search,
} from "lucide-react";
import { Link } from "@tanstack/react-router";
import type { Identity } from "../../account/api/session";

export default function Overview({ identity }: { identity: Identity }) {
  const tools = [
    {
      title: "Manage documents",
      text: "Upload source material and track it through processing.",
      key: "documents",
      icon: FileStack,
    },
    {
      title: "Review with Agent Saul",
      text: "Ask questions against ready documents and review findings.",
      key: "agent-saul",
      icon: Gavel,
    },
    {
      title: "Search your sources",
      text: "Find passages and answers across your workspace.",
      key: "search",
      icon: Search,
    },
    {
      title: "Run a crawl",
      text: "Collect web pages and inspect the resulting content.",
      key: "crawler",
      icon: Radar,
    },
  ];
  const name = (identity.full_name ?? identity.fullName)
    ?.trim()
    .split(/\s+/)[0];
  return (
    <main className="ws-page ws-overview" id="workspace-content" tabIndex={-1}>
      <section className="ws-hero">
        <div className="ws-hero-content">
          <h1>{name ? `Welcome, ${name}` : "Your workspace"}</h1>
          <p>
            Bring your sources together, find the evidence you need, and move
            work into review.
          </p>
          <Link className="ws-hero-action" to="/documents">
            <FolderUp size={17} /> Upload a document <ArrowUpRight size={15} />
          </Link>
        </div>
        <div className="ws-hero-art" aria-hidden="true" />
      </section>
      <section className="ws-overview-tools" aria-labelledby="tools-heading">
        <h2 id="tools-heading">Get to work</h2>
        <div className="ws-tool-grid">
          {tools.map(({ title, text, key, icon: Icon }) => (
            <Link
              key={key}
              className="ws-tool-card"
              to={
                key === "documents"
                  ? "/documents"
                  : key === "agent-saul"
                    ? "/agent-saul"
                    : key === "search"
                      ? "/search"
                      : "/crawler"
              }
            >
              <span className="ws-tool-icon">
                <Icon size={20} />
              </span>
              <ArrowDownRight className="ws-tool-arrow" size={18} />
              <h3>{title}</h3>
              <p>{text}</p>
            </Link>
          ))}
        </div>
      </section>
    </main>
  );
}
