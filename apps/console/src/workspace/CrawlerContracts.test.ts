import { describe, expect, test } from "bun:test";
import {
  crawlBody,
  crawlStatusLabel,
  cursorNumber,
  emptyCrawlDraft,
  isTerminalCrawl,
  jobPath,
  pagesPath,
  readJob,
  webSearchPath,
  type CrawlStatus,
} from "./CrawlerContracts";

describe("crawler contract views", () => {
  test("terminal states stop polling and non-terminal states continue", () => {
    const terminal: CrawlStatus[] = [
      "completed",
      "partial",
      "failed",
      "cancelled",
    ];
    const active: CrawlStatus[] = ["pending", "running", "cancelling"];
    for (const status of terminal) expect(isTerminalCrawl(status)).toBe(true);
    for (const status of active) expect(isTerminalCrawl(status)).toBe(false);
    for (const status of [...terminal, ...active]) {
      expect(crawlStatusLabel(status).length > 0).toBe(true);
    }
  });

  test("job read applies defaults and rejects malformed responses", () => {
    const job = readJob({
      crawl_id: "abc",
      status: "running",
      created_at: "2026-01-01T00:00:00Z",
    });
    expect(job !== null).toBe(true);
    expect(job?.total_pages).toBe(0);
    expect(job?.content_truncated).toBe(false);
    expect(
      readJob({ crawl_id: "abc", status: "unknown", created_at: "x" }) === null,
    ).toBe(true);
    expect(readJob(null) === null).toBe(true);
  });

  test("paths encode ids and carry pagination inputs", () => {
    expect(jobPath("a/b")).toBe("/api/v2/crawler/crawl/a%2Fb");
    expect(pagesPath("id", 10, 5)).toBe(
      "/api/v2/crawler/crawl/id/pages?cursor=10&limit=5",
    );
    expect(webSearchPath("a b", 3, false)).toBe(
      "/api/v2/crawler/search?query=a+b&max_results=3&include_answer=false",
    );
    expect(cursorNumber("12")).toBe(12);
    expect(cursorNumber("nope")).toBe(0);
    expect(cursorNumber(null)).toBe(0);
  });

  test("crawl body uses backend snake_case fields", () => {
    const body = crawlBody({
      ...emptyCrawlDraft,
      url: "  https://example.com  ",
      maxDepth: 2,
    });
    expect(body["url"]).toBe("https://example.com");
    expect(body["max_depth"]).toBe(2);
    expect(body["max_pages"]).toBe(10);
    expect(body["include_chunks"]).toBe(false);
  });
});
