import * as Effect from "effect/Effect";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";

const nonNegativeInt = Schema.Int.check(Schema.isGreaterThanOrEqualTo(0));

export const apiRoot = "/api/v2";
export const crawlerRoot = `${apiRoot}/crawler`;

export const crawlStatuses = [
  "pending",
  "running",
  "completed",
  "partial",
  "failed",
  "cancelling",
  "cancelled",
] as const;

export const crawlJobSchema = Schema.Struct({
  crawl_id: Schema.String,
  status: Schema.Literals(crawlStatuses),
  created_at: Schema.String,
  started_at: Schema.optionalKey(Schema.NullOr(Schema.String)),
  completed_at: Schema.optionalKey(Schema.NullOr(Schema.String)),
  total_pages: nonNegativeInt.pipe(
    Schema.withDecodingDefaultTypeKey(Effect.succeed(0)),
  ),
  successful_pages: nonNegativeInt.pipe(
    Schema.withDecodingDefaultTypeKey(Effect.succeed(0)),
  ),
  failed_pages: nonNegativeInt.pipe(
    Schema.withDecodingDefaultTypeKey(Effect.succeed(0)),
  ),
  next_page_cursor: Schema.optionalKey(Schema.NullOr(Schema.String)),
  error_message: Schema.optionalKey(Schema.NullOr(Schema.String)),
  content_truncated: Schema.Boolean.pipe(
    Schema.withDecodingDefaultTypeKey(Effect.succeed(false)),
  ),
});

export type CrawlJob = Schema.Schema.Type<typeof crawlJobSchema>;
export type CrawlStatus = CrawlJob["status"];

export const crawlPageSchema = Schema.Struct({
  url: Schema.String,
  page_id: Schema.optionalKey(Schema.NullOr(Schema.String)),
  success: Schema.Boolean,
  title: Schema.optionalKey(Schema.NullOr(Schema.String)),
  word_count: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  error_message: Schema.optionalKey(Schema.NullOr(Schema.String)),
  processing_errors: Schema.Array(Schema.String).pipe(
    Schema.withDecodingDefaultTypeKey(Effect.succeed([])),
  ),
  cached: Schema.Boolean.pipe(
    Schema.withDecodingDefaultTypeKey(Effect.succeed(false)),
  ),
});

export const crawlPageListSchema = Schema.Struct({
  crawl_id: Schema.String,
  items: Schema.Array(crawlPageSchema),
  next_cursor: Schema.optionalKey(Schema.NullOr(Schema.String)),
});

export const crawlChunkSchema = Schema.Struct({
  text: Schema.String,
  index: Schema.Int,
  headers: Schema.String,
  char_count: Schema.Int,
  word_count: Schema.Int,
  truncated: Schema.Boolean.pipe(
    Schema.withDecodingDefaultTypeKey(Effect.succeed(false)),
  ),
});

export const crawlJobChunkSchema = Schema.Struct({
  crawl_id: Schema.String,
  page_id: Schema.String,
  page_url: Schema.String,
  chunk: crawlChunkSchema,
});

export const crawlChunkListSchema = Schema.Struct({
  crawl_id: Schema.String,
  items: Schema.Array(crawlJobChunkSchema),
  next_cursor: Schema.optionalKey(Schema.NullOr(Schema.String)),
});

export const crawlChunkSearchSchema = Schema.Struct({
  crawl_id: Schema.String,
  query: Schema.String,
  items: Schema.Array(crawlJobChunkSchema),
});

export const webSearchResultSchema = Schema.Struct({
  url: Schema.String,
  title: Schema.String,
  content: Schema.String,
  score: Schema.Number,
  published_date: Schema.optionalKey(Schema.NullOr(Schema.String)),
});

export const webSearchSchema = Schema.Struct({
  success: Schema.Boolean,
  query: Schema.String,
  answer: Schema.optionalKey(Schema.NullOr(Schema.String)),
  results: Schema.Array(webSearchResultSchema),
  total_results: Schema.Int,
});

export const rateLimitSchema = Schema.Struct({
  remaining_minute: Schema.Int,
  remaining_hour: Schema.Int,
});

export type CrawlPageList = Schema.Schema.Type<typeof crawlPageListSchema>;
export type CrawlChunkList = Schema.Schema.Type<typeof crawlChunkListSchema>;
export type CrawlChunkSearch = Schema.Schema.Type<
  typeof crawlChunkSearchSchema
>;
export type WebSearch = Schema.Schema.Type<typeof webSearchSchema>;
export type RateLimit = Schema.Schema.Type<typeof rateLimitSchema>;

export function readJob(value: unknown): CrawlJob | null {
  const parsed = Schema.decodeUnknownResult(crawlJobSchema)(value);
  return Result.isSuccess(parsed) ? parsed.success : null;
}

export function isTerminalCrawl(status: CrawlStatus): boolean {
  switch (status) {
    case "completed":
    case "partial":
    case "failed":
    case "cancelled":
      return true;
    case "pending":
    case "running":
    case "cancelling":
      return false;
    default: {
      const unreachable: never = status;
      return unreachable;
    }
  }
}

export function crawlStatusLabel(status: CrawlStatus): string {
  switch (status) {
    case "pending":
      return "Accepted — queued for a worker";
    case "running":
      return "Active — crawling";
    case "cancelling":
      return "Cancellation requested — awaiting worker";
    case "cancelled":
      return "Cancelled";
    case "partial":
      return "Partial results";
    case "completed":
      return "Complete";
    case "failed":
      return "Failed";
    default: {
      const unreachable: never = status;
      return unreachable;
    }
  }
}

export function displayDate(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? "Unavailable" : date.toLocaleString();
}

export function snippet(value: string, limit = 240): string {
  const text = value.replace(/\s+/g, " ").trim();
  return text.length <= limit ? text : `${text.slice(0, limit)}…`;
}

export function jobPath(crawlId: string): string {
  return `${crawlerRoot}/crawl/${encodeURIComponent(crawlId)}`;
}

export function pagesPath(
  crawlId: string,
  cursor: number,
  limit: number,
): string {
  const query = new URLSearchParams({
    cursor: String(cursor),
    limit: String(limit),
  });
  return `${jobPath(crawlId)}/pages?${query}`;
}

export function chunksPath(
  crawlId: string,
  cursor: number,
  limit: number,
): string {
  const query = new URLSearchParams({
    cursor: String(cursor),
    limit: String(limit),
  });
  return `${jobPath(crawlId)}/chunks?${query}`;
}

export function chunkSearchPath(
  crawlId: string,
  query: string,
  limit: number,
): string {
  const params = new URLSearchParams({ query, limit: String(limit) });
  return `${jobPath(crawlId)}/chunks/search?${params}`;
}

export function webSearchPath(
  query: string,
  maxResults: number,
  includeAnswer: boolean,
): string {
  const params = new URLSearchParams({
    query,
    max_results: String(maxResults),
    include_answer: String(includeAnswer),
  });
  return `${crawlerRoot}/search?${params}`;
}

export const rateLimitPath = `${crawlerRoot}/rate-limit`;

export type CrawlDraft = {
  url: string;
  mode: "markdown" | "html";
  maxDepth: number;
  maxPages: number;
  useProxy: boolean;
  bypassCache: boolean;
  summary: boolean;
  includeChunks: boolean;
};

export const emptyCrawlDraft: CrawlDraft = {
  url: "",
  mode: "markdown",
  maxDepth: 1,
  maxPages: 10,
  useProxy: false,
  bypassCache: false,
  summary: false,
  includeChunks: false,
};

export function crawlBody(draft: CrawlDraft): Record<string, unknown> {
  return {
    url: draft.url.trim(),
    mode: draft.mode,
    max_depth: draft.maxDepth,
    max_pages: draft.maxPages,
    use_proxy: draft.useProxy,
    bypass_cache: draft.bypassCache,
    summary: draft.summary,
    include_chunks: draft.includeChunks,
  };
}

export function cursorNumber(value: string | null | undefined): number {
  if (!value) return 0;
  const parsed = Number(value);
  return Number.isSafeInteger(parsed) && parsed >= 0 ? parsed : 0;
}
