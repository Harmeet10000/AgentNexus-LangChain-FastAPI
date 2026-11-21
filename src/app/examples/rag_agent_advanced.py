"""
Advanced RAG CLI Agent with Multiple Strategies
===============================================
Implements multiple RAG strategies:
- Query Expansion
- Re-ranking
- Agentic RAG (semantic search + full file retrieval)
- Multi-Query RAG
- Self-Reflective RAG
- Context-aware chunking (via Docling HybridChunker - already in ingestion)
"""

import asyncio
import os
import sys

from dotenv import load_dotenv
from google.api_core.exceptions import GoogleAPIError
from openai import OpenAIError

from app.capabilities.ai.embeddings import EmbeddingTaskType, embed_text
from app.platform.observability.logging import logger

# Load environment variables
load_dotenv(".env")

# Global database pool
db_pool = None

# Initialize cross-encoder for re-ranking
reranker = None


async def initialize_db() -> None:

    logger.info("Database connection pool initialized")


async def close_db() -> None:

    logger.info("Database connection pool closed")


def initialize_reranker():
    logger.info("Cross-encoder loaded")


# ======================
# STRATEGY 1: QUERY EXPANSION
# ======================


async def expand_query_variations(ctx: RunContext[None], query: str) -> List[str]:
    """
    Generate multiple variations of a query for better retrieval.

    Args:
        query: Original search query

    Returns:
        List of query variations including the original
    """
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    expansion_prompt = f"""Generate 3 different variations of this search query.
Each variation should capture a different perspective or phrasing while maintaining the same intent.

Original query: {query}

Return only the 3 variations, one per line, without numbers or bullets."""

    try:
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": expansion_prompt}],
            temperature=0.7,
        )

        variations_text = response.choices[0].message.content.strip()
        variations = [v.strip() for v in variations_text.split("\n") if v.strip()]

        # Return original + variations
        return [query, *variations[:3]]

    except (OpenAIError, GoogleAPIError) as e:
        e.add_note("operation=expand_query")
        logger.bind(operation="expand_query").exception("Query expansion failed")
        return [query]  # Fallback to original query


# ======================
# STRATEGY 2 & 3: MULTI-QUERY RAG (parallel search with variations)
# ======================


async def search_with_multi_query(ctx: RunContext[None], query: str, limit: int = 5) -> str:
    """
    Search using multiple query variations in parallel (Multi-Query RAG).

    This combines query expansion with parallel execution for better recall.

    Args:
        query: The search query
        limit: Results per query variation

    Returns:
        Formatted deduplicated search results
    """
    try:
        if not db_pool:
            await initialize_db()

        # Generate query variations
        queries = await expand_query_variations(ctx, query)
        logger.bind(query_count=len(queries)).info("Multi-query search")

        # Execute searches in parallel
        all_results = []
        search_tasks = []

        async with db_pool.acquire() as conn:
            for q in queries:
                query_embedding = await embed_text(q, task_type=EmbeddingTaskType.QUERY)
                embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

                task = conn.fetch(
                    """
                    SELECT * FROM match_chunks($1::vector, $2)
                    """,
                    embedding_str,
                    limit,
                )
                search_tasks.append(task)

            # Execute all searches concurrently
            results_lists = await asyncio.gather(*search_tasks)

            # Collect all results
            for results in results_lists:
                all_results.extend(results)

        if not all_results:
            return "No relevant information found."

        # Deduplicate by chunk ID and keep highest similarity
        seen = {}
        for row in all_results:
            chunk_id = row["chunk_id"]
            if chunk_id not in seen or row["similarity"] > seen[chunk_id]["similarity"]:
                seen[chunk_id] = row

        from operator import itemgetter

        unique_results = sorted(seen.values(), key=itemgetter("similarity"), reverse=True)[:limit]

        # Format results
        response_parts = [
            f"[Source: {row['document_title']}]\n{row['content']}\n" for row in unique_results
        ]

        return f"Found {len(response_parts)} relevant results:\n\n" + "\n---\n".join(response_parts)

    except (OpenAIError, GoogleAPIError) as e:
        e.add_note("operation=search_with_multi_query")
        logger.bind(operation="search_with_multi_query").exception("Multi-query search failed")
        return f"Search error: {e!s}"


# ======================
# STRATEGY 3: RE-RANKING
# ======================


async def search_with_reranking(ctx: RunContext[None], query: str, limit: int = 5) -> str:
    """
    Two-stage retrieval: Fast vector search + precise cross-encoder re-ranking.

    Args:
        query: The search query
        limit: Final number of results to return after re-ranking

    Returns:
        Formatted re-ranked search results
    """
    try:
        if not db_pool:
            await initialize_db()

        initialize_reranker()

        # Stage 1: Fast vector retrieval (retrieve more candidates)
        query_embedding = await embed_text(query, task_type=EmbeddingTaskType.QUERY)
        embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

        # Retrieve 20 candidates for re-ranking
        candidate_limit = min(limit * 4, 20)

        async with db_pool.acquire() as conn:
            results = await conn.fetch(
                """
                SELECT * FROM match_chunks($1::vector, $2)
                """,
                embedding_str,
                candidate_limit,
            )

        if not results:
            return "No relevant information found."

        # Stage 2: Re-rank with cross-encoder
        logger.bind(candidate_count=len(results)).info("Re-ranking candidates")

        pairs = [[query, row["content"]] for row in results]
        scores = reranker.predict(pairs)

        # Combine results with new scores
        reranked = sorted(zip(results, scores, strict=True), key=itemgetter(1), reverse=True)[
            :limit
        ]

        # Format results
        response_parts = []
        for row, score in reranked:
            response_parts.append(
                f"[Source: {row['document_title']} | Relevance: {score:.2f}]\n{row['content']}\n"
            )

        return f"Found {len(response_parts)} highly relevant results:\n\n" + "\n---\n".join(
            response_parts
        )

    except (OpenAIError, GoogleAPIError) as e:
        e.add_note("operation=search_with_reranking")
        logger.bind(operation="search_with_reranking").exception("Re-ranking search failed")
        return f"Search error: {e!s}"


# ======================
# STRATEGY 4: AGENTIC RAG (Semantic Search + Full File Retrieval)
# ======================


async def search_knowledge_base(ctx: RunContext[None], query: str, limit: int = 5) -> str:
    """
    Standard semantic search over chunks.

    Args:
        query: The search query
        limit: Maximum number of results

    Returns:
        Formatted search results
    """
    try:
        if not db_pool:
            await initialize_db()

        query_embedding = await embed_text(query, task_type=EmbeddingTaskType.QUERY)
        embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

        async with db_pool.acquire() as conn:
            results = await conn.fetch(
                """
                SELECT * FROM match_chunks($1::vector, $2)
                """,
                embedding_str,
                limit,
            )

        if not results:
            return "No relevant information found in the knowledge base for your query."
        response_parts = [
            f"[Source: {row['document_title']}]\n{row['content']}\n" for row in results
        ]

        return f"Found {len(response_parts)} relevant results:\n\n" + "\n---\n".join(response_parts)

    except (OpenAIError, GoogleAPIError) as e:
        e.add_note("operation=search_knowledge_base")
        logger.bind(operation="search_knowledge_base").exception("Knowledge base search failed")
        return f"Search error: {e!s}"


async def retrieve_full_document(ctx: RunContext[None], document_title: str) -> str:
    """
    Retrieve the full content of a specific document by title.

    Use this when chunks don't provide enough context or when you need
    to see the complete document.

    Args:
        document_title: The title of the document to retrieve

    Returns:
        Full document content
    """
    try:
        if not db_pool:
            await initialize_db()

        async with db_pool.acquire() as conn:
            result = await conn.fetchrow(
                """
                SELECT title, content, source
                FROM documents
                WHERE title ILIKE $1
                LIMIT 1
                """,
                f"%{document_title}%",
            )

        if not result:
            # Try to list available documents
            async with db_pool.acquire() as conn:
                docs = await conn.fetch(
                    """
                    SELECT title FROM documents
                    ORDER BY created_at DESC
                    LIMIT 10
                    """
                )

            doc_list = "\n- ".join([doc["title"] for doc in docs])
            return f"Document '{document_title}' not found. Available documents:\n- {doc_list}"

        return (
            f"**Document: {result['title']}**\n\nSource: {result['source']}\n\n{result['content']}"
        )

    except (OpenAIError, GoogleAPIError) as e:
        e.add_note("operation=retrieve_full_document")
        logger.bind(operation="retrieve_full_document").exception("Full document retrieval failed")
        return f"Error retrieving document: {e!s}"


# ======================
# STRATEGY 5: SELF-REFLECTIVE RAG
# ======================


async def search_with_self_reflection(ctx: RunContext[None], query: str, limit: int = 5) -> str:
    """
    Self-reflective search: evaluate results and refine if needed.

    This implements a simple self-reflection loop:
    1. Perform initial search
    2. Grade relevance of results
    3. If results are poor, refine query and search again

    Args:
        query: The search query
        limit: Number of results to return

    Returns:
        Formatted search results with reflection metadata
    """
    try:
        if not db_pool:
            await initialize_db()

        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # Initial search
        query_embedding = await embed_text(query, task_type=EmbeddingTaskType.QUERY)
        embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

        async with db_pool.acquire() as conn:
            results = await conn.fetch(
                """
                SELECT * FROM match_chunks($1::vector, $2)
                """,
                embedding_str,
                limit,
            )

        if not results:
            return "No relevant information found."

        # Self-reflection: Grade relevance
        grade_prompt = f"""Query: {query}

Retrieved Documents:
{chr(10).join([f"{i + 1}. {r['content'][:200]}..." for i, r in enumerate(results)])}

Grade the overall relevance of these documents to the query on a scale of 1-5:
1 = Not relevant at all
2 = Slightly relevant
3 = Moderately relevant
4 = Relevant
5 = Highly relevant

Respond with only a single number (1-5) and a brief reason."""

        try:
            grade_response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": grade_prompt}],
                temperature=0,
            )

            grade_text = grade_response.choices[0].message.content.strip()
            grade_score = int(grade_text.split()[0])

        except (OpenAIError, GoogleAPIError) as e:
            e.add_note("operation=self_reflection_grading")
            logger.bind(operation="self_reflection_grading").warning(
                "Grading failed, proceeding with results"
            )
            grade_score = 3  # Assume moderate relevance

        # If relevance is low, refine query
        if grade_score < 3:
            logger.bind(grade_score=grade_score).info("Low relevance score, refining query")

            refine_prompt = f"""The query "{query}" returned low-relevance results.
Suggest an improved, more specific query that might find better results.
Respond with only the improved query, nothing else."""

            try:
                refine_response = await client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": refine_prompt}],
                    temperature=0.7,
                )

                refined_query = refine_response.choices[0].message.content.strip()
                logger.bind(refined_query=refined_query).info("Refined query")

                # Search again with refined query
                refined_embedding = await embed_text(
                    refined_query, task_type=EmbeddingTaskType.QUERY
                )
                refined_embedding_str = "[" + ",".join(map(str, refined_embedding)) + "]"

                async with db_pool.acquire() as conn:
                    results = await conn.fetch(
                        """
                        SELECT * FROM match_chunks($1::vector, $2)
                        """,
                        refined_embedding_str,
                        limit,
                    )

                reflection_note = (
                    f"\n[Reflection: Refined query from '{query}' to '{refined_query}']\n"
                )

            except (OpenAIError, GoogleAPIError) as e:
                e.add_note("operation=self_reflection_refine_query")
                logger.bind(operation="self_reflection_refine_query").warning(
                    "Query refinement failed"
                )
                reflection_note = "\n[Reflection: Initial results had low relevance]\n"
        else:
            reflection_note = f"\n[Reflection: Results deemed relevant (score: {grade_score}/5)]\n"

        # Format final results
        response_parts = [
            f"[Source: {row['document_title']}]\n{row['content']}\n" for row in results
        ]

        return (
            reflection_note
            + f"Found {len(response_parts)} results:\n\n"
            + "\n---\n".join(response_parts)
        )

    except (OpenAIError, GoogleAPIError) as e:
        e.add_note("operation=search_with_self_reflection")
        logger.bind(operation="search_with_self_reflection").exception(
            "Self-reflective search failed"
        )
        return f"Search error: {e!s}"


# ======================
# CREATE AGENT WITH ALL STRATEGIES
# ======================

agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="""You are an advanced knowledge assistant with multiple retrieval strategies at your disposal.

AVAILABLE TOOLS:
1. search_knowledge_base - Standard semantic search over document chunks
2. retrieve_full_document - Get complete document when chunks aren't enough
3. search_with_multi_query - Use multiple query variations for better recall
4. search_with_reranking - Use two-stage retrieval with re-ranking for precision
5. search_with_self_reflection - Evaluate and refine search results automatically

STRATEGY SELECTION GUIDE:
- Use search_knowledge_base for most queries (fast, reliable)
- Use retrieve_full_document when you need full context or found relevant chunks but need more
- Use search_with_multi_query when query is ambiguous or could be interpreted multiple ways
- Use search_with_reranking when precision is critical (legal, medical, financial queries)
- Use search_with_self_reflection for complex research questions

You can use multiple tools in sequence if needed. Be concise but thorough.""",
    tools=[
        search_knowledge_base,
        retrieve_full_document,
        search_with_multi_query,
        search_with_reranking,
        search_with_self_reflection,
    ],
)


async def run_cli() -> None:
    """Run the agent in an interactive CLI with streaming."""

    await initialize_db()

    logger.info("=" * 60)
    logger.info("Advanced RAG Knowledge Assistant")
    logger.info("=" * 60)
    logger.info("Multiple retrieval strategies available!")
    logger.info("Type 'quit', 'exit', or press Ctrl+C to exit.")
    logger.info("=" * 60)

    message_history = []

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                break

            if not user_input:
                continue

            if user_input.lower() in {"quit", "exit", "bye"}:
                logger.info("Assistant: Thank you for using the knowledge assistant. Goodbye!")
                break

            logger.info("Assistant: ")

            try:
                async with agent.run_stream(user_input, message_history=message_history) as result:
                    async for text in result.stream_text(delta=True):
                        pass  # ponytail: stdout streaming, loguru can't stream per-token

                    logger.info("Stream complete")
                    message_history = result.all_messages()

            except KeyboardInterrupt:
                logger.info("\n[Interrupted]")
                break
            except (OpenAIError, GoogleAPIError) as e:
                e.add_note("operation=run_cli_agent")
                logger.bind(operation="run_cli_agent").exception("Agent error")

    except KeyboardInterrupt:
        logger.info("Goodbye!")
    finally:
        await close_db()


async def main() -> None:
    """Main entry point."""

    if not os.getenv("DATABASE_URL"):
        logger.error("DATABASE_URL environment variable is required")
        sys.exit(1)

    if not os.getenv("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY environment variable is required")
        sys.exit(1)

    await run_cli()
