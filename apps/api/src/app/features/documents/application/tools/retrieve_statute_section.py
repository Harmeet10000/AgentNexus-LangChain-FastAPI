"""
Tool: retrieve_statute_section

Compliance agent tool.  Point lookup — NOT semantic search.

When the compliance agent already knows the statute and section
(e.g., "IT Act 2000, Section 43A"), use this tool for the exact text.

This is separate from search_legal_precedents deliberately:
  search_legal_precedents → discovery (don't know what applies yet)
  retrieve_statute_section → lookup   (know exactly what to fetch)

Idempotency: section lookups are pure reads — same input always returns
same output.  Cached in Redis for the session TTL, Postgres for 30 days.
"""

from __future__ import annotations

from typing import Annotated, Any

from langchain.tools import ToolRuntime
from langchain_core.tools import InjectedToolArg, tool
from langchain_core.tools.base import BaseTool

from app.features.documents.application.ports.legal_corpus import (
    LegalCorpusReader,
    LegalCorpusUnavailableError,
)
from app.platform.observability.logging import logger
from app.platform.resilience.idempotency import IdempotencyGuard, ToolResult

from .authorization import ToolRuntimeContext, trusted_tool_context


def make_retrieve_statute_section_tool(
    legal_corpus: LegalCorpusReader,
    idempotency: IdempotencyGuard,
) -> BaseTool:

    @tool
    async def retrieve_statute_section(
        act_name: str,
        section_ref: str,
        jurisdiction: str,
        *,
        runtime: Annotated[ToolRuntime[ToolRuntimeContext] | None, InjectedToolArg] = None,
        user_id: Annotated[str | None, InjectedToolArg] = None,
        thread_id: Annotated[str | None, InjectedToolArg] = None,
        step_id: Annotated[str | None, InjectedToolArg] = None,
    ) -> dict[str, Any]:
        """Retrieve the exact text of a specific statute section.

        Use this when you already know the statute and section number.
        For discovery (don't know which statute applies), use search_legal_precedents.

        Args:
            act_name: Name of the act (e.g., 'Indian Contract Act 1872')
            section_ref: Section reference (e.g., '73', '43A', '2(h)')
            jurisdiction: Jurisdiction (e.g., 'India', 'India - Maharashtra')
            Runtime identity and document scope are injected by LangGraph.
        """
        authz = trusted_tool_context(
            runtime,
            legacy_user_id=user_id,
            legacy_thread_id=thread_id,
            legacy_step_id=step_id,
        )
        authz.require_operation("evidence.read")
        log = logger.bind(tool="retrieve_statute_section", act=act_name, section=section_ref)

        idem_key = IdempotencyGuard.make_key(
            step_id=authz.step_id,
            structural={
                "act_name": act_name,
                "section_ref": section_ref,
                "jurisdiction": jurisdiction,
            },
            content=None,
            user_id=authz.user_id,
            tool_name="retrieve_statute_section",
            tenant_id=authz.tenant_id,
            allowed_doc_ids=authz.allowed_doc_ids,
            evidence_policy="mechanically_verified",
            document_versions=authz.document_versions,
            thread_id=authz.thread_id,
            run_id=authz.run_id,
            checkpoint_id=authz.checkpoint_id,
        )
        cached = await idempotency.get(idem_key)
        if cached is not None:
            log.debug("statute_section_cache_hit")
            return cached.model_dump()

        try:
            row = await legal_corpus.get_statute_section(
                act_name=act_name,
                section_ref=section_ref,
                jurisdiction=jurisdiction,
                tenant_id=authz.tenant_id,
                allowed_doc_ids=authz.allowed_doc_ids,
                legacy_user_id=user_id if authz.legacy_compat else None,
            )
        except LegalCorpusUnavailableError as exc:
            # Honesty (group 6): an unreachable corpus is NOT a missing section.
            log.exception("statute_fetch_failed")
            unavailable = ToolResult.unavailable_result(
                reason=f"statute corpus unreachable ({exc.backend_error_type})",
                act_name=act_name,
                section_ref=section_ref,
            )
            return unavailable.model_dump()

        if row is None:
            result = ToolResult.fail(
                error=f"Section {section_ref} of {act_name} not found in {jurisdiction}",
                act_name=act_name,
                section_ref=section_ref,
            )
        else:
            result = ToolResult.ok(
                data={
                    "id": row.id,
                    "act_name": row.act_name,
                    "section_ref": row.section_ref,
                    "title": row.title,
                    "body": row.body,
                    "jurisdiction": row.jurisdiction,
                    "year": row.year,
                    "source": "postgres_statutes",
                },
                tool="retrieve_statute_section",
            )

        await idempotency.set(
            key=idem_key,
            result=result,
            tool_name="retrieve_statute_section",
            user_id=authz.tenant_id,
            thread_id=authz.thread_id,
            step_id=authz.step_id,
        )
        log.info("statute_section_retrieved", found=result.success)
        return result.model_dump()

    return retrieve_statute_section
