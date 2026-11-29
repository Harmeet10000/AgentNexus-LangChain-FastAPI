"""Plan persistence operations."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID

from returns.result import Failure, Success
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.platform.db.postgres.diagnostics import add_database_error_note
from app.platform.observability.logging import logger, trace_layer

from .exceptions import PlanConflictError, PlanInfrastructureError, PlanNotFoundError
from .models import Plan

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.selectable import Select

    from .exceptions import PlanResult


def _coerce_plan_uuid(plan_id: str | UUID) -> UUID | None:
    """Parse a caller-supplied plan id; ``None`` means it cannot address a row.

    A non-UUID path parameter can never match the UUID primary key — feeding it
    to Postgres only produces a driver cast error (a raw SQL/asyncpg disclosure
    rendered as a 500). A malformed id is therefore "not found", decided here
    before any statement is executed.
    """
    if isinstance(plan_id, UUID):
        return plan_id
    try:
        return UUID(plan_id)
    except (ValueError, AttributeError, TypeError):
        return None


def _not_found(plan_id: str | UUID) -> PlanNotFoundError:
    return PlanNotFoundError(
        message="Plan not found",
        details={"plan_id": str(plan_id)},
        source="plan_repository",
        plan_id=str(plan_id),
    )


class PlanRepository:
    """Repository for billing plan lifecycle."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    @trace_layer("repository")
    async def create(self, plan: Plan) -> PlanResult[Plan]:
        try:
            self.session.add(plan)
            await self.session.flush()
            return Success(plan)
        except IntegrityError as exc:
            add_database_error_note(exc, table="plans")
            await self.session.rollback()
            logger.bind(operation="create", plan_name=plan.name, error=str(exc)).exception(
                "plan_repository_failed"
            )
            return Failure(
                PlanConflictError(
                    message="Plan creation failed due to a constraint violation",
                    details={"name": plan.name},
                    source="plan_repository",
                )
            )
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="plans")
            await self.session.rollback()
            logger.bind(operation="create", error=str(exc)).exception("plan_repository_failed")
            return Failure(
                PlanInfrastructureError(
                    message="Database error while creating plan",
                    source="plan_repository",
                    operation="create",
                )
            )

    @trace_layer("repository")
    async def find_by_id(self, plan_id: str | UUID) -> PlanResult[Plan | None]:
        plan_uuid = _coerce_plan_uuid(plan_id)
        if plan_uuid is None:
            return Failure(_not_found(plan_id))
        try:
            statement: Select[tuple[Plan]] = select(Plan).where(Plan.id == plan_id)
            result = await self.session.execute(statement)
            plan = result.scalar_one_or_none()
            if plan is None:
                return Failure(
                    PlanNotFoundError(
                        message="Plan not found",
                        details={"plan_id": str(plan_id)},
                        source="plan_repository",
                        plan_id=str(plan_id),
                    )
                )
            return Success(plan)
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="plans")
            await self.session.rollback()
            logger.bind(operation="find_by_id", plan_id=str(plan_id), error=str(exc)).exception(
                "plan_repository_failed"
            )
            return Failure(
                PlanInfrastructureError(
                    message="Database error while fetching plan",
                    details={"plan_id": str(plan_id)},
                    source="plan_repository",
                    operation="find_by_id",
                )
            )

    @trace_layer("repository")
    async def find_by_name(self, name: str) -> PlanResult[Plan | None]:
        """Find an ACTIVE plan by name (Requirement 1.6: unique among active plans)."""
        try:
            statement: Select[tuple[Plan]] = select(Plan).where(
                Plan.name == name, Plan.is_active.is_(True)
            )
            result = await self.session.execute(statement)
            return Success(result.scalar_one_or_none())
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="plans")
            await self.session.rollback()
            logger.bind(operation="find_by_name", plan_name=name, error=str(exc)).exception(
                "plan_repository_failed"
            )
            return Failure(
                PlanInfrastructureError(
                    message="Database error while finding plan by name",
                    details={"name": name},
                    source="plan_repository",
                    operation="find_by_name",
                )
            )

    async def find_by_operation_key(self, operation_key: str) -> PlanResult[Plan | None]:
        """Find a local plan/version by its durable create/update request key."""
        try:
            statement: Select[tuple[Plan]] = select(Plan).where(
                Plan.metadata_["billing_operation_key"].as_string() == operation_key
            )
            result = await self.session.execute(statement)
            return Success(result.scalar_one_or_none())
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="plans", operation="find_by_operation_key")
            await self.session.rollback()
            return Failure(
                PlanInfrastructureError(
                    message="Database error while finding plan operation",
                    details={"operation_key": operation_key},
                    source="plan_repository",
                    operation="find_by_operation_key",
                )
            )

    async def find_by_idempotency_scope(self, scope: str) -> PlanResult[Plan | None]:
        """Find a plan bound to ``user + request key``.

        The operation ledger remains the authority for provider mutations;
        this additive metadata lookup binds the HTTP key to its canonical
        request payload without a schema migration.
        """
        try:
            statement: Select[tuple[Plan]] = select(Plan).where(
                Plan.metadata_["billing_idempotency_scope"].as_string() == scope
            )
            return Success((await self.session.execute(statement)).scalar_one_or_none())
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="plans", operation="find_by_idempotency_scope")
            await self.session.rollback()
            return Failure(
                PlanInfrastructureError(
                    message="Database error while finding plan idempotency binding",
                    details={"scope": scope},
                    source="plan_repository",
                    operation="find_by_idempotency_scope",
                )
            )

    @trace_layer("repository")
    async def list_active(self, *, limit: int = 50, offset: int = 0) -> PlanResult[list[Plan]]:
        try:
            statement: Select[tuple[Plan]] = (
                select(Plan)
                .where(Plan.is_active.is_(True))
                .order_by(Plan.created_at)
                .limit(limit)
                .offset(offset)
            )
            result = await self.session.execute(statement)
            return Success(list(result.scalars().all()))
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="plans")
            await self.session.rollback()
            logger.bind(operation="list_active", error=str(exc)).exception("plan_repository_failed")
            return Failure(
                PlanInfrastructureError(
                    message="Database error while listing plans",
                    source="plan_repository",
                    operation="list_active",
                )
            )

    @trace_layer("repository")
    async def archive(self, plan_id: str | UUID) -> PlanResult[Plan | None]:
        """Soft-delete a plan. Existing subscriptions keep their plan version."""
        plan_uuid = _coerce_plan_uuid(plan_id)
        if plan_uuid is None:
            return Failure(_not_found(plan_id))
        try:
            statement = (
                update(Plan)
                .where(Plan.id == plan_id)
                .values(is_active=False, updated_at=datetime.now(tz=UTC))
                .returning(Plan)
            )
            result = await self.session.execute(statement)
            plan = result.scalar_one_or_none()
            if plan is None:
                return Failure(
                    PlanNotFoundError(
                        message="Plan not found",
                        details={"plan_id": str(plan_id)},
                        source="plan_repository",
                        plan_id=str(plan_id),
                    )
                )
            return Success(plan)
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="plans")
            await self.session.rollback()
            logger.bind(operation="archive", plan_id=str(plan_id), error=str(exc)).exception(
                "plan_repository_failed"
            )
            return Failure(
                PlanInfrastructureError(
                    message="Database error while archiving plan",
                    details={"plan_id": str(plan_id)},
                    source="plan_repository",
                    operation="archive",
                )
            )

    @trace_layer("repository")
    async def update(self, plan: Plan, *, values: dict[str, object]) -> PlanResult[Plan]:
        try:
            statement = (
                update(table=Plan)
                .where(Plan.id == plan.id)
                .values(**values, updated_at=datetime.now(tz=UTC))
                .returning(Plan)
            )
            result = await self.session.execute(statement)
            updated = result.scalar_one_or_none()
            if updated is None:
                return Failure(
                    PlanNotFoundError(
                        message="Plan not found",
                        details={"plan_id": str(plan.id)},
                        source="plan_repository",
                        plan_id=str(plan.id),
                    )
                )
            return Success(updated)
        except IntegrityError as exc:
            add_database_error_note(exc, table="plans")
            await self.session.rollback()
            logger.bind(operation="update", plan_id=str(plan.id), error=str(exc)).exception(
                "plan_repository_failed"
            )
            return Failure(
                PlanConflictError(
                    message="Plan update failed due to a constraint violation",
                    details={"plan_id": str(plan.id)},
                    source="plan_repository",
                )
            )
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="plans")
            await self.session.rollback()
            logger.bind(operation="update", plan_id=str(plan.id), error=str(exc)).exception(
                "plan_repository_failed"
            )
            return Failure(
                PlanInfrastructureError(
                    message="Database error while updating plan",
                    details={"plan_id": str(plan.id)},
                    source="plan_repository",
                    operation="update",
                )
            )
