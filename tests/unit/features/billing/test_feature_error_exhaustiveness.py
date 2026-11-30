"""Every feature error union is exhaustive and transport-neutral."""

from pathlib import Path
from typing import TypeAliasType, cast, get_args

import pytest

from app.features.agent_saul.domain.errors import (
    AgentSaulConsoleNotFoundError,
    AgentSaulConsoleOriginError,
    AgentSaulDocumentIngestionFailedError,
    AgentSaulDocumentNotFoundError,
    AgentSaulDocumentNotReadyError,
    AgentSaulError,
    AgentSaulInfrastructureError,
    AgentSaulRunAlreadyActiveError,
    AgentSaulRunResumeUnavailableError,
    AgentSaulRunThreadNotFoundError,
    AgentSaulValidationError,
)
from app.features.auth.domain.errors import (
    AuthAdminAuthorizationError,
    AuthAdminConflictError,
    AuthAdminInfrastructureError,
    AuthAuthenticationError,
    AuthAuthorizationError,
    AuthConflictError,
    AuthError,
    AuthInfrastructureError,
    AuthNotFoundError,
    AuthProvisioningPendingError,
    AuthRefreshReuseError,
    AuthSessionNotFoundError,
    AuthValidationError,
)
from app.features.billing.dunning.exceptions import (
    DunningError,
    DunningExternalServiceError,
    DunningInfrastructureError,
)
from app.features.billing.plans.exceptions import (
    PlanConflictError,
    PlanError,
    PlanInfrastructureError,
    PlanNotFoundError,
    PlanValidationError,
)
from app.features.billing.subscriptions.exceptions import (
    SubscriptionDuplicateError,
    SubscriptionError,
    SubscriptionInfrastructureError,
    SubscriptionInvalidTransitionError,
    SubscriptionNotFoundError,
    SubscriptionPlanNotFoundError,
    SubscriptionRefundError,
    SubscriptionTransientInfrastructureError,
    SubscriptionValidationError,
    SubscriptionVersionConflictError,
)
from app.features.crawler.domain.errors import (
    CrawlerCrawlError,
    CrawlerError,
    CrawlerJobNotFoundError,
    CrawlerQueueUnavailableError,
    CrawlerResultNotReadyError,
    CrawlerSearchError,
    CrawlerValidationError,
)
from app.features.documents.domain.errors import (
    DeletionPolicyNotApprovedError,
    DocumentChunkConflictError,
    DocumentConflictError,
    DocumentDatabaseError,
    DocumentEmbeddingWidthError,
    DocumentError,
    DocumentFeedbackAuthorizationError,
    DocumentGraphWriteError,
    DocumentIngestionCheckpointError,
    DocumentNotFoundError,
    DocumentRecoveryUnavailableError,
    DocumentStatusNotFoundError,
    DocumentStorageError,
    DocumentValidationError,
)
from app.features.profile.domain.errors import (
    ProfileAuthenticationError,
    ProfileConflictError,
    ProfileError,
    ProfileInfrastructureError,
    ProfileStorageError,
    ProfileValidationError,
)
from app.kernel.errors import ErrorKind, FeatureError
from app.platform.http.result.render import http_status_for_kind

_FEATURES_ROOT = Path(__file__).parents[2] / "apps/api/src/app/features"
_ERROR_UNIONS = (
    AgentSaulError,
    AuthError,
    DunningError,
    PlanError,
    SubscriptionError,
    CrawlerError,
    DocumentError,
    ProfileError,
)
_ALLOWED_STATUSES = {401, 403, 404, 409, 422, 500, 502, 503}
_EXPECTED_MEMBERS: dict[TypeAliasType, frozenset[type[FeatureError]]] = {
    AgentSaulError: frozenset(
        {
            AgentSaulValidationError,
            AgentSaulInfrastructureError,
            AgentSaulConsoleOriginError,
            AgentSaulConsoleNotFoundError,
            AgentSaulRunAlreadyActiveError,
            AgentSaulRunThreadNotFoundError,
            AgentSaulRunResumeUnavailableError,
            AgentSaulDocumentNotFoundError,
            AgentSaulDocumentNotReadyError,
            AgentSaulDocumentIngestionFailedError,
        }
    ),
    AuthError: frozenset(
        {
            AuthValidationError,
            AuthNotFoundError,
            AuthSessionNotFoundError,
            AuthConflictError,
            AuthAuthenticationError,
            AuthRefreshReuseError,
            AuthAuthorizationError,
            AuthInfrastructureError,
            AuthProvisioningPendingError,
            AuthAdminConflictError,
            AuthAdminAuthorizationError,
            AuthAdminInfrastructureError,
        }
    ),
    DunningError: frozenset({DunningInfrastructureError, DunningExternalServiceError}),
    PlanError: frozenset(
        {PlanNotFoundError, PlanConflictError, PlanValidationError, PlanInfrastructureError}
    ),
    SubscriptionError: frozenset(
        {
            SubscriptionNotFoundError,
            SubscriptionDuplicateError,
            SubscriptionVersionConflictError,
            SubscriptionInvalidTransitionError,
            SubscriptionPlanNotFoundError,
            SubscriptionInfrastructureError,
            SubscriptionTransientInfrastructureError,
            SubscriptionValidationError,
            SubscriptionRefundError,
        }
    ),
    CrawlerError: frozenset(
        {
            CrawlerValidationError,
            CrawlerSearchError,
            CrawlerCrawlError,
            CrawlerJobNotFoundError,
            CrawlerResultNotReadyError,
            CrawlerQueueUnavailableError,
        }
    ),
    DocumentError: frozenset(
        {
            DocumentNotFoundError,
            DocumentStatusNotFoundError,
            DocumentConflictError,
            DocumentChunkConflictError,
            DocumentValidationError,
            DocumentStorageError,
            DocumentDatabaseError,
            DocumentEmbeddingWidthError,
            DocumentGraphWriteError,
            DocumentIngestionCheckpointError,
            DeletionPolicyNotApprovedError,
            DocumentFeedbackAuthorizationError,
            DocumentRecoveryUnavailableError,
        }
    ),
    ProfileError: frozenset(
        {
            ProfileConflictError,
            ProfileAuthenticationError,
            ProfileValidationError,
            ProfileInfrastructureError,
            ProfileStorageError,
        }
    ),
}
_REQUIRED_VALUES: dict[tuple[type[FeatureError], str], object] = {
    (AgentSaulDocumentNotFoundError, "doc_id"): "doc-1",
    (AgentSaulDocumentNotFoundError, "user_id"): "user-1",
    (AgentSaulDocumentNotReadyError, "doc_id"): "doc-1",
    (AgentSaulDocumentNotReadyError, "status"): "received",
    (AgentSaulDocumentIngestionFailedError, "doc_id"): "doc-1",
    (AgentSaulDocumentIngestionFailedError, "status"): "failed",
    (PlanNotFoundError, "plan_id"): "plan-1",
    (PlanInfrastructureError, "operation"): "operation",
    (DunningInfrastructureError, "operation"): "operation",
    (DunningExternalServiceError, "operation"): "operation",
    (ProfileConflictError, "operation"): "change_password",
    (ProfileInfrastructureError, "operation"): "storage",
}


def _members(alias: TypeAliasType) -> tuple[type[FeatureError], ...]:
    return cast("tuple[type[FeatureError], ...]", get_args(alias.__value__))


def _error(error_type: type[FeatureError]) -> FeatureError:
    values = {
        name: _REQUIRED_VALUES[error_type, name]
        for name, field in error_type.model_fields.items()
        if field.is_required() and name != "message"
    }
    return error_type(message="test", **values)


@pytest.mark.parametrize("error_union", _ERROR_UNIONS)
def test_every_feature_union_member_has_a_renderable_kind(error_union: TypeAliasType) -> None:
    expected = _EXPECTED_MEMBERS[error_union]
    members = _members(error_union)
    assert set(members) == expected
    assert len(members) == len(expected)
    for member in members:
        error = _error(member)
        assert error.kind in ErrorKind
        assert http_status_for_kind(error.kind, retryable=error.retryable) in _ALLOWED_STATUSES


def test_domain_error_modules_do_not_render_http() -> None:
    for path in _FEATURES_ROOT.rglob("domain/errors.py"):
        source = path.read_text(encoding="utf-8")
        assert "error_to_http_status" not in source
        assert "http_status_for_kind" not in source
        assert "fastapi" not in source
