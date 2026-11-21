"""Every feature error union is exhaustive and transport-neutral."""

from pathlib import Path
from typing import TypeAliasType, cast, get_args

import pytest

from app.features.agent_saul.domain.errors import AgentSaulError
from app.features.auth.domain.errors import AuthError
from app.features.billing.dunning.exceptions import DunningError
from app.features.billing.plans.exceptions import PlanError
from app.features.billing.subscriptions.exceptions import SubscriptionError
from app.features.crawler.domain.errors import CrawlerError
from app.features.documents.domain.errors import DocumentError
from app.features.profile.domain.errors import ProfileError
from app.kernel.errors import ErrorKind, FeatureError
from app.shared.result.render import http_status_for_kind

_FEATURES_ROOT = Path(__file__).parents[2] / "src/app/features"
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


def _members(alias: TypeAliasType) -> tuple[type[FeatureError], ...]:
    return cast("tuple[type[FeatureError], ...]", get_args(alias.__value__))


def _error(error_type: type[FeatureError]) -> FeatureError:
    fields = {
        name: "test"
        for name, field in error_type.model_fields.items()
        if field.is_required() and name != "message"
    }
    return error_type(message="test", **fields)


@pytest.mark.parametrize("error_union", _ERROR_UNIONS)
def test_every_feature_union_member_has_a_renderable_kind(error_union: TypeAliasType) -> None:
    members = _members(error_union)
    assert members
    for member in members:
        error = _error(member)
        assert error.kind in ErrorKind
        assert http_status_for_kind(error.kind, retryable=error.retryable) in _ALLOWED_STATUSES


def test_domain_error_modules_do_not_render_http() -> None:
    for path in _FEATURES_ROOT.rglob("domain/errors.py"):
        source = path.read_text()
        assert "error_to_http_status" not in source
        assert "http_status_for_kind" not in source
        assert "fastapi" not in source
