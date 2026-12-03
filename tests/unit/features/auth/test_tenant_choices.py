from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from returns.result import Failure, Success
from starlette.responses import Response

from app.features.auth.adapters.inbound.http.router import list_tenant_choices
from app.features.auth.adapters.outbound.postgres.tenancy_repository import (
    TenantMembershipService,
)
from app.features.auth.domain.errors import AuthAuthorizationError

if TYPE_CHECKING:
    from collections.abc import Sequence


class _Rows:
    def __init__(self, rows: Sequence[tuple[str, str, list[str]]] = ()) -> None:
        self._rows = rows

    def all(self) -> list[tuple[str, str, list[str]]]:
        return list(self._rows)


class _MembershipRows:
    def __init__(self, tenant_ids: Sequence[str]) -> None:
        self._tenant_ids = tenant_ids

    def all(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(tenant_id=value) for value in self._tenant_ids]


class _Session:
    def __init__(
        self,
        choices: Sequence[tuple[str, str, list[str]]] = (),
        member_tenant_ids: Sequence[str] = (),
    ) -> None:
        self.choices = choices
        self.member_tenant_ids = member_tenant_ids

    async def execute(self, _statement: object) -> _Rows:
        return _Rows(self.choices)

    async def scalars(self, _statement: object) -> _MembershipRows:
        return _MembershipRows(self.member_tenant_ids)

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None


class _SessionFactory:
    def __init__(self, session: _Session) -> None:
        self._session = session

    def __call__(self) -> _Session:
        return self._session


@pytest.mark.parametrize(
    ("choices", "expected"),
    [
        ([], ()),
        (
            [("tenant-a", "Personal workspace", ["analyst"])],
            (("tenant-a", "Personal workspace", False),),
        ),
        (
            [
                ("tenant-a", "Personal workspace", ["analyst"]),
                ("tenant-b", "Review team", ["corpus_admin"]),
            ],
            (("tenant-a", "Personal workspace", False), ("tenant-b", "Review team", True)),
        ),
    ],
    ids=["empty", "single-membership", "multiple-memberships"],
)
async def test_tenant_choices_follow_sql_membership_rows(
    choices: Sequence[tuple[str, str, list[str]]], expected: tuple[tuple[str, str, bool], ...]
) -> None:
    service = TenantMembershipService(_SessionFactory(_Session(choices=choices)))  # type: ignore[arg-type]

    result = await service.list_tenant_choices_for_user(user_id="principal-a")

    assert isinstance(result, Success)
    assert result.unwrap() == expected


async def test_tenant_selector_rejects_a_foreign_membership() -> None:
    service = TenantMembershipService(
        _SessionFactory(_Session(member_tenant_ids=["tenant-a"]))  # type: ignore[arg-type]
    )

    result = await service.resolve_tenant(user_id="principal-a", requested_tenant_id="tenant-b")

    assert isinstance(result, Failure)
    assert isinstance(result.failure(), AuthAuthorizationError)


async def test_choice_endpoint_uses_only_the_authenticated_principal() -> None:
    class Service:
        user_id: str | None = None

        async def list_tenant_choices_for_user(
            self, *, user_id: str
        ) -> Success[tuple[tuple[str, str, bool], ...]]:
            self.user_id = user_id
            return Success((("tenant-a", "Personal workspace", True),))

    service = Service()
    account = SimpleNamespace(id="principal-from-auth")

    response = await list_tenant_choices(account, service, Response())  # type: ignore[arg-type]

    assert service.user_id == account.id
    assert response.status_code == 200
    assert response.data == {
        "tenants": [
            {"tenantId": "tenant-a", "displayName": "Personal workspace", "canManageCorpus": True}
        ]
    }
