"""Transport-level status rendering — domain errors carry only ErrorKind."""

from app.kernel.errors import ErrorKind
from app.platform.http.result.render import STATUS_BY_KIND, http_status_for_kind


def test_status_by_kind_covers_seven():
    assert set(STATUS_BY_KIND.keys()) == set(ErrorKind)
    assert len(STATUS_BY_KIND) == 7


def test_authentication_maps_to_401():
    assert STATUS_BY_KIND[ErrorKind.AUTHENTICATION] == 401
    assert http_status_for_kind(ErrorKind.AUTHENTICATION) == 401


def test_authorization_maps_to_403():
    assert STATUS_BY_KIND[ErrorKind.AUTHORIZATION] == 403
    assert http_status_for_kind(ErrorKind.AUTHORIZATION) == 403


def test_infrastructure_retryable_logic():
    assert http_status_for_kind(ErrorKind.INFRASTRUCTURE, retryable=False) == 500
    assert http_status_for_kind(ErrorKind.INFRASTRUCTURE, retryable=True) == 503
    # Base mapping for infrastructure is 500 (dead)
    assert STATUS_BY_KIND[ErrorKind.INFRASTRUCTURE] == 500


def test_other_kinds():
    assert http_status_for_kind(ErrorKind.VALIDATION) == 422
    assert http_status_for_kind(ErrorKind.NOT_FOUND) == 404
    assert http_status_for_kind(ErrorKind.CONFLICT) == 409
    assert http_status_for_kind(ErrorKind.EXTERNAL_SERVICE) == 502


def test_http_status_for_kind_covers_every_domain_kind() -> None:
    statuses = {
        http_status_for_kind(kind, retryable=retryable)
        for kind in ErrorKind
        for retryable in (False, True)
    }
    assert statuses == {401, 403, 404, 409, 422, 500, 502, 503}
