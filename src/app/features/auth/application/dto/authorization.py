"""Transport-neutral authorization context DTO."""

from pydantic import SkipValidation

from app.features.auth.application.dto.authentication import AuthAccount
from app.features.auth.application.dto.token_claims import TokenClaims
from app.features.auth.domain.tenancy import LegalRole
from app.kernel.models import StrictModel


class AuthorizationContext(StrictModel):
    """Live authorization state paired with the authenticated token.

    ``TokenClaims`` remains useful for identity and session correlation, but
    its role/permission fields are historical token context.  Privileged
    dependencies return this wrapper so handlers cannot accidentally treat
    those stale fields as current authority.
    """

    claims: TokenClaims
    # The account store is the validation/trust boundary. This carrier retains
    # the AuthAccount static type without re-validating the nested model on
    # every capability-context copy or rejecting structural test doubles.
    account: SkipValidation[AuthAccount]
    authoritative_tenant_id: str
    authoritative_legal_roles: tuple[LegalRole, ...]
    authoritative_self_review_allowed: bool
    authoritative_role_revision: int
    # These are capability fields, never request payload fields.  The
    # document dependency fills the tenant document allowlist from SQL; auth
    # dependencies provide the operation capability and thread binding.
    allowed_doc_ids: tuple[str, ...] = ()
    allowed_operations: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    thread_id: str = ""

    @property
    def user_id(self) -> str:
        return self.account.id

    @property
    def tenant_id(self) -> str:
        """Tenant resolved from the SQL membership authority."""
        return self.authoritative_tenant_id

    @property
    def legal_roles(self) -> tuple[LegalRole, ...]:
        return self.authoritative_legal_roles

    @property
    def self_review_allowed(self) -> bool:
        return self.authoritative_self_review_allowed

    @property
    def role_revision(self) -> int:
        return self.authoritative_role_revision

    def has_legal_role(self, *roles: LegalRole) -> bool:
        return any(role in self.legal_roles for role in roles)

    @property
    def session_id(self) -> str | None:
        return self.claims.sid

    def narrow_document_ids(self, requested: tuple[str, ...] | list[str]) -> tuple[str, ...]:
        """Intersect client filters with the server-owned document capability."""
        requested_ids = tuple(dict.fromkeys(str(value) for value in requested if str(value)))
        if not requested_ids:
            return self.allowed_doc_ids
        allowed = set(self.allowed_doc_ids)
        return tuple(document_id for document_id in requested_ids if document_id in allowed)

    def for_thread(self, thread_id: str) -> "AuthorizationContext":
        """Bind this immutable capability to a server-created thread identity."""
        if not thread_id:
            message = "thread_id must not be empty"
            raise ValueError(message)
        return self.model_copy(update={"thread_id": thread_id})
