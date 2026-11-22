"""Email dispatch via Resend API — sync client for Celery worker context.

Uses httpx sync client because Celery workers run on a standard thread pool,
not an asyncio event loop. Wrapping async in asyncio.run() inside a worker
creates a new event loop per task invocation — expensive and error-prone.
Sync httpx is the right tool here.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar

import httpx
from pydantic import BaseModel, ConfigDict, Field
from returns.result import Failure, Result, Success

from app.platform.config import get_settings
from app.kernel.errors import ErrorKind, FeatureError
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from httpx._models import Response

settings = get_settings()


class MailerCode(StrEnum):
    DELIVERY_FAILED = "MAILER_DELIVERY_FAILED"
    UNREACHABLE = "MAILER_UNREACHABLE"


class MailerDeliveryError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.EXTERNAL_SERVICE
    code: ClassVar[MailerCode] = MailerCode.DELIVERY_FAILED


class MailerUnavailableError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.EXTERNAL_SERVICE
    code: ClassVar[MailerCode] = MailerCode.UNREACHABLE
    retryable: ClassVar[bool] = True


type MailerError = MailerDeliveryError | MailerUnavailableError
type MailerResult[T] = Result[T, MailerError]


class MailerConfig(BaseModel):
    """Resend API credentials for dispatching transactional emails."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    api_key: str = Field(default=settings.RESEND_API_KEY.get_secret_value())
    from_email: str = Field(default=settings.RESEND_FROM_EMAIL)


def config_from_settings(settings_obj: object | None = None) -> MailerConfig:
    """Build a MailerConfig from the current application settings."""
    _ = settings_obj
    return MailerConfig()


def send_template(
    config: MailerConfig,
    *,
    to: str,
    template_id: str,
    variables: dict[str, str],
) -> MailerResult[None]:
    """Send a Resend hosted template email with typed delivery failures."""
    try:
        with httpx.Client(timeout=10) as client:
            resp: Response = client.post(
                settings.RESEND_SEND_URL,
                headers={
                    "Authorization": f"Bearer {config.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "from": config.from_email,
                    "to": [to],
                    "template": template_id,
                    "variables": variables,
                },
            )
            resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        exc.add_note(f"to={to}, template_id={template_id}, operation=send_template")
        logger.bind(to=to, template_id=template_id, status_code=exc.response.status_code).exception(
            "email_send_failed"
        )
        return Failure(
            MailerDeliveryError(
                message="Email dispatch failed",
                details={
                    "status_code": exc.response.status_code,
                    "notes": list(getattr(exc, "__notes__", [])),
                },
            )
        )
    except httpx.RequestError as exc:
        exc.add_note(f"to={to}, template_id={template_id}, operation=send_template")
        logger.bind(to=to, template_id=template_id).exception("email_send_request_failed")
        return Failure(
            MailerUnavailableError(
                message="Email service unreachable",
                details={"notes": list(getattr(exc, "__notes__", []))},
            )
        )
    logger.bind(to=to, template_id=template_id).debug("Email dispatched via Resend")
    return Success(None)
