"""Small Result combinators for seams that cross async boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING

from returns.result import Failure

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from returns.result import Result


async def async_bind[T, E, U](
    result: Result[T, E],
    operation: Callable[[T], Awaitable[Result[U, E]]],
) -> Result[U, E]:
    """Chain an async fallible operation onto an already-resolved Result.

    ``returns.Result.bind`` cannot await, so use this at adapter and router
    seams where the next step is a coroutine. Failures are propagated without
    invoking the operation.
    """
    if isinstance(result, Failure):
        return Failure(result.failure())
    return await operation(result.unwrap())


def match_result[T, E, R](
    result: Result[T, E],
    *,
    on_success: Callable[[T], R],
    on_failure: Callable[[E], R],
) -> R:
    """Collapse a Result to one return type with a single failure exit.

    Terminal only: call it at the boundary that renders a response or returns
    a value, not inside a chain. Use ``map``/``bind``/``alt`` for chaining.
    """
    if isinstance(result, Failure):
        return on_failure(result.failure())
    return on_success(result.unwrap())
