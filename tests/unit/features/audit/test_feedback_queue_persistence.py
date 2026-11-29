from app.features.documents.adapters.outbound.postgres.retrieval_feedback_models import (
    RetrievalFeedbackQueue,
    RetrievalFeedbackTerminalReview,
)


def test_feedback_projection_has_tenant_order_and_unique_capture_identity() -> None:
    queue = RetrievalFeedbackQueue.__table__

    assert "uq_feedback_capture_idempotency" in {
        constraint.name for constraint in queue.constraints
    }
    order_index = next(
        index for index in queue.indexes if index.name == "ix_retrieval_feedback_queue_order"
    )
    assert [column.name for column in order_index.columns] == [
        "tenant_id",
        "captured_at",
        "signal_id",
    ]
    assert RetrievalFeedbackTerminalReview.__table__.primary_key.columns.keys() == ["signal_id"]
