"""Documents bounded context.

Import from explicit modules (``app.features.documents.adapters.inbound.http.router``,
``app.features.documents.adapters.inbound.http.dependencies``,
``app.features.documents.adapters.inbound.http.dto``,
``app.features.documents.domain.errors``, ``app.features.documents.domain.constants``,
``app.features.documents.application.commands.upload_document``,
``app.features.documents.application.queries.documents``,
``app.features.documents.application.evidence.service``, ``app.features.documents.application.tools.*``,
``app.features.documents.application.ingestion.*``, ``app.features.documents.application.retrieval.*``,
``app.features.documents.adapters.outbound.postgres.document_repository``)
rather than from this package root: root re-exports pull the HTTP stack and
LangChain into every importer.
"""
