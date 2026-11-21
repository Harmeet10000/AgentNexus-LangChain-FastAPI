"""Authentication bounded context.

Import from explicit modules (``app.features.auth.adapters.inbound.http.router``,
``app.features.auth.adapters.inbound.http.dependencies``, ``app.features.auth.application.service``,
``app.features.auth.adapters.outbound.mongodb.account_repository``,
``app.features.auth.domain.entities.user``, ``app.features.auth.domain.enums``,
``app.features.auth.adapters.inbound.http.dto``, ``app.features.auth.application.oauth``,
``app.features.auth.adapters.outbound.security.tokens``,
``app.features.auth.adapters.outbound.security.passwords``) rather than from
this package root: root re-exports pull the HTTP stack into every importer.
"""
