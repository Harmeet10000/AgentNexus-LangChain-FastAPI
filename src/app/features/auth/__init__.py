"""Authentication bounded context.

Import from explicit modules (``app.features.auth.api.http.router``,
``app.features.auth.api.http.dependencies``, ``app.features.auth.application.service``,
``app.features.auth.adapters.persistence.mongodb.account_repository``,
``app.features.auth.domain.entities.user``, ``app.features.auth.domain.enums``,
``app.features.auth.api.http.dto``, ``app.features.auth.application.oauth``,
``app.features.auth.adapters.security.tokens``,
``app.features.auth.adapters.security.passwords``) rather than from
this package root: root re-exports pull the HTTP stack into every importer.
"""
