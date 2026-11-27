# transactional-outbox Specification

## Purpose
TBD - created by archiving change celery-outbox-idempotency. Update Purpose after archive.
## Requirements
### Requirement: Outbox Table Schema
The persistence schema MUST provide durable outbox and dead-letter tables.

#### Scenario: Table exists
- **WHEN** migration runs
- **THEN** `outbox_events` and `dead_letter_events` tables exist

### Requirement: Outbox Helper
The outbox helper MUST stage the event in the caller's transaction and notify the relay.

#### Scenario: Helper inserts row
- **WHEN** `with_outbox()` is called
- **THEN** an outbox row is inserted and `pg_notify` fires

### Requirement: Relay Process
The relay MUST publish staged events and move exhausted deliveries to the dead-letter store.

#### Scenario: Notification processed
- **WHEN** a notification arrives
- **THEN** the relay publishes the event or dead-letters after 5 failures

### Requirement: Relay Lifecycle
The application MUST start and drain the relay within its managed lifecycle.

#### Scenario: Lifecycle managed
- **WHEN** the app starts
- **THEN** the relay starts after deps are ready and drains on shutdown

### Requirement: Dead Letter
The relay MUST retain events that exhaust their delivery attempts.

#### Scenario: Dead letter
- **WHEN** publish fails 5 times
- **THEN** the event is moved to `dead_letter_events`

### Requirement: Migration
The database migration MUST create the outbox schema idempotently.

#### Scenario: Migration runs
- **WHEN** alembic upgrade is run
- **THEN** both tables are created idempotently

