"""Compatibility wrapper for the packaged tenant migration command."""

from app.entrypoints.migrate_personal_tenants import main

if __name__ == "__main__":
    main()
