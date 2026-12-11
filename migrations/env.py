from alembic import context

from app.core.config import load_settings
from app.storage.postgres import open_engine
from app.storage.schema_v1 import metadata
from app.storage.schema_v2 import metadata as planning_metadata
from app.storage.schema_v3 import metadata as verdict_metadata


def migrate():
    supplied = context.config.attributes.get("connection")
    if supplied is not None:
        context.configure(connection=supplied, target_metadata=[metadata, planning_metadata, verdict_metadata])
        with context.begin_transaction():
            context.run_migrations()
        return
    engine = open_engine(load_settings())
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=[metadata, planning_metadata, verdict_metadata])
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


migrate()
