"""Connect through configured PostgreSQL credentials without interpolating a DSN."""

from alembic import command
from alembic.config import Config
from sqlalchemy import URL, create_engine

from app.core.config import PROJECT_ROOT
from app.core.exceptions import ConfigurationError
from app.core.performance import enabled, instrument_database


def open_engine(settings):
    if not settings.postgres_password:
        raise ConfigurationError("PostgreSQL credentials are unavailable")
    url = URL.create(
        "postgresql+psycopg", username=settings.postgres_user,
        password=settings.postgres_password.get_secret_value(), host=settings.postgres_host,
        port=settings.postgres_port, database=settings.postgres_db,
    )
    engine = create_engine(url, pool_pre_ping=True, hide_parameters=True, connect_args={"connect_timeout": 8})
    if enabled():
        instrument_database(engine)
    return engine


def migrate(engine):
    config = Config()
    config.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    with engine.connect() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")


if __name__ == "__main__":
    from argparse import ArgumentParser

    from app.core.config import load_settings

    parser = ArgumentParser(description="Apply PostgreSQL evidence migrations.")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    settings = load_settings()
    if args.port:
        settings = settings.model_copy(update={"postgres_port": args.port})
    engine = open_engine(settings)
    try:
        migrate(engine)
    finally:
        engine.dispose()
