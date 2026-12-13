import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.health import router
from app.api.intake import intake_router
from app.core.config import Settings, load_settings
from app.core.exceptions import ConfigurationError
from app.core.logging import Event, Stage, configure_logging, log_event
from app.ingestion.service import IntakeService


def create_app(settings: Settings | None = None) -> FastAPI:
    configuration = settings if settings is not None else load_settings()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # A retained runtime can be taken offline without editing its receipts or checkpoints.
        try:
            (configuration.data_dir / ".api-start-blocked").stat()
        except FileNotFoundError:
            pass
        else:
            raise ConfigurationError("API startup is blocked for this runtime.")
        logger = configure_logging(configuration.log_level)
        log_event(logger, logging.INFO, event=Event.APPLICATION_STARTED, stage=Stage.APPLICATION)
        yield

    application = FastAPI(
        title=configuration.app_name, version=configuration.api_version, lifespan=lifespan
    )
    application.include_router(router)
    application.include_router(intake_router(configuration, IntakeService(configuration)))
    return application


app = create_app()
