"""FastAPI application entrypoint with TraceID middleware and lifespan warm-up."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from omnirec.api import agent, feedback, ops, serve
from omnirec.app_state import AppRuntime, create_runtime
from omnirec.infra.telemetry import TRACE_ID_CTX, configure_logging


def create_app(data_dir: Path | None = None, config_path: str | Path | None = None) -> FastAPI:
    configure_logging()
    runtime: AppRuntime = create_runtime(config_path=config_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = runtime
        await runtime.startup(data_dir=data_dir)
        yield
        await runtime.shutdown()

    app = FastAPI(
        title=runtime.settings.app.name,
        version=runtime.settings.app.version,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def trace_id_middleware(request: Request, call_next):
        tid = request.headers.get("X-Trace-Id") or uuid4().hex[:16]
        token = TRACE_ID_CTX.set(tid)
        try:
            response = await call_next(request)
            response.headers["X-Trace-Id"] = tid
            return response
        finally:
            TRACE_ID_CTX.reset(token)

    app.include_router(ops.router)
    app.include_router(serve.router)
    app.include_router(agent.router)
    app.include_router(feedback.router)
    return app


app = create_app()
