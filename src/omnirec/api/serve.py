from __future__ import annotations

from fastapi import APIRouter, Request

from omnirec.schemas.models import ServeRequest, ServeResponse

router = APIRouter(prefix="/v1/recsys", tags=["Fast-Lane RecSys & Ads"])


@router.post("/serve", response_model=ServeResponse)
async def serve_recommendations(req: ServeRequest, request: Request) -> ServeResponse:
    runtime = request.app.state.runtime
    return await runtime.mixer.serve(req, endpoint="/v1/recsys/serve")
