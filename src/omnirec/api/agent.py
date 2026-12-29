from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from omnirec.schemas.models import AgentShopRequest, AgentShopResponse

router = APIRouter(prefix="/v1/agent", tags=["Slow-Lane Shopping Agent"])


@router.post("/shop", response_model=AgentShopResponse)
async def agent_shop(req: AgentShopRequest, request: Request) -> AgentShopResponse:
    runtime = request.app.state.runtime
    return await runtime.agent.shop(req)


@router.post("/shop/stream")
async def agent_shop_stream(req: AgentShopRequest, request: Request) -> StreamingResponse:
    runtime = request.app.state.runtime
    return StreamingResponse(
        runtime.agent.stream_shop(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
