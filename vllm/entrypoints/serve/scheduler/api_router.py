# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from vllm.engine.protocol import EngineClient
from vllm.logger import init_logger

logger = init_logger(__name__)
router = APIRouter()


def attach_router(app: FastAPI):
    @router.get("/v1/config/scheduler")
    async def get_scheduler_config(raw_request: Request):
        engine_client: EngineClient = raw_request.app.state.engine_client
        config = await engine_client.get_scheduler_config()
        return JSONResponse(content=config)

    @router.post("/v1/config/scheduler")
    async def update_scheduler_config(raw_request: Request):
        engine_client: EngineClient = raw_request.app.state.engine_client
        try:
            params = await raw_request.json()
        except Exception:
            return JSONResponse(content={"error": "Invalid JSON"}, status_code=400)
            
        await engine_client.update_scheduler_config(params)
        return JSONResponse(content={
            "status": "success",
            "updated_params": list(params.keys())
        })

    app.include_router(router)
