from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.agent.checkpointer import CheckpointError
from app.api.workflows import router
from app.core.exceptions import MegagonError
from app.core.logger import configure_logging


configure_logging()
app = FastAPI(title="Megagon AI Backend", version="0.1.0")
app.include_router(router, prefix="/api/v1")


@app.exception_handler(MegagonError)
async def application_error(request: Request, exc: MegagonError):
    status = 503 if isinstance(exc, CheckpointError) else 422
    return JSONResponse(status_code=status, content={"code": exc.code, "detail": str(exc)})


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
