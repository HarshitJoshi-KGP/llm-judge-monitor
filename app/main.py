from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import httpx
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import get_settings
from app.api.routes import router
from app.db.session import engine, Base
from app.judges.base import JudgeError

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="LLM Judge Evaluation & Monitoring Framework",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(JudgeError)
async def judge_error_handler(_: Request, exc: JudgeError):
    return JSONResponse(status_code=502, content={"detail": f"Judge failed: {exc}"})


@app.exception_handler(httpx.HTTPError)
async def upstream_error_handler(_: Request, exc: httpx.HTTPError):
    return JSONResponse(status_code=502, content={"detail": f"Judge provider error: {exc}"})


app.include_router(router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "dashboard": "streamlit run dashboard/app.py",
    }
