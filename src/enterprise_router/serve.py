"""Resident local development API with one checkpoint and serialized inference."""
from __future__ import annotations

import argparse
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .runtime import LABELS, apply_policy, load_agent, load_deployment_policy, load_questions


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    role: Literal["system", "user", "assistant"]
    content: str


class RouteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    state: list[Turn] = Field(min_length=1)


class RouteResponse(BaseModel):
    action: Literal["retrieve", "skip", "clarify", "abstain", "unsupported"]
    model_choice: Literal["retrieve", "skip", "clarify"]
    probabilities: dict[str, float]
    decision_source: str
    abstain: bool
    fallback_used: bool
    rag_dispatch_count: int
    external_rag_call_count: int


class HealthResponse(BaseModel):
    ready: bool
    device: str | None


def create_app(model: str | Path, device: str = "mps") -> FastAPI:
    """Load only local checkpoint schema/policy; callers cannot override either."""
    checkpoint = Path(model).resolve()
    inference_lock = threading.Lock()
    agent = None
    questions = None
    policy = None

    @asynccontextmanager
    async def lifespan(app):
        nonlocal agent, questions, policy
        questions = load_questions(checkpoint / "schema.json")
        policy = load_deployment_policy(checkpoint / "policy.json")
        agent = load_agent(checkpoint, device)
        try:
            yield
        finally:
            with inference_lock:
                agent = None
                questions = None
                policy = None

    app = FastAPI(title="Local enterprise router", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    def health():
        current_agent = agent
        return {"ready": current_agent is not None,
                "device": str(current_agent.device) if current_agent is not None else None}

    @app.post("/route", response_model=RouteResponse)
    def route(request: RouteRequest):
        with inference_lock:
            if agent is None:
                raise HTTPException(status_code=503, detail="Router is not ready")
            try:
                answer = agent.system_one([turn.model_dump() for turn in request.state], questions)["answers"]["rag_action"]
                scores = [answer["probabilities"][label] for label in LABELS]
                action = apply_policy(scores, policy, answer["choice"])
                return {"action": action,
                        "model_choice": answer["choice"],
                        "probabilities": answer["probabilities"],
                        "decision_source": "confidence_policy_v3" if policy.get("version") == 3 else "legacy_skip_policy",
                        "abstain": action == "abstain",
                        "fallback_used": (action != answer["choice"] and policy.get("version") != 3),
                        "rag_dispatch_count": 0,
                        "external_rag_call_count": 0}
            except Exception as exc:
                raise HTTPException(status_code=500, detail="Routing failed") from exc

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local exported checkpoint directory")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--port", default=18082, type=int)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be within 1..65535")
    import uvicorn
    uvicorn.run(create_app(args.model, args.device), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
