"""Thin web layer over the game rules. Serves the API and the static front end."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import game

app = FastAPI(title="ModelLab")
STATUS = {"invalid_config": 422, "insufficient_credits": 402, "locked": 409, "not_found": 404, "run_failed": 500}


@app.exception_handler(game.GameError)
async def game_error(_, exc: game.GameError):
    return JSONResponse({"error": exc.code, "message": exc.message}, status_code=STATUS.get(exc.code, 400))


class NewCampaign(BaseModel):
    scenario: str
    seed: int = 0


class ConfigBody(BaseModel):
    config: dict


class SubmitBody(BaseModel):
    experiment_id: int


@app.get("/api/scenarios")
def scenarios():
    return game.list_scenarios()


@app.post("/api/campaigns")
def create(body: NewCampaign):
    return game.new_campaign(body.scenario, body.seed)


@app.get("/api/campaigns/{cid}")
def read(cid: int):
    return game.get_campaign(cid)


@app.post("/api/campaigns/{cid}/preflight")
def preflight(cid: int, body: ConfigBody):
    return game.preflight(cid, body.config)


@app.post("/api/campaigns/{cid}/experiments")
def run(cid: int, body: ConfigBody):
    return game.run_experiment(cid, body.config)


@app.post("/api/campaigns/{cid}/submit")
def submit(cid: int, body: SubmitBody):
    return game.submit(cid, body.experiment_id)


WEB = Path(__file__).resolve().parents[2] / "web"
if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
