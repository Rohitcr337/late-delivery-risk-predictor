"""FastAPI app for two-stage delivery delay risk scoring."""

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException

from src.scoring import load_scorer

logger = logging.getLogger("api")

_MISSING_HINT = (
    "Scorer is not loaded. Expected files: models/stage1_calibrated.joblib, "
    "models/stage2_calibrated.joblib and models/thresholds.json. Rebuild them "
    "with the Phase 3/4 training and calibration scripts."
)


def create_app(scorer_loader=None):
    """Build the FastAPI app; ``scorer_loader`` is injectable for tests."""
    loader = scorer_loader or load_scorer

    @asynccontextmanager
    async def lifespan(app):
        try:
            app.state.scorer = loader()
            app.state.ready = True
        except FileNotFoundError as exc:
            logger.error("scorer files missing: %s", exc)
            app.state.scorer = None
            app.state.ready = False
        except Exception:
            logger.exception("scorer failed to load")
            app.state.scorer = None
            app.state.ready = False
        yield

    app = FastAPI(
        title="Two-Stage Delivery Delay Risk Scoring System", lifespan=lifespan
    )

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "ready": bool(getattr(app.state, "ready", False)),
            "stages": [1, 2],
        }

    def get_scorer():
        scorer = getattr(app.state, "scorer", None)
        if scorer is None:
            raise HTTPException(status_code=503, detail=_MISSING_HINT)
        return scorer

    app.get_scorer = get_scorer
    return app


app = create_app()
