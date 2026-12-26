"""FastAPI app for two-stage delivery delay risk scoring."""

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException

from app.schemas import (
    OrderStage1,
    OrderStage2,
    check_against_limits,
    order_to_features,
)
from src.config import API_NOTE
from src.scoring import load_scorer

logger = logging.getLogger("api")

_MISSING_HINT = (
    "Scorer is not loaded. Expected files: models/stage1_calibrated.joblib, "
    "models/stage2_calibrated.joblib, models/thresholds.json and "
    "models/limits.json. Rebuild them with the Phase 3/4 training, "
    "calibration and limits scripts."
)


def _load_limits_bundle():
    """Return ``(limits, city_centroids, state_centroids)``."""
    from src.geo import load_lookups
    from src.limits import load_limits

    return load_limits(), *load_lookups()


def create_app(scorer_loader=None, limits_loader=None):
    """Build the FastAPI app; loaders are injectable for tests."""
    scorer_fn = scorer_loader or load_scorer
    limits_fn = limits_loader or _load_limits_bundle

    @asynccontextmanager
    async def lifespan(app):
        app.state.scorer = None
        app.state.limits = None
        app.state.city_centroids = None
        app.state.state_centroids = None
        app.state.ready = False
        try:
            app.state.scorer = scorer_fn()
            (
                app.state.limits,
                app.state.city_centroids,
                app.state.state_centroids,
            ) = limits_fn()
            app.state.ready = True
        except FileNotFoundError as exc:
            logger.error("required model/limits file missing: %s", exc)
        except Exception:
            logger.exception("scorer failed to load")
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
        if not getattr(app.state, "ready", False):
            raise HTTPException(status_code=503, detail=_MISSING_HINT)
        return app.state.scorer

    app.get_scorer = get_scorer

    @app.get("/meta")
    def meta(scorer=Depends(get_scorer)):
        limits = app.state.limits or {}
        allowed = limits.get("allowed", {})
        state_cities = limits.get("state_cities", {})
        states = sorted(
            set(allowed.get("seller_state", []))
            | set(allowed.get("customer_state", []))
        )
        thresholds = getattr(scorer, "thresholds", None)
        if not thresholds:
            raise HTTPException(status_code=503, detail=_MISSING_HINT)
        cutoffs = {
            str(stage): {
                "medium": float(vals[0]),
                "high": float(vals[1]),
            }
            for stage, vals in thresholds.items()
        }
        return {
            "states": states,
            "cities_by_state": state_cities,
            "categories": list(allowed.get("category", [])),
            "payment_types": list(allowed.get("payment_type", [])),
            "ranges": dict(limits.get("ranges", {})),
            "cutoffs": cutoffs,
            "note": API_NOTE,
        }

    def _predict(order, stage, scorer):
        problems = check_against_limits(order, app.state.limits)
        if problems:
            raise HTTPException(status_code=422, detail=problems)
        features = order_to_features(
            order, app.state.city_centroids, app.state.state_centroids
        )
        result = scorer.score(features, stage)
        return {
            "probability": round(float(result["probability"]), 4),
            "risk": result["risk"],
            "reasons": result["reasons"],
            "stage": stage,
            "note": API_NOTE,
        }

    @app.post("/predict")
    def predict(order: OrderStage1, scorer=Depends(get_scorer)):
        return _predict(order, 1, scorer)

    @app.post("/predict/stage2")
    def predict_stage2(order: OrderStage2, scorer=Depends(get_scorer)):
        return _predict(order, 2, scorer)

    return app


app = create_app()
