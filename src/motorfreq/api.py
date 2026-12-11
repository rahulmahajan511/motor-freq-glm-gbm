"""FastAPI service for the motor frequency models (issues #7 and #8).

Run from the repo root: uvicorn motorfreq.api:app
Models load once at startup from MODEL_DIR (default ./models).
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from motorfreq import service

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state['models'] = service.load_models()
    yield
    state.clear()


app = FastAPI(title='Motor frequency API', version='0.2.0', lifespan=lifespan)

EXAMPLE = {'Area': 'D', 'VehBrand': 'B12', 'VehGas': 'Regular', 'Region': 'R82',
           'VehPower': 6, 'VehAge': 3, 'DrivAge': 35, 'BonusMalus': 60, 'Density': 1500}


class Policy(BaseModel):
    """One policy. Ranges follow the training data; extra fields are rejected."""
    model_config = ConfigDict(extra='forbid', json_schema_extra={'examples': [EXAMPLE]})

    Area: str
    VehBrand: str
    VehGas: str
    Region: str
    VehPower: int = Field(ge=4, le=15)
    VehAge: int = Field(ge=0, le=100)
    DrivAge: int = Field(ge=18, le=100)
    BonusMalus: int = Field(ge=50, le=230)
    Density: int = Field(ge=1, le=100_000)
    Exposure: float = Field(default=1.0, gt=0, le=1.0)


class Prediction(BaseModel):
    gbm_frequency: float
    glm_frequency: float
    expected_claims_gbm: float
    expected_claims_glm: float
    capped_fields: list[str]


class Explanation(BaseModel):
    frequency: float
    bias_log: float
    bias_frequency: float
    contributions_log: dict[str, float]
    relativities: dict[str, float]
    capped_fields: list[str]


def _unknown_level(e: service.UnknownLevelError) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={'field': e.field, 'value': e.value, 'allowed': e.allowed},
    )


@app.get('/health')
def health():
    return {'status': 'ok', 'models_loaded': 'models' in state}


@app.post('/predict', response_model=Prediction)
def predict(policy: Policy):
    """Claims per policy-year from the LightGBM and GLM models, plus expected claims
    for the given exposure. Values above the training caps are capped, as in training
    (listed in capped_fields). Unknown categories return 422."""
    try:
        return service.predict(state['models'], policy.model_dump())
    except service.UnknownLevelError as e:
        raise _unknown_level(e) from e


@app.post('/explain', response_model=Explanation)
def explain_policy(policy: Policy):
    """LightGBM TreeSHAP contributions for one policy, in log space. Relativities are
    exp(contribution) against the model's expected value, not against a base level,
    so they are not comparable with GLM base-level relativities. frequency equals
    exp(bias_log + sum of contributions). Unknown categories return 422."""
    try:
        return service.explain(state['models'], policy.model_dump())
    except service.UnknownLevelError as e:
        raise _unknown_level(e) from e
