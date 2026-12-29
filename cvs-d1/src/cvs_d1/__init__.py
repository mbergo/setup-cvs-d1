"""cvs-d1: an open decisions model (cvs-d1-4b) with Jev's API.

The SDK is importable without torch: `from cvs_d1 import CvsD1, Noul, Choice, Score, Multi`. Serving, training and
evaluation live in cvs_d1.engine, cvs_d1.server, cvs_d1.training and cvs_d1.evaluation (extras: serve, train).
"""

from importlib.metadata import version as _version

from .client import (
    APIConnectionError,
    APIError,
    AsyncCvsD1,
    AuthenticationError,
    CvsD1,
    CvsD1Error,
    InvalidRequestError,
    NotFoundError,
    OverloadedError,
    RateLimitError,
)
from .types import Choice, DecisionRequest, DecisionResponse, FileObject, FineTuningJob, JobEvent, Multi, Noul, Score, TrainingRow

__version__ = _version("cvs-d1")  # one source: pyproject.toml
__all__ = [
    "APIConnectionError",
    "APIError",
    "AsyncCvsD1",
    "AuthenticationError",
    "Choice",
    "CvsD1",
    "CvsD1Error",
    "DecisionRequest",
    "DecisionResponse",
    "FileObject",
    "FineTuningJob",
    "InvalidRequestError",
    "JobEvent",
    "Multi",
    "NotFoundError",
    "Noul",
    "OverloadedError",
    "RateLimitError",
    "Score",
    "TrainingRow",
]
