"""
Spatio-temporal human behavior modeling with Gaussian Processes.

Supplementary code for "Spatio-Temporal Human Behavior Modeling for
Opportunistic Health Interventions with Mobile Robots".
"""
from .dataHandling import (
    featurizeData,
    loadTrajectories,
    saveTrajectories,
)
from .gpTrainerPredictor import GPTrainerPredictor
from .models import ExactGPModel

__all__ = [
    "GPTrainerPredictor",
    "ExactGPModel",
    "featurizeData",
    "loadTrajectories",
    "saveTrajectories",
]
