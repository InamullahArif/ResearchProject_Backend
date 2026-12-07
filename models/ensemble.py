"""
Builds the ensemble model used in train.py (LR + Random Forest + XGBoost).

CFG.ENSEMBLE_MODE in config.py controls what is built:
  "voting"   - averages the three models' fraud probabilities (soft voting)
  "stacking" - a logistic regression learns how to combine the three models
  "none"     - no ensemble (returns None, and train.py skips it)
"""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression

from config import CFG


def build_ensemble_from_config(lr_model: Any, rf_model: Any, xgb_model: Any) -> Any | None:
    mode = str(getattr(CFG, "ENSEMBLE_MODE", "voting")).lower()
    estimators = [("lr", lr_model), ("rf", rf_model), ("xgb", xgb_model)]

    if mode == "voting":
        return VotingClassifier(estimators=estimators, voting="soft")
    if mode == "stacking":
        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=1000),
            stack_method="predict_proba",
            cv=3,
        )
    return None
