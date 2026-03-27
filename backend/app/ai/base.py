"""
Abstract base class for AI provider clients.
All providers implement analyze_csv_metadata, explain_model_results, and suggest_features.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import pandas as pd


class AIClient(ABC):
    @abstractmethod
    def analyze_csv_metadata(self, df: pd.DataFrame) -> dict:
        """Return AI analysis of CSV schema. Must never send full rows."""
        ...

    @abstractmethod
    def explain_model_results(
        self,
        leaderboard: List[dict],
        results: List[dict],
        dataset_summary: Optional[dict] = None,
    ) -> dict:
        """Return plain-English explanation of training results."""
        ...

    @abstractmethod
    def suggest_features(
        self,
        business_type: str,
        prediction_goal: str,
        current_fields: List[str],
        description: str = "",
    ) -> dict:
        """Suggest additional data fields to collect based on business context."""
        ...
