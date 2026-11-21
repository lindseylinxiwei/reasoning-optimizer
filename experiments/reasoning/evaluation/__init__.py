"""Evaluation package.

Provides dataset-specific scorers and utility helpers.
"""

from pathlib import Path
from typing import Callable, Dict

# Mapping of dataset name -> scorer callable (results_file, ground_truth_path) -> metrics dict
_SCORERS: Dict[str, Callable[[str, str], dict]] = {}


def register_scorer(dataset: str, fn: Callable[[str, str], dict]):
    """Register a scorer for a dataset so evaluation CLI can discover it."""
    _SCORERS[dataset.lower()] = fn


def get_scorer(dataset: str) -> Callable[[str, str], dict]:
    dataset = dataset.lower()
    if dataset not in _SCORERS:
        raise ValueError(f"No scorer registered for dataset '{dataset}'.")
    return _SCORERS[dataset]


# ---------------------------------------------------------------------------
# Register built-in dataset scorers
# ---------------------------------------------------------------------------

from .cuad import evaluate_results as _cuad_evaluate


def _cuad_scorer(results_file: str, ground_truth: str):
    # method_name is informational only
    original_json_path = "experiments/reasoning/data/train/cuad.json"
    return _cuad_evaluate("docetl", results_file, ground_truth, original_json_path)


register_scorer("cuad", _cuad_scorer)


from .sustainability_assurance import evaluate_results as _sustainability_assurance_evaluate


def _sustainability_assurance_scorer(results_file: str, ground_truth: str):
    """Score against the assurance train reference; other splits have no labels."""
    return _sustainability_assurance_evaluate(
        "docetl", results_file, ground_truth_file=ground_truth
    )


register_scorer("sustainability_assurance", _sustainability_assurance_scorer)


from .sustainability_emissions_inventory import evaluate_results as _emissions_evaluate


def _emissions_scorer(results_file: str, ground_truth: str):
    return _emissions_evaluate("docetl", results_file, ground_truth_file=ground_truth)


register_scorer("sustainability_emissions_inventory", _emissions_scorer)


from .sustainability_environmental_target_deadlines import evaluate_results as _target_deadlines_evaluate


def _target_deadlines_scorer(results_file: str, ground_truth: str):
    return _target_deadlines_evaluate("docetl", results_file, ground_truth_file=ground_truth)


register_scorer("sustainability_environmental_target_deadlines", _target_deadlines_scorer)
