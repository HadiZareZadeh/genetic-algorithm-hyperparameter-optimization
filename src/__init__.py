"""
Genetic Algorithm - Hyperparameter Optimization

This package contains the genetic algorithm implementation for hyperparameter optimization
and dataset download utilities.
"""

import sys
import os

# Add project root (parent of src) to path for notebook imports
_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_current_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from .genetic_algorithm import GeneticAlgorithm
from .download_dataset import download_and_preprocess_dataset

__all__ = ['GeneticAlgorithm', 'download_and_preprocess_dataset']

