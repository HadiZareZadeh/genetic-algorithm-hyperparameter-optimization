# Hyperparameter Optimization Using Genetic Algorithms

## Project Description

This project implements a Genetic Algorithm from scratch to optimize machine learning hyperparameters. We compare GA-based optimization with traditional Grid Search on the UCI Adult Income dataset. Genetic algorithms provide an evolutionary approach to hyperparameter optimization that can be more efficient than exhaustive search methods.

**Why This Project Matters**:
- **Optimization Efficiency**: Genetic algorithms can find good hyperparameters faster than grid search in large search spaces
- **Evolutionary Computing**: Introduces concepts from evolutionary algorithms and their applications to ML
- **Practical Optimization**: Hyperparameter tuning is a critical step in every ML project
- **Algorithm Understanding**: Building GA from scratch provides deep understanding of evolutionary optimization
- **Real-world Application**: Demonstrates how to apply optimization algorithms to practical ML problems

**Key Research Questions**:
- How do genetic algorithms compare to grid search in terms of efficiency and results?
- What hyperparameters are most important for model performance?
- How does the search strategy affect the optimization process?
- Can evolutionary algorithms find better hyperparameters than exhaustive search?
- What are the computational trade-offs between different optimization methods?

## Dataset Description

**Dataset Name**: UCI Adult Income Dataset (also known as Census Income Dataset)

**Source**: UCI Machine Learning Repository (https://archive.ics.uci.edu/ml/datasets/adult)

**Dataset Details**:
- **Number of samples**: ~32,561 (after removing missing values)
- **Number of features**: 14 features
  - **Numerical features (6)**: age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week
  - **Categorical features (8)**: workclass, education, marital-status, occupation, relationship, race, sex, native-country
- **Target variable**: income (binary classification)
  - <=50K: Low income
  - >50K: High income
- **Task**: Binary classification (predicting income level)
- **Missing values**: Some features contain '?' which are treated as missing and removed during preprocessing

**Why This Dataset**:
- **Consistency**: Reusing the Adult Income dataset for consistency across related projects
- **Real classification problem**: Demonstrates hyperparameter optimization on a real-world binary classification task
- **Moderate complexity**: Provides a good balance between simplicity and challenge for optimization algorithms
- **Well-known benchmark**: Standard dataset allows for meaningful comparisons with other optimization methods
- **Feature diversity**: Mix of numerical and categorical features tests optimization across different feature types

**Data Loading**:
The dataset is loaded and preprocessed using the `download_dataset.py` script in the `src/` directory:
```python
from src.download_dataset import download_and_preprocess_dataset
data = download_and_preprocess_dataset()
X, y = data['X'], data['y']
```

**IMPORTANT**: No synthetic or hard-coded data is used in this project. All experiments use the real UCI Adult Income dataset loaded directly from the UCI repository via the `download_dataset.py` script.

## Project Structure

```
project4_genetic_algorithm/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_genetic_algorithm_implementation.ipynb
│   ├── 02_hyperparameter_optimization.ipynb
│   └── 03_comparison_grid_search.ipynb
└── src/
    └── genetic_algorithm.py
```

## Key Implementations

1. **Genetic Algorithm Components**:
   - Chromosome representation (hyperparameters)
   - Fitness function (model performance)
   - Selection, crossover, mutation operators
   - Evolution loop

2. **Hyperparameter Space**:
   - Learning rate, regularization, tree depth, etc.
   - Continuous and discrete parameters

3. **Comparison**: GA vs Grid Search

## Learning Objectives

1. Understand evolutionary algorithms
2. Implement GA from scratch
3. Apply GA to hyperparameter optimization
4. Compare with traditional search methods
5. Visualize evolution process

