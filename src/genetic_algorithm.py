"""
Genetic Algorithm Implementation for Hyperparameter Optimization

This module implements a genetic algorithm from scratch to optimize
machine learning hyperparameters.
"""

import numpy as np
from typing import List, Dict, Callable, Tuple
import random


class GeneticAlgorithm:
    """
    Genetic Algorithm for hyperparameter optimization.
    
    The algorithm evolves a population of hyperparameter configurations
    (chromosomes) to maximize model performance (fitness).
    """
    
    def __init__(
        self,
        param_space: Dict,
        fitness_function: Callable,
        population_size: int = 50,
        n_generations: int = 20,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        elitism: bool = True,
        random_state: int = 42,
        verbose: bool = True
    ):
        """
        Initialize Genetic Algorithm.
        
        Parameters:
        -----------
        param_space : Dict
            Dictionary defining hyperparameter search space
            Example: {'learning_rate': (0.001, 0.1, 'log'),
                     'max_depth': (3, 10, 'int')}
        fitness_function : Callable
            Function that takes hyperparameters and returns fitness score
        population_size : int
            Number of individuals in population
        n_generations : int
            Number of generations to evolve
        crossover_rate : float
            Probability of crossover
        mutation_rate : float
            Probability of mutation
        elitism : bool
            Keep best individuals across generations
        random_state : int
            Random seed
        verbose : bool
            Print progress during evolution
        """
        self.param_space = param_space
        self.fitness_function = fitness_function
        self.population_size = population_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism = elitism
        self.random_state = random_state
        self.verbose = verbose
        
        np.random.seed(random_state)
        random.seed(random_state)
        
        # History tracking
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.best_individual = None
        self.best_fitness = -np.inf
    
    def _create_individual(self) -> Dict:
        """Create a random individual (hyperparameter configuration)."""
        individual = {}
        for param_name, param_info in self.param_space.items():
            if isinstance(param_info, tuple):
                if len(param_info) == 3 and param_info[2] == 'log':
                    # Log scale
                    min_val, max_val = param_info[0], param_info[1]
                    individual[param_name] = np.exp(
                        np.random.uniform(np.log(min_val), np.log(max_val))
                    )
                elif len(param_info) == 3 and param_info[2] == 'int':
                    # Integer
                    min_val, max_val = int(param_info[0]), int(param_info[1])
                    individual[param_name] = np.random.randint(min_val, max_val + 1)
                else:
                    # Continuous
                    min_val, max_val = param_info[0], param_info[1]
                    individual[param_name] = np.random.uniform(min_val, max_val)
            elif isinstance(param_info, list):
                # Categorical
                individual[param_name] = random.choice(param_info)
        return individual
    
    def _initialize_population(self) -> List[Dict]:
        """Initialize random population."""
        return [self._create_individual() for _ in range(self.population_size)]
    
    def _evaluate_population(self, population: List[Dict]) -> List[float]:
        """Evaluate fitness for entire population."""
        fitness_scores = []
        for individual in population:
            fitness = self.fitness_function(individual)
            fitness_scores.append(fitness)
        return fitness_scores
    
    def _select_parents(self, population: List[Dict], fitness_scores: List[float]) -> Tuple[Dict, Dict]:
        """Select two parents using tournament selection."""
        tournament_size = 3
        indices = np.random.choice(len(population), tournament_size, replace=False)
        tournament_fitness = [fitness_scores[i] for i in indices]
        winner_idx = indices[np.argmax(tournament_fitness)]
        parent1 = population[winner_idx]
        
        indices = np.random.choice(len(population), tournament_size, replace=False)
        tournament_fitness = [fitness_scores[i] for i in indices]
        winner_idx = indices[np.argmax(tournament_fitness)]
        parent2 = population[winner_idx]
        
        return parent1, parent2
    
    def _crossover(self, parent1: Dict, parent2: Dict) -> Tuple[Dict, Dict]:
        """Perform crossover to create offspring."""
        if np.random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        child1, child2 = {}, {}
        for param_name in self.param_space.keys():
            if np.random.random() < 0.5:
                child1[param_name] = parent1[param_name]
                child2[param_name] = parent2[param_name]
            else:
                child1[param_name] = parent2[param_name]
                child2[param_name] = parent1[param_name]
        
        return child1, child2
    
    def _mutate(self, individual: Dict) -> Dict:
        """Apply mutation to individual."""
        mutated = individual.copy()
        for param_name, param_info in self.param_space.items():
            if np.random.random() < self.mutation_rate:
                if isinstance(param_info, tuple):
                    if len(param_info) == 3 and param_info[2] == 'log':
                        min_val, max_val = param_info[0], param_info[1]
                        mutated[param_name] = np.exp(
                            np.random.uniform(np.log(min_val), np.log(max_val))
                        )
                    elif len(param_info) == 3 and param_info[2] == 'int':
                        min_val, max_val = int(param_info[0]), int(param_info[1])
                        mutated[param_name] = np.random.randint(min_val, max_val + 1)
                    else:
                        min_val, max_val = param_info[0], param_info[1]
                        mutated[param_name] = np.random.uniform(min_val, max_val)
                elif isinstance(param_info, list):
                    mutated[param_name] = random.choice(param_info)
        return mutated
    
    def evolve(self) -> Dict:
        """
        Run genetic algorithm evolution.
        
        Returns:
        --------
        Dict : Best hyperparameter configuration found
        """
        # Initialize population
        population = self._initialize_population()
        
        for generation in range(self.n_generations):
            # Evaluate fitness
            fitness_scores = self._evaluate_population(population)
            
            # Track best
            best_idx = np.argmax(fitness_scores)
            if fitness_scores[best_idx] > self.best_fitness:
                self.best_fitness = fitness_scores[best_idx]
                self.best_individual = population[best_idx].copy()
            
            # Track history
            self.best_fitness_history.append(self.best_fitness)
            self.avg_fitness_history.append(np.mean(fitness_scores))
            
            if self.verbose:
                print(f"Generation {generation + 1}/{self.n_generations}: "
                      f"Best Fitness = {self.best_fitness:.4f}, "
                      f"Avg Fitness = {np.mean(fitness_scores):.4f}")
            
            # Create new population
            new_population = []
            
            # Elitism: keep best individual
            if self.elitism:
                new_population.append(self.best_individual.copy())
            
            # Generate offspring
            while len(new_population) < self.population_size:
                # Selection
                parent1, parent2 = self._select_parents(population, fitness_scores)
                
                # Crossover
                child1, child2 = self._crossover(parent1, parent2)
                
                # Mutation
                child1 = self._mutate(child1)
                child2 = self._mutate(child2)
                
                new_population.extend([child1, child2])
            
            # Trim to population size
            population = new_population[:self.population_size]
        
        return self.best_individual

