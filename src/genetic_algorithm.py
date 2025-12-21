"""
Genetic Algorithm for hyperparameter tuning

Using evolutionary approach to find good hyperparameters.
Learned about this in my research projects - interesting alternative to grid search.
"""

import numpy as np
from typing import List, Dict, Callable, Tuple
import random


class GeneticAlgorithm:
    """
    GA for finding good hyperparameters.
    
    Evolves a population of configs over generations, keeping the best ones.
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
        Initialize GA.
        
        param_space: defines what hyperparameters to search and their ranges
        fitness_function: evaluates a hyperparameter config, returns score (higher is better)
        population_size: how many configs to maintain
        n_generations: how many evolution cycles
        crossover_rate: probability of mixing two parents
        mutation_rate: probability of random changes
        elitism: keep best configs from previous generation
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
        
        # Track progress over generations
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.best_individual = None
        self.best_fitness = -np.inf
    
    def _create_individual(self) -> Dict:
        """Create a random hyperparameter configuration."""
        individual = {}
        for param_name, param_info in self.param_space.items():
            if isinstance(param_info, tuple):
                if len(param_info) == 3 and param_info[2] == 'log':
                    # Log scale - useful for learning rates
                    min_val, max_val = param_info[0], param_info[1]
                    individual[param_name] = np.exp(
                        np.random.uniform(np.log(min_val), np.log(max_val))
                    )
                elif len(param_info) == 3 and param_info[2] == 'int':
                    # Integer parameter
                    min_val, max_val = int(param_info[0]), int(param_info[1])
                    individual[param_name] = np.random.randint(min_val, max_val + 1)
                else:
                    # Continuous uniform
                    min_val, max_val = param_info[0], param_info[1]
                    individual[param_name] = np.random.uniform(min_val, max_val)
            elif isinstance(param_info, list):
                # Categorical - just pick one
                individual[param_name] = random.choice(param_info)
        return individual
    
    def _initialize_population(self) -> List[Dict]:
        """Start with random configs."""
        return [self._create_individual() for _ in range(self.population_size)]
    
    def _evaluate_population(self, population: List[Dict]) -> List[float]:
        """Run fitness function on each individual."""
        fitness_scores = []
        for individual in population:
            fitness = self.fitness_function(individual)
            fitness_scores.append(fitness)
        return fitness_scores
    
    def _select_parents(self, population: List[Dict], fitness_scores: List[float]) -> Tuple[Dict, Dict]:
        """Tournament selection - pick best from small random group."""
        tournament_size = 3
        # First parent
        indices = np.random.choice(len(population), tournament_size, replace=False)
        tournament_fitness = [fitness_scores[i] for i in indices]
        winner_idx = indices[np.argmax(tournament_fitness)]
        parent1 = population[winner_idx]
        
        # Second parent
        indices = np.random.choice(len(population), tournament_size, replace=False)
        tournament_fitness = [fitness_scores[i] for i in indices]
        winner_idx = indices[np.argmax(tournament_fitness)]
        parent2 = population[winner_idx]
        
        return parent1, parent2
    
    def _crossover(self, parent1: Dict, parent2: Dict) -> Tuple[Dict, Dict]:
        """Mix two parents to create children."""
        # Sometimes skip crossover
        if np.random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        # Uniform crossover - randomly pick from each parent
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
        """Randomly change some parameters."""
        mutated = individual.copy()
        for param_name, param_info in self.param_space.items():
            if np.random.random() < self.mutation_rate:
                # Re-sample this parameter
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
        Run the evolution process.
        
        Returns best hyperparameter config found.
        """
        # Start with random population
        population = self._initialize_population()
        
        for generation in range(self.n_generations):
            # Evaluate everyone
            fitness_scores = self._evaluate_population(population)
            
            # Track best so far
            best_idx = np.argmax(fitness_scores)
            if fitness_scores[best_idx] > self.best_fitness:
                self.best_fitness = fitness_scores[best_idx]
                self.best_individual = population[best_idx].copy()
            
            # Save history
            self.best_fitness_history.append(self.best_fitness)
            self.avg_fitness_history.append(np.mean(fitness_scores))
            
            if self.verbose:
                print(f"Generation {generation + 1}/{self.n_generations}: "
                      f"Best Fitness = {self.best_fitness:.4f}, "
                      f"Avg Fitness = {np.mean(fitness_scores):.4f}")
            
            # Create next generation
            new_population = []
            
            # Keep best individual if elitism enabled
            if self.elitism:
                new_population.append(self.best_individual.copy())
            
            # Generate children
            while len(new_population) < self.population_size:
                # Select parents
                parent1, parent2 = self._select_parents(population, fitness_scores)
                
                # Create children
                child1, child2 = self._crossover(parent1, parent2)
                
                # Mutate
                child1 = self._mutate(child1)
                child2 = self._mutate(child2)
                
                new_population.extend([child1, child2])
            
            # Keep population size fixed
            population = new_population[:self.population_size]
        
        return self.best_individual

