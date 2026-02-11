
"""Configuration of a LLMSR experiments
."""
from __future__ import annotations

import dataclasses
from typing import Type
import os

from llmsr import sampler
from llmsr import evaluator


@dataclasses.dataclass(frozen=True)
class ExperienceBufferConfig:
    """Configures Experience Buffer parameters.
    
    Args:
        functions_per_prompt (int): Number of previous hypotheses to include in prompts
        num_islands (int): Number of islands in experience buffer for diversity
        reset_period (int): Seconds between weakest island resets
        cluster_sampling_temperature_init (float): Initial cluster softmax sampling temperature
        cluster_sampling_temperature_period (int): Period for temperature decay
    """
    functions_per_prompt: int = 2 
    num_islands: int = 10 
    reset_period: int = 4 * 60 * 60
    cluster_sampling_temperature_init: float = 0.1
    cluster_sampling_temperature_period: int = 30_000


@dataclasses.dataclass(frozen=True)
class PTExperienceBufferConfig:
    """Configures PT (Parallel Tempering) Experience Buffer parameters.
    
    This extends the base experience buffer with parallel tempering pools
    within each island. Each island contains multiple pools at different
    temperatures, enabling diversity through PT-style swaps.
    
    Args:
        functions_per_prompt (int): Number of previous hypotheses to include in prompts
        num_islands (int): Number of islands (set to 1 for single-island PT mode)
        population_size (int): Maximum programs per pool
        pool_temperatures (tuple): Inverse temperatures (beta) for each pool.
            Higher beta = colder = more exploitation.
            Example: (10.0, 1.0) for cold and hot pools.
        migration_size (int): Number of swap attempts per migration
        migration_interval (int): Number of programs registered between migrations
        reset_period (int): Seconds between weakest island resets
        cluster_sampling_temperature_init (float): Initial softmax temperature for sampling
        cluster_sampling_temperature_period (int): Period for temperature decay
        pool_selection_strategy (str): How to select pools for prompts:
            - "uniform": equal probability for all pools
            - "cold_biased": favor cold pool for exploitation
        log_every_migrations (int): How often to export swap logs
        
        Adaptive Boltzmann constant (xi) parameters for swap rate control:
        xi_init (float): Initial Boltzmann constant for computing PT acceptance.
            This scales the temperature difference in the acceptance probability.
        swap_rate_target (float): Target swap rate (τ). We try to keep swap rate
            close to this value. Default: 0.3
        swap_rate_tolerance (float): Tolerance (ε) around target. We only adapt
            if swap rate is outside [τ - ε/2, τ + ε/2]. Default: 0.1
        swap_rate_window_size (int): Window size (L) for computing rolling swap rate.
            Adaptation happens after each complete window. Default: 50
        xi_decay (float): Multiplicative factor to reduce xi when swap rate too high.
            Applied when mean(Γ) >= τ + ε/2. Default: 0.9
        xi_growth (float): Multiplicative factor to increase xi when swap rate too low.
            Applied when mean(Γ) <= τ - ε/2. Default: 1.1
        xi_min (float): Minimum allowed value for xi. Default: 0.1
        xi_max (float): Maximum allowed value for xi. Default: 50.0
    """
    functions_per_prompt: int = 2
    num_islands: int = 1  # Single island with PT pools inside
    population_size: int = 1000
    pool_temperatures: tuple = (0.8, 0.01)  # (cold/hot beta)
    migration_size: int = 10
    migration_interval: int = 5  # Perform migration every N programs
    reset_period: int = 4 * 60 * 60
    cluster_sampling_temperature_init: float = 0.1
    cluster_sampling_temperature_period: int = 30_000
    pool_selection_strategy: str = "uniform"
    log_every_migrations: int = 1
    
    # Adaptive Boltzmann constant (xi) parameters for swap rate control
    xi_init: float = 2.5  # Initial Boltzmann constant
    swap_rate_target: float = 0.3  # Target swap rate (τ)
    swap_rate_tolerance: float = 0.1  # Tolerance (ε)
    swap_rate_window_size: int = 5  # Window size (L) for rolling swap rate
    xi_decay: float = 0.8 # Decay factor when swap rate too high
    xi_growth: float = 1.2  # Growth factor when swap rate too low
    xi_min: float = 0.1  # Minimum xi value
    xi_max: float = 50.0  # Maximum xi value
    
    # Buffer snapshot saving for diversity analysis
    snapshot_interval: int = 50  # Save buffer every N iterations (0 to disable)


@dataclasses.dataclass(frozen=True)
class Config:
    """Configuration for LLMSR experiments.
   
   Args:
       experience_buffer: Evolution multi-population settings
       num_samplers (int): Number of parallel samplers
       num_evaluators (int): Number of parallel evaluators
       samples_per_prompt (int): Number of hypotheses per prompt
       evaluate_timeout_seconds (int): Hypothesis evaluation timeout
       use_api (bool): API usage flag
   """
    experience_buffer: ExperienceBufferConfig = dataclasses.field(default_factory=ExperienceBufferConfig)
    num_samplers: int = 1 
    num_evaluators: int = 1
    samples_per_prompt: int = 4
    evaluate_timeout_seconds: int = 30  
    use_api: bool = False
    api_model: str = "gpt-3.5-turbo"


@dataclasses.dataclass(frozen=True)
class PTConfig:
    """Configuration for PT-LLMSR (Parallel Tempering) experiments.
    
    Extends the base Config with PT-specific settings for the experience buffer.
    
    Args:
        experience_buffer: PT-enabled experience buffer configuration
        num_samplers (int): Number of parallel samplers
        num_evaluators (int): Number of parallel evaluators
        samples_per_prompt (int): Number of hypotheses per prompt
        evaluate_timeout_seconds (int): Hypothesis evaluation timeout
        use_api (bool): API usage flag
        api_model (str): Model name for API calls
    """
    experience_buffer: PTExperienceBufferConfig = dataclasses.field(default_factory=PTExperienceBufferConfig)
    num_samplers: int = 1
    num_evaluators: int = 1
    samples_per_prompt: int = 4
    evaluate_timeout_seconds: int = 30
    use_api: bool = False
    api_model: str = "gpt-3.5-turbo"


@dataclasses.dataclass(frozen=True)
class EnsembleExperienceBufferConfig:
    """Configures Ensemble Experience Buffer parameters (baseline method).
    
    This is a baseline configuration for Ensemble-LLMSR that uses multiple
    independent pools at different temperatures WITHOUT any migration/swapping.
    This serves as a comparison point to demonstrate the value of PT-style swapping.
    
    The key difference from PTExperienceBufferConfig:
    - No migration_size or migration_interval parameters
    - Pools operate completely independently
    
    Args:
        functions_per_prompt (int): Number of previous hypotheses to include in prompts
        num_islands (int): Number of islands (set to 1 for typical use)
        population_size (int): Maximum programs per pool
        pool_temperatures (tuple): Inverse temperatures (beta) for each pool.
            Higher beta = colder = more exploitation.
            Example: (10.0, 1.0) for cold and hot pools.
        reset_period (int): Seconds between weakest island resets
        cluster_sampling_temperature_init (float): Initial softmax temperature for sampling
        cluster_sampling_temperature_period (int): Period for temperature decay
        pool_selection_strategy (str): How to select pools for prompts:
            - "uniform": equal probability for all pools
            - "cold_biased": favor cold pool for exploitation
        snapshot_interval (int): Save buffer every N iterations (0 to disable)
    """
    functions_per_prompt: int = 2
    num_islands: int = 1  # Single island with independent pools inside
    population_size: int = 1000
    pool_temperatures: tuple = (0.8, 0.01)  # (cold/hot beta)
    reset_period: int = 4 * 60 * 60
    cluster_sampling_temperature_init: float = 0.1
    cluster_sampling_temperature_period: int = 30_000
    pool_selection_strategy: str = "uniform"
    
    # Buffer snapshot saving for diversity analysis
    snapshot_interval: int = 50  # Save buffer every N iterations (0 to disable)


@dataclasses.dataclass(frozen=True)
class EnsembleConfig:
    """Configuration for Ensemble-LLMSR experiments (baseline method).
    
    This is a baseline configuration that uses multiple independent pools
    WITHOUT any migration/swapping. This serves as a comparison for PT-LLMSR.
    
    Args:
        experience_buffer: Ensemble experience buffer configuration
        num_samplers (int): Number of parallel samplers
        num_evaluators (int): Number of parallel evaluators
        samples_per_prompt (int): Number of hypotheses per prompt
        evaluate_timeout_seconds (int): Hypothesis evaluation timeout
        use_api (bool): API usage flag
        api_model (str): Model name for API calls
    """
    experience_buffer: EnsembleExperienceBufferConfig = dataclasses.field(default_factory=EnsembleExperienceBufferConfig)
    num_samplers: int = 1
    num_evaluators: int = 1
    samples_per_prompt: int = 4
    evaluate_timeout_seconds: int = 30
    use_api: bool = False
    api_model: str = "gpt-3.5-turbo"


@dataclasses.dataclass(frozen=True)
class TemperingExperienceBufferConfig:
    """Configures Tempering Experience Buffer parameters (baseline method).
    
    This is a baseline configuration for Tempering-LLMSR that uses a SINGLE
    pool at high temperature (1.0). This serves as a comparison point to
    demonstrate the value of multiple pools and PT-style swapping.
    
    The key difference from PTExperienceBufferConfig:
    - Only ONE pool (not multiple temperature pools)
    - High temperature (1.0) for exploration-focused sampling
    - No migration (only one pool exists)
    
    Args:
        functions_per_prompt (int): Number of previous hypotheses to include in prompts
        num_islands (int): Number of islands (set to 1 for typical use)
        population_size (int): Maximum programs in the single pool
        pool_temperature (float): Inverse temperature (beta) for the single pool.
            Default: 1.0 (high temperature for exploration)
        reset_period (int): Seconds between weakest island resets
        cluster_sampling_temperature_init (float): Initial softmax temperature for sampling
        cluster_sampling_temperature_period (int): Period for temperature decay
        snapshot_interval (int): Save buffer every N iterations (0 to disable)
    """
    functions_per_prompt: int = 2
    num_islands: int = 1  # Single island with one pool inside
    population_size: int = 1000
    pool_temperature: float = 1.0  # Single high-temperature pool
    reset_period: int = 4 * 60 * 60
    cluster_sampling_temperature_init: float = 0.1
    cluster_sampling_temperature_period: int = 30_000
    
    # Buffer snapshot saving for diversity analysis
    snapshot_interval: int = 50  # Save buffer every N iterations (0 to disable)


@dataclasses.dataclass(frozen=True)
class TemperingConfig:
    """Configuration for Tempering-LLMSR experiments (baseline method).
    
    This is a baseline configuration that uses a SINGLE pool at high temperature.
    This serves as a comparison for PT-LLMSR to show the value of multiple pools.
    
    Args:
        experience_buffer: Tempering experience buffer configuration
        num_samplers (int): Number of parallel samplers
        num_evaluators (int): Number of parallel evaluators
        samples_per_prompt (int): Number of hypotheses per prompt
        evaluate_timeout_seconds (int): Hypothesis evaluation timeout
        use_api (bool): API usage flag
        api_model (str): Model name for API calls
    """
    experience_buffer: TemperingExperienceBufferConfig = dataclasses.field(default_factory=TemperingExperienceBufferConfig)
    num_samplers: int = 1
    num_evaluators: int = 1
    samples_per_prompt: int = 4
    evaluate_timeout_seconds: int = 30
    use_api: bool = False
    api_model: str = "gpt-3.5-turbo"


@dataclasses.dataclass()
class ClassConfig:
    llm_class: Type[sampler.LLM]
    sandbox_class: Type[evaluator.Sandbox]
