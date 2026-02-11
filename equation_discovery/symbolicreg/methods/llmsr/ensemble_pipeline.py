"""
Implementation of the Ensemble-LLMSR pipeline (baseline method).

This is a baseline that uses multiple independent pools at different
temperatures WITHOUT any migration/swapping between them. This serves
as a comparison point to demonstrate the value of PT-style swapping.

The key difference from PT-LLMSR:
- No migration between pools
- Pools evolve completely independently
- Same total budget split across pools
"""
from __future__ import annotations

from typing import Any, Tuple, Sequence

from llmsr import code_manipulation
from llmsr import config as config_lib
from llmsr import profile
from llmsr.ensemble_buffer import EnsembleExperienceBuffer
from llmsr.ensemble_evaluator import EnsembleEvaluator
from llmsr.ensemble_sampler import EnsembleSampler


def _extract_function_names(specification: str) -> Tuple[str, str]:
    """Return the name of the function to evolve and of the function to run.

    The specification MUST have two functions decorated with 
    '@evaluate.run' and '@equation.evolve' respectively.
    """
    run_functions = list(code_manipulation.yield_decorated(specification, 'evaluate', 'run'))
    if len(run_functions) != 1:
        raise ValueError('Expected 1 function decorated with `@evaluate.run`.')
    
    evolve_functions = list(code_manipulation.yield_decorated(specification, 'equation', 'evolve'))
    if len(evolve_functions) != 1:
        raise ValueError('Expected 1 function decorated with `@equation.evolve`.')
    
    return evolve_functions[0], run_functions[0]


def main(
    specification: str,
    inputs: Sequence[Any],
    config: config_lib.EnsembleConfig,
    max_sample_nums: int | None,
    class_config: config_lib.ClassConfig,
    ood_inputs: Sequence[Any] = None,
    **kwargs
):
    """
    Launch an Ensemble-LLMSR experiment (baseline).
    
    This is the ensemble variant that uses multiple independent pools
    at different temperatures WITHOUT any migration/swapping between them.
    This serves as a baseline comparison for PT-LLMSR.
    
    Args:
        specification: The boilerplate code for the problem.
        inputs: The data instances for the problem.
        config: Ensemble-enabled configuration.
        max_sample_nums: Maximum samples from LLM. 'None' means no limit.
        class_config: LLM and sandbox class configuration.
        ood_inputs: Optional OOD (out-of-distribution) data for diversity analysis.
        **kwargs: Additional arguments including 'log_dir'.
        
    Returns:
        Profiler object with experiment results.
    """
    function_to_evolve, function_to_run = _extract_function_names(specification)
    template = code_manipulation.text_to_program(specification)
    
    # Get log directory
    log_dir = kwargs.get('log_dir', None)
    
    # Create Ensemble experience buffer (no migration)
    database = EnsembleExperienceBuffer(
        config.experience_buffer,
        template,
        function_to_evolve,
        log_dir=log_dir,
    )
    
    # Create profiler
    if log_dir is None:
        profiler = None
    else:
        profiler = profile.Profiler(log_dir)
    
    # Create evaluators with optional OOD inputs
    evaluators = []
    for _ in range(config.num_evaluators):
        evaluators.append(EnsembleEvaluator(
            database,
            template,
            function_to_evolve,
            function_to_run,
            inputs,
            timeout_seconds=config.evaluate_timeout_seconds,
            sandbox_class=class_config.sandbox_class,
            ood_inputs=ood_inputs,
        ))
    
    # Analyze initial template
    initial = template.get_function(function_to_evolve).body
    evaluators[0].analyse(initial, island_id=None, version_generated=None, pool_id=0, profiler=profiler)
    
    # Create samplers
    samplers = [
        EnsembleSampler(
            database,
            evaluators,
            config.samples_per_prompt,
            max_sample_nums=max_sample_nums,
            llm_class=class_config.llm_class,
            config=config
        )
        for _ in range(config.num_samplers)
    ]
    
    # Run sampling loop
    for s in samplers:
        s.sample(profiler=profiler)
    
    # Final metrics update and summary export
    if profiler:
        database.update_profiler_ensemble_metrics(profiler)
        if hasattr(profiler, 'export_tracking_summary'):
            profiler.export_tracking_summary()
    
    return profiler


def run_ensemble_llmsr(
    specification: str,
    inputs: Sequence[Any],
    max_sample_nums: int = 1000,
    pool_temperatures: Tuple[float, ...] = (10.0, 1.0),
    population_size: int = 100,
    num_islands: int = 1,
    samples_per_prompt: int = 4,
    use_api: bool = True,
    api_model: str = "gpt-3.5-turbo",
    log_dir: str = "./ensemble_llmsr_logs",
    llm_class=None,
    sandbox_class=None,
):
    """
    Convenience function to run Ensemble-LLMSR with common parameters.
    
    Args:
        specification: Problem specification code
        inputs: Input data for evaluation
        max_sample_nums: Maximum LLM samples
        pool_temperatures: Inverse temperatures for pools (high=cold, low=hot)
        population_size: Max programs per pool
        num_islands: Number of islands (typically 1)
        samples_per_prompt: Samples per LLM prompt
        use_api: Whether to use LLM API
        api_model: API model name
        log_dir: Directory for logs
        llm_class: LLM class to use
        sandbox_class: Sandbox class for code execution
        
    Returns:
        Profiler with results
    """
    from llmsr.sampler import LocalLLM
    from llmsr.evaluator import LocalSandbox
    
    if llm_class is None:
        llm_class = LocalLLM
    if sandbox_class is None:
        sandbox_class = LocalSandbox
    
    # Create Ensemble configuration
    ensemble_buffer_config = config_lib.EnsembleExperienceBufferConfig(
        functions_per_prompt=2,
        num_islands=num_islands,
        population_size=population_size,
        pool_temperatures=pool_temperatures,
    )
    
    config = config_lib.EnsembleConfig(
        experience_buffer=ensemble_buffer_config,
        samples_per_prompt=samples_per_prompt,
        use_api=use_api,
        api_model=api_model,
    )
    
    class_config = config_lib.ClassConfig(
        llm_class=llm_class,
        sandbox_class=sandbox_class,
    )
    
    return main(
        specification=specification,
        inputs=inputs,
        config=config,
        max_sample_nums=max_sample_nums,
        class_config=class_config,
        log_dir=log_dir,
    )
