

"""
Implementation of the Tempering-LLMSR pipeline (baseline method).

This is a baseline that uses a SINGLE pool at high temperature (1.0).
This serves as a comparison point to demonstrate the value of multiple
pools and PT-style swapping.

The key difference from PT-LLMSR:
- Only ONE pool (no multiple temperature pools)
- High temperature (1.0) for exploration-focused sampling
- No migration/swapping (only one pool exists)
"""
from __future__ import annotations

from typing import Any, Tuple, Sequence

from llmsr import code_manipulation
from llmsr import config as config_lib
from llmsr import profile
from llmsr.tempering_buffer import TemperingExperienceBuffer
from llmsr.tempering_evaluator import TemperingEvaluator
from llmsr.tempering_sampler import TemperingSampler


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
    config: config_lib.TemperingConfig,
    max_sample_nums: int | None,
    class_config: config_lib.ClassConfig,
    ood_inputs: Sequence[Any] = None,
    **kwargs
):
    """
    Launch a Tempering-LLMSR experiment (baseline).
    
    This is the tempering variant that uses a SINGLE pool at high temperature.
    This serves as a baseline comparison for PT-LLMSR.
    
    Args:
        specification: The boilerplate code for the problem.
        inputs: The data instances for the problem.
        config: Tempering-enabled configuration.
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
    
    # Create Tempering experience buffer (single pool)
    database = TemperingExperienceBuffer(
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
        evaluators.append(TemperingEvaluator(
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
        TemperingSampler(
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
        database.update_profiler_tempering_metrics(profiler)
        if hasattr(profiler, 'export_tracking_summary'):
            profiler.export_tracking_summary()
    
    return profiler
