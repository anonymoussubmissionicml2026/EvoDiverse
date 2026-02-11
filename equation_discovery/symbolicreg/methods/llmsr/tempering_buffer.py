

"""
Tempering Experience Buffer for symbolic regression (baseline method).

This is a baseline that uses a SINGLE pool at high temperature (1.0).
This serves as a comparison point to show the value of multiple pools
and PT-style swapping in PTLlmsr.

The key difference from PTExperienceBuffer:
- Only ONE pool (no multiple temperature pools)
- High temperature (1.0) for exploration-focused sampling
- No migration/swapping (only one pool exists)
"""
from __future__ import annotations

import dataclasses
import time
import copy
import os
import json
from collections import deque, defaultdict
from typing import Any, Tuple, Mapping, List, Optional, Dict

from absl import logging
import numpy as np
import scipy

from llmsr import code_manipulation
from llmsr import config as config_lib
from llmsr.pt_pool import PTPool, _reduce_score


Signature = Tuple[float, ...]
ScoresPerTest = Mapping[Any, float]


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Returns the tempered softmax of 1D finite `logits`."""
    if not np.all(np.isfinite(logits)):
        non_finites = set(logits[~np.isfinite(logits)])
        raise ValueError(f'`logits` contains non-finite value(s): {non_finites}')
    if not np.issubdtype(logits.dtype, np.floating):
        logits = np.array(logits, dtype=np.float32)

    result = scipy.special.softmax(logits / temperature, axis=-1)
    index = np.argmax(result)
    result[index] = 1 - np.sum(result[0:index]) - np.sum(result[index + 1:])
    return result


def _get_signature(scores_per_test: ScoresPerTest) -> Signature:
    """Represents test scores as a canonical signature."""
    return tuple(scores_per_test[k] for k in sorted(scores_per_test.keys()))


@dataclasses.dataclass(frozen=True)
class TemperingPrompt:
    """A prompt produced by the Tempering Experience Buffer.

    Args:
        code: The prompt, ending with the header of the function to be completed.
        version_generated: The function to be completed is `_v{version_generated}`.
        island_id: Identifier of the island that produced the samples.
        pool_id: Always 0 (single pool).
    """
    code: str
    version_generated: int
    island_id: int
    pool_id: int = 0  # Always 0 since there's only one pool


class TemperingExperienceBuffer:
    """
    Experience buffer with a SINGLE high-temperature pool (baseline method).
    
    This is a baseline for comparison with PT-LLMSR. Each island contains 
    only ONE pool at high temperature (1.0). No migration is needed since
    there's only one pool.
    
    The purpose is to demonstrate the value of:
    1. Multiple pools (vs single pool in Tempering)
    2. PT-style swapping (vs no swapping)
    """

    def __init__(
        self,
        config: config_lib.TemperingExperienceBufferConfig,
        template: code_manipulation.Program,
        function_to_evolve: str,
        log_dir: Optional[str] = None,
    ) -> None:
        self._config = config
        self._template = template
        self._function_to_evolve = function_to_evolve
        self._log_dir = log_dir
        
        # Single pool temperature (high temperature for exploration)
        self._temperature = config.pool_temperature
        
        # Initialize islands, each containing a SINGLE pool
        self._islands: List[TemperingIsland] = []
        for island_id in range(config.num_islands):
            island = TemperingIsland(
                island_id=island_id,
                template=template,
                function_to_evolve=function_to_evolve,
                temperature=self._temperature,
                population_size=config.population_size,
                functions_per_prompt=config.functions_per_prompt,
                cluster_sampling_temperature_init=config.cluster_sampling_temperature_init,
                cluster_sampling_temperature_period=config.cluster_sampling_temperature_period,
            )
            self._islands.append(island)
        
        # Global best tracking per island
        self._best_score_per_island: List[float] = [-float('inf')] * config.num_islands
        self._best_program_per_island: List[Optional[code_manipulation.Function]] = [None] * config.num_islands
        self._best_scores_per_test_per_island: List[Optional[ScoresPerTest]] = [None] * config.num_islands
        
        # Global step tracking (no migration tracking needed - single pool)
        self._global_step = 0
        
        # Timing
        self._last_reset_time = time.time()
        
        # Logging setup
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        
        # Buffer snapshot saving configuration for diversity analysis
        self._snapshot_interval = config.snapshot_interval
        self._snapshot_count = 0
        
        # Create snapshot directory if needed
        if self._log_dir and self._snapshot_interval > 0:
            self._snapshot_dir = os.path.join(self._log_dir, 'buffer_snapshots')
            os.makedirs(self._snapshot_dir, exist_ok=True)
        else:
            self._snapshot_dir = None

    def get_prompt(self) -> TemperingPrompt:
        """Returns a prompt from a randomly chosen island (single pool)."""
        island_id = np.random.randint(len(self._islands))
        island = self._islands[island_id]
        
        # Only one pool (pool_id = 0)
        code, version_generated = island.get_prompt()
        return TemperingPrompt(code, version_generated, island_id, pool_id=0)

    def register_program(
        self,
        program: code_manipulation.Function,
        island_id: Optional[int],
        scores_per_test: ScoresPerTest,
        pool_id: int = 0,  # Ignored - only one pool
        ood_scores_per_test: Optional[ScoresPerTest] = None,
        **kwargs
    ) -> None:
        """Register a new program in the single pool.
        
        Args:
            program: The program function to register
            island_id: Target island ID (None for all islands)
            scores_per_test: Per-test scores on training data
            pool_id: Ignored (always 0 - single pool)
            ood_scores_per_test: Optional per-test scores on OOD data
            **kwargs: Additional arguments including profiler
        """
        self._global_step += 1
        
        if island_id is None:
            # Register in all islands (initial seeding)
            for iid in range(len(self._islands)):
                self._register_program_in_island(
                    program, iid, scores_per_test, 
                    ood_scores_per_test=ood_scores_per_test, **kwargs
                )
        else:
            self._register_program_in_island(
                program, island_id, scores_per_test,
                ood_scores_per_test=ood_scores_per_test, **kwargs
            )
        
        # Periodic buffer snapshot saving for diversity analysis
        if self._snapshot_dir and self._snapshot_interval > 0:
            if self._global_step % self._snapshot_interval == 0:
                self._save_buffer_snapshot()
        
        # NOTE: No migration in TemperingLlmsr (single pool)
        
        # Check island reset
        if time.time() - self._last_reset_time > self._config.reset_period:
            self._last_reset_time = time.time()
            self._reset_islands()

    def _register_program_in_island(
        self,
        program: code_manipulation.Function,
        island_id: int,
        scores_per_test: ScoresPerTest,
        ood_scores_per_test: Optional[ScoresPerTest] = None,
        **kwargs
    ) -> None:
        """Register program in a specific island's single pool."""
        island = self._islands[island_id]
        island.register_program(program, scores_per_test, ood_scores_per_test=ood_scores_per_test)
        
        # Update best tracking
        score = _reduce_score(scores_per_test)
        ood_score = _reduce_score(ood_scores_per_test) if ood_scores_per_test else None
        
        if score > self._best_score_per_island[island_id]:
            self._best_program_per_island[island_id] = program
            self._best_scores_per_test_per_island[island_id] = scores_per_test
            self._best_score_per_island[island_id] = score
            logging.info('Best score of island %d increased to %s', island_id, score)
        
        # Profiler logging with OOD score and pool info
        profiler = kwargs.get('profiler', None)
        if profiler:
            program.score = score
            program.ood_score = ood_score
            program.pool_id = 0  # Always pool 0
            program.island_id = island_id
            program.global_sample_nums = kwargs.get('global_sample_nums', None)
            program.sample_time = kwargs.get('sample_time', None)
            program.evaluate_time = kwargs.get('evaluate_time', None)
            profiler.register_function(program)
        
    def get_pool_statistics(self) -> Dict[int, Dict[str, float]]:
        """Get statistics for the single pool across all islands.
        
        Returns:
            Dictionary mapping pool_id (always 0) to stats dict with keys:
            'best_score', 'mean_score', 'diversity', 'size'
        """
        pool_stats = {
            0: {
                'best_score': float('-inf'),
                'mean_score': 0.0,
                'diversity': 0.0,
                'size': 0,
                'total_scores': [],
            }
        }
        
        for island in self._islands:
            pool = island._pool
            if not pool.is_empty:
                pool_stats[0]['best_score'] = max(
                    pool_stats[0]['best_score'],
                    pool.get_best_score()
                )
                pool_stats[0]['total_scores'].extend(pool.scores)
                pool_stats[0]['size'] += len(pool)
                pool_stats[0]['diversity'] = max(
                    pool_stats[0]['diversity'],
                    pool.compute_diversity()
                )
        
        # Compute mean scores
        if pool_stats[0]['total_scores']:
            pool_stats[0]['mean_score'] = sum(pool_stats[0]['total_scores']) / len(pool_stats[0]['total_scores'])
        del pool_stats[0]['total_scores']
        
        return pool_stats
    
    def update_profiler_tempering_metrics(self, profiler) -> None:
        """Update the profiler with Tempering-specific metrics.
        
        Args:
            profiler: The Profiler instance to update
        """
        if profiler is None:
            return
        
        # Get pool statistics
        pool_stats = self.get_pool_statistics()
        
        # Update profiler with pool stats (no swap rates for Tempering)
        if hasattr(profiler, 'update_pt_metrics'):
            profiler.update_pt_metrics(
                swap_rate_cumulative=0.0,  # No swaps in Tempering
                swap_rate_rolling=0.0,
                xi=0.0,  # No xi in Tempering
                pool_stats=pool_stats,
            )
        
        # Log score distribution
        if hasattr(profiler, 'log_score_distribution'):
            profiler.log_score_distribution()
    
    def _save_buffer_snapshot(self) -> None:
        """Save buffer snapshot for diversity analysis."""
        if not self._snapshot_dir:
            return
        
        self._snapshot_count += 1
        snapshot_data = {
            "step": self._global_step,
            "timestamp": time.time(),
            "snapshot_count": self._snapshot_count,
            "num_islands": len(self._islands),
            "num_pools": 1,  # Single pool
            "temperatures": [self._temperature],
            "method": "TemperingLlmsr",
            "programs": [],
        }
        
        # Collect programs from all islands
        for island in self._islands:
            island_programs = island.get_all_programs_for_snapshot()
            for prog_info in island_programs:
                snapshot_data["programs"].append(prog_info)
        
        # Add summary statistics
        snapshot_data["total_programs"] = len(snapshot_data["programs"])
        snapshot_data["programs_per_island"] = {
            i: sum(1 for p in snapshot_data["programs"] if p["island_id"] == i)
            for i in range(len(self._islands))
        }
        snapshot_data["programs_per_pool"] = {0: len(snapshot_data["programs"])}
        
        # Save to file
        snapshot_path = os.path.join(
            self._snapshot_dir,
            f"snapshot_step{self._global_step:06d}.json"
        )
        with open(snapshot_path, 'w', encoding='utf-8') as f:
            json.dump(snapshot_data, f, indent=2, ensure_ascii=False)
        
        logging.info(
            f"Saved Tempering buffer snapshot at step {self._global_step} with "
            f"{snapshot_data['total_programs']} programs to {snapshot_path}"
        )

    def _reset_islands(self) -> None:
        """Reset the weaker half of islands."""
        # Sort by best score with noise to break ties
        indices_sorted = np.argsort(
            self._best_score_per_island + 
            np.random.randn(len(self._best_score_per_island)) * 1e-6
        )
        
        num_to_reset = self._config.num_islands // 2
        reset_ids = indices_sorted[:num_to_reset]
        keep_ids = indices_sorted[num_to_reset:]
        
        for island_id in reset_ids:
            # Create fresh island
            self._islands[island_id] = TemperingIsland(
                island_id=island_id,
                template=self._template,
                function_to_evolve=self._function_to_evolve,
                temperature=self._temperature,
                population_size=self._config.population_size,
                functions_per_prompt=self._config.functions_per_prompt,
                cluster_sampling_temperature_init=self._config.cluster_sampling_temperature_init,
                cluster_sampling_temperature_period=self._config.cluster_sampling_temperature_period,
            )
            self._best_score_per_island[island_id] = -float('inf')
            
            # Seed with best from a kept island
            founder_id = np.random.choice(keep_ids)
            founder = self._best_program_per_island[founder_id]
            founder_scores = self._best_scores_per_test_per_island[founder_id]
            if founder and founder_scores:
                self._register_program_in_island(founder, island_id, founder_scores)


class TemperingIsland:
    """
    An island containing a SINGLE high-temperature pool.
    
    Unlike PTIsland which has multiple pools with migration, this has
    just one pool at high temperature for exploration-focused sampling.
    """

    def __init__(
        self,
        island_id: int,
        template: code_manipulation.Program,
        function_to_evolve: str,
        temperature: float,
        population_size: int,
        functions_per_prompt: int,
        cluster_sampling_temperature_init: float,
        cluster_sampling_temperature_period: int,
    ):
        self.island_id = island_id
        self._template = template
        self._function_to_evolve = function_to_evolve
        self._functions_per_prompt = functions_per_prompt
        self._cluster_sampling_temperature_init = cluster_sampling_temperature_init
        self._cluster_sampling_temperature_period = cluster_sampling_temperature_period
        
        # Create SINGLE pool at the specified temperature
        self._pool = PTPool(
            temperature=temperature,
            population_size=population_size,
            island_id=island_id,
            pool_id=0,  # Always pool 0
        )
        
        self._num_programs = 0

    def register_program(
        self,
        program: code_manipulation.Function,
        scores_per_test: ScoresPerTest,
        ood_scores_per_test: Optional[ScoresPerTest] = None,
    ) -> None:
        """Register a program in the single pool.
        
        Args:
            program: The program function to register
            scores_per_test: Per-test scores on training data
            ood_scores_per_test: Optional per-test scores on OOD data
        """
        self._pool.register_program(
            program, scores_per_test, ood_scores_per_test=ood_scores_per_test
        )
        self._num_programs += 1

    def get_prompt(self) -> Tuple[str, int]:
        """Get a prompt by sampling from the single pool."""
        pool = self._pool
        
        if pool.is_empty:
            # Fallback to initial template if pool is empty
            return self._generate_initial_prompt(), 1
        
        # Sample programs for prompt
        num_to_sample = min(self._functions_per_prompt, len(pool))
        samples = pool.make_mating_pool(num_to_sample, gamma=0.8, eps_mix=0.05)
        
        implementations = [prog for prog, _ in samples]
        scores = [score for _, score in samples]
        
        # Sort by score ascending (worst to best)
        sorted_pairs = sorted(zip(scores, implementations), key=lambda x: x[0])
        sorted_implementations = [impl for _, impl in sorted_pairs]
        
        version_generated = len(sorted_implementations) + 1
        return self._generate_prompt(sorted_implementations), version_generated

    def _generate_initial_prompt(self) -> str:
        """Generate initial prompt when pool is empty."""
        func = self._template.get_function(self._function_to_evolve)
        header = dataclasses.replace(
            func,
            name=f'{self._function_to_evolve}_v1',
            body='',
            docstring='Initial version of the function.',
        )
        prompt = dataclasses.replace(self._template, functions=[header])
        return str(prompt)

    def _generate_prompt(
        self,
        implementations: List[code_manipulation.Function]
    ) -> str:
        """Generate prompt from a list of implementations."""
        implementations = copy.deepcopy(implementations)
        
        versioned_functions: List[code_manipulation.Function] = []
        for i, implementation in enumerate(implementations):
            new_name = f'{self._function_to_evolve}_v{i}'
            implementation.name = new_name
            if i >= 1:
                implementation.docstring = f'Improved version of `{self._function_to_evolve}_v{i - 1}`.'
            
            # Handle recursive calls
            implementation = code_manipulation.rename_function_calls(
                str(implementation), self._function_to_evolve, new_name
            )
            versioned_functions.append(code_manipulation.text_to_function(implementation))
        
        # Create header for new function
        next_version = len(implementations)
        new_name = f'{self._function_to_evolve}_v{next_version}'
        header = dataclasses.replace(
            implementations[-1],
            name=new_name,
            body='',
            docstring=f'Improved version of `{self._function_to_evolve}_v{next_version - 1}`.',
        )
        versioned_functions.append(header)
        
        prompt = dataclasses.replace(self._template, functions=versioned_functions)
        return str(prompt)
    
    def get_all_programs_for_snapshot(self) -> List[dict]:
        """Get all programs in this island for snapshot saving."""
        all_programs = []
        
        pool_programs = self._pool.get_all_programs_for_snapshot()
        for prog_info in pool_programs:
            prog_info["island_id"] = self.island_id
            prog_info["pool_id"] = 0
            prog_info["pool_temperature"] = self._pool.temperature
            all_programs.append(prog_info)
        
        return all_programs
