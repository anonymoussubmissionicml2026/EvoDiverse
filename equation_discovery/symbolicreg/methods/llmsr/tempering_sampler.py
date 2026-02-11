

"""
Sampler for Tempering-LLMSR that works with the Tempering Experience Buffer.

Similar to the PT sampler but works with a single pool (no migration).
"""
from __future__ import annotations

from typing import Collection, Sequence, Type
import numpy as np
import time
import asyncio

from llmsr.tempering_evaluator import TemperingEvaluator
from llmsr.tempering_buffer import TemperingExperienceBuffer
from llmsr import config as config_lib
from llmsr import profile
from llmsr.sampler import LLM, LocalLLM


class TemperingSampler:
    """
    Sampler for Tempering-LLMSR that generates programs for the single pool.
    
    Similar to PTSampler but works with TemperingExperienceBuffer.
    There's only one pool, so no pool routing is needed.
    """
    
    _global_samples_nums: int = 1

    def __init__(
        self,
        database: TemperingExperienceBuffer,
        evaluators: Sequence[TemperingEvaluator],
        samples_per_prompt: int,
        config: config_lib.TemperingConfig,
        max_sample_nums: int | None = None,
        llm_class: Type[LLM] = LocalLLM,
    ):
        self._samples_per_prompt = samples_per_prompt
        self._database = database
        self._evaluators = evaluators
        self._llm = llm_class(samples_per_prompt)
        self._max_sample_nums = max_sample_nums
        self.config = config

    def sample(self, **kwargs):
        """
        Continuously get prompts, sample programs, and send them for analysis.
        
        Programs are routed to the single pool.
        """
        while True:
            # Check stopping condition
            if self._max_sample_nums and self.__class__._global_samples_nums >= self._max_sample_nums:
                print("Reached max sample nums, stopping.")
                break

            profiler: profile.Profiler = kwargs.get('profiler', None)
            if profiler:
                if profiler._cur_best_program_score == 0:
                    print("Perfect score achieved, stopping.")
                    break

            # Get prompt (single pool)
            prompt = self._database.get_prompt()
            
            reset_time = time.time()

            num_concurrent = 20
            queue = asyncio.Queue(maxsize=self._samples_per_prompt)
            schedule_queue = asyncio.Queue(maxsize=num_concurrent)

            async def sample_program():
                await schedule_queue.put(1)
                completion = await self._llm.async_draw_single_sample(prompt.code, self.config)
                await schedule_queue.get()
                await queue.put(completion)

            async def process_sampled_program():
                for count in range(self._samples_per_prompt):
                    sample = await queue.get()
                    sample_time = (time.time() - reset_time) / (count + 1)

                    self._global_sample_nums_plus_one()
                    cur_global_sample_nums = self._get_global_sample_nums()
                    
                    chosen_evaluator: TemperingEvaluator = np.random.choice(self._evaluators)
                    chosen_evaluator.analyse(
                        sample,
                        prompt.island_id,
                        prompt.version_generated,
                        pool_id=0,  # Always pool 0
                        **kwargs,
                        global_sample_nums=cur_global_sample_nums,
                        sample_time=sample_time
                    )

            loop = asyncio.new_event_loop()
            tasks = [
                loop.create_task(sample_program()) for _ in range(self._samples_per_prompt)
            ] + [loop.create_task(process_sampled_program())]
            
            loop.run_until_complete(asyncio.wait(tasks))
            loop.close()
            
            # Update metrics in profiler periodically (every 10 samples)
            cur_global_sample_nums = self._get_global_sample_nums()
            if profiler and cur_global_sample_nums % 10 == 0:
                self._database.update_profiler_tempering_metrics(profiler)

    def _get_global_sample_nums(self) -> int:
        return self.__class__._global_samples_nums

    def set_global_sample_nums(self, num):
        self.__class__._global_samples_nums = num

    def _global_sample_nums_plus_one(self):
        self.__class__._global_samples_nums += 1
