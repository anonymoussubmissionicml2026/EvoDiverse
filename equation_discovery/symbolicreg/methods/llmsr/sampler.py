

""" Class for sampling new program skeletons. """
from __future__ import annotations
from abc import ABC, abstractmethod

from typing import Collection, Sequence, Type
import numpy as np
import time

from llmsr import evaluator
from llmsr import buffer
from llmsr import config as config_lib
from llmsr import profile
import requests
import json
import http.client
import os

import asyncio
from openai import OpenAI, AsyncOpenAI
from anthropic import AsyncAnthropic
from huggingface_hub import InferenceClient, AsyncInferenceClient
from multiprocessing import Process, Queue



class LLM(ABC):
    def __init__(self, samples_per_prompt: int) -> None:
        self._samples_per_prompt = samples_per_prompt

    def _draw_sample(self, prompt: str) -> str:
        """ Return a predicted continuation of `prompt`."""
        raise NotImplementedError('Must provide a language model.')

    @abstractmethod
    def draw_samples(self, prompt: str) -> Collection[str]:
        """ Return multiple predicted continuations of `prompt`. """
        return [self._draw_sample(prompt) for _ in range(self._samples_per_prompt)]



class Sampler:
    """ Node that samples program skeleton continuations and sends them for analysis. """
    _global_samples_nums: int = 1 

    def __init__(
            self,
            database: buffer.ExperienceBuffer,
            evaluators: Sequence[evaluator.Evaluator],
            samples_per_prompt: int,
            config: config_lib.Config,
            max_sample_nums: int | None = None,
            llm_class: Type[LLM] = LLM,
    ):
        self._samples_per_prompt = samples_per_prompt
        self._database = database
        self._evaluators = evaluators
        self._llm = llm_class(samples_per_prompt)
        self._max_sample_nums = max_sample_nums
        self.config = config

    
    def sample(self, **kwargs):
        """ Continuously gets prompts, samples programs, sends them for analysis. """
        while True:
            # stop the search process if hit global max sample nums
            if self._max_sample_nums and self.__class__._global_samples_nums >= self._max_sample_nums:
                print("Break 1")
                break

            profiler: profile.Profiler = kwargs.get('profiler', None)
            if profiler:
                if profiler._cur_best_program_score == 0:
                    print("Break 2")
                    break
            
            prompt = self._database.get_prompt()
            
            reset_time = time.time()

            num_concurent = 20
            queue = asyncio.Queue(maxsize=self._samples_per_prompt)
            schedule_queue = asyncio.Queue(maxsize=num_concurent)

            async def sample_program():
                await schedule_queue.put(1)
                completion = await self._llm.async_draw_single_sample(prompt.code,self.config)
                await schedule_queue.get()

                await queue.put(completion)


                # queue.put(completion)
                # return completion
                # self._global_sample_nums_plus_one()
            

            async def process_sampled_program():
                for count in range(self._samples_per_prompt):
                    sample = await queue.get()

                    sample_time = (time.time() - reset_time) / (count + 1)

                    self._global_sample_nums_plus_one()
                    cur_global_sample_nums = self._get_global_sample_nums()
                    chosen_evaluator: evaluator.Evaluator = np.random.choice(self._evaluators)
                    chosen_evaluator.analyse(
                        sample,
                        prompt.island_id,
                        prompt.version_generated,
                        **kwargs,
                        global_sample_nums=cur_global_sample_nums,
                        sample_time=sample_time
                    )
                # queue.put(completion)
                # return completion
                # self._global_sample_nums_plus_one()
            
            loop = asyncio.new_event_loop()
            tasks = [
                loop.create_task(sample_program()) for _ in range(self._samples_per_prompt)
            ] + [loop.create_task(process_sampled_program())]
            
            loop.run_until_complete(asyncio.wait(tasks))
            loop.close()


    def _get_global_sample_nums(self) -> int:
        return self.__class__._global_samples_nums

    def set_global_sample_nums(self, num):
        self.__class__._global_samples_nums = num

    def _global_sample_nums_plus_one(self):
        self.__class__._global_samples_nums += 1






def _extract_body(sample: str, config: config_lib.Config) -> str:
    """
    Extract the function body from a response sample, removing any preceding descriptions
    and the function signature. Preserves indentation.
    ------------------------------------------------------------------------------------------------------------------
    Input example:
    ```
    This is a description...
    def function_name(...):
        return ...
    Additional comments...
    ```
    ------------------------------------------------------------------------------------------------------------------
    Output example:
    ```
        return ...
    Additional comments...
    ```
    ------------------------------------------------------------------------------------------------------------------
    If no function definition is found, returns the original sample.
    """
    lines = sample.splitlines()
    func_body_lineno = 0
    find_def_declaration = False
    
    for lineno, line in enumerate(lines):
        # find the first 'def' program statement in the response
        if line[:3] == 'def':
            func_body_lineno = lineno
            find_def_declaration = True
            break
    
    if find_def_declaration:
        # for gpt APIs
        if config.use_api:
            code = ''
            for line in lines[func_body_lineno + 1:]:
                code += line + '\n'
        
        # for mixtral
        else:
            code = ''
            indent = '    '
            for line in lines[func_body_lineno + 1:]:
                if line[:4] != indent:
                    line = indent + line
                code += line + '\n'
        
        return code
    
    return sample



class LocalLLM(LLM):
    def __init__(self, 
                 samples_per_prompt: int, 
                 local_llm_url = None,
                 api_url = "api.openai.com",
                 api_key = None,
                 batch_inference: bool = True, 
                 trim=True) -> None:
        """
        Args:
            batch_inference: Use batch inference when sample equation program skeletons. The batch size equals to the samples_per_prompt.
        """
        super().__init__(samples_per_prompt)

        self._api_url = api_url
        self._api_key = api_key

        self._local_llm_url = local_llm_url
        instruction_prompt = ("You are a helpful assistant tasked with discovering mathematical function structures for scientific systems. \
                             Complete the 'equation' function below, considering the physical meaning and relationships of inputs.\n\n")
        self._batch_inference = batch_inference
        # self._url = url
        self._instruction_prompt = instruction_prompt
        self._trim = trim

        if "openai" in self._api_url or "deepseek" in self._api_url or "localhost" in self._api_url:
            self.client = AsyncOpenAI(
                base_url=self._api_url,
                api_key=self._api_key,
                # organization=os.environ["OPENAI_API_ORG"],
                timeout=60,
            )
        elif "api-inference.huggingface" in self._api_url:
            self.client = AsyncInferenceClient(
                # base_url=self._api_url,
                api_key=self._api_key,
                headers={"x-use-cache": "false"}
            )


    def _use_responses_api(self, model_name: str) -> bool:
        """
        Use Responses API for reasoning models like gpt-5.
        Keep gpt-5-chat on Chat Completions.
        """
        m = (model_name or "").lower()
        return m.startswith("gpt-5") and not m.startswith("gpt-5-chat")

    
    def _is_deepseek_reasoner(self, model_name: str) -> bool:
        return (model_name or "").lower() == "deepseek-reasoner"
    
    
    def _is_claude(self, model_name: str) -> bool:
        return (model_name or "").lower().startswith("claude-")
    
    def draw_samples(self, prompt: str, config: config_lib.Config) -> Collection[str]:
        """Returns multiple equation program skeleton hypotheses for the given `prompt`."""
        if config.use_api:
            return self._draw_samples_api(prompt, config)
        else:
            return self._draw_samples_local(prompt, config)

    async def async_draw_single_sample(self, prompt: str, config: config_lib.Config) -> Collection[str]:
        """Returns multiple equation program skeleton hypotheses for the given `prompt`."""
        if config.use_api:
            return await self._async_draw_single_sample_api(prompt, config)
        else:
            raise ValueError


    def _draw_samples_local(self, prompt: str, config: config_lib.Config) -> Collection[str]:    
        raise NotImplementedError


    def _draw_samples_api(self, prompt: str, config: config_lib.Config) -> Collection[str]:
        prompt = '\n'.join([self._instruction_prompt, prompt])
        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]

        async def req():
            while True:
                try:
                    completion = await self.client.chat.completions.create(
                                model=config.api_model, 
                                messages=messages, 
                                max_tokens=1024
                            )
                    response = completion.choices[0].message.content
                    break
                except:
                    continue
            return response
        
        loop = asyncio.new_event_loop()
        tasks = [
            loop.create_task(req()) for _ in range(self._samples_per_prompt)
        ]
        loop.run_until_complete(asyncio.wait(tasks))
        loop.close()
        
        all_samples = []
        for task in tasks:
            response = task.result()
            if self._trim:
                response = _extract_body(response, config)
            all_samples.append(response)
        
        return all_samples

    
    
    async def _async_draw_single_sample_api(self, prompt: str, config: config_lib.Config, timeout=None) -> str:
        prompt = '\n'.join([self._instruction_prompt, prompt])
        chat_messages = [{"role": "user", "content": prompt}]

        reasoning_effort = getattr(config, "reasoning_effort", "medium")
        max_output_tokens = getattr(config, "max_output_tokens", 1024)
        chat_max_tokens = getattr(config, "chat_max_tokens", 200)

        while True:
            try:
                model = config.api_model.lower()

                if "claude" in model:
                    self.client = AsyncAnthropic(
                        api_key="",
                        timeout = 60,
                    )
                    resp = await self.client.messages.create(
                        model=config.api_model,
                        max_tokens=16000,
                        messages=chat_messages,
                    )
                    response_text = resp.content[0].text
                
                # 1) DeepSeek Reasoner (chat completion)
                elif model == "deepseek-reasoner":
                    # kwargs = {"max_tokens": chat_max_tokens}
                    if timeout is not None:
                        kwargs = {"timeout": timeout}

                    completion = await self.client.chat.completions.create(
                        model=config.api_model,
                        messages=chat_messages,
                        timeout = timeout,
                        max_tokens = 2048, #ADDED RECENTLY
                        # **kwargs
                    )
                    # DeepSeek returns both content & reasoning_content
                    choice = completion.choices[0].message
                    text = getattr(choice, "content", "") or ""
                    # Optionally you can inspect reasoning_content if desired
                    reasoning = getattr(choice, "reasoning_content", None)
                    response_text = text

                # 2) OpenAI pure GPT-5 (Responses API)
                elif self._use_responses_api(config.api_model):
                    kwargs = {}
                    if timeout:
                        kwargs["timeout"] = timeout

                    resp = await self.client.responses.create(
                        model=config.api_model,
                        input=chat_messages,
                        reasoning={"effort": reasoning_effort},
                        # max_output_tokens=max_output_tokens,
                        **kwargs
                    )
                    response_text = resp.output_text

                # 3) Any chat model (OpenAI / DeepSeek-chat)
                else:
                    # kwargs = {"max_tokens": chat_max_tokens}
                    # if timeout:
                    #     kwargs["timeout"] = timeout

                    completion = await self.client.chat.completions.create(
                        model=config.api_model,
                        messages=chat_messages,
                        timeout=timeout,
                        # **kwargs
                    )
                    response_text = completion.choices[0].message.content

                if self._trim:
                    response_text = _extract_body(response_text, config)
                return response_text

            except Exception:
                continue




    
    def _do_request(self, content: str) -> str:
        content = content.strip('\n').strip()
        # repeat the prompt for batch inference
        repeat_prompt: int = self._samples_per_prompt if self._batch_inference else 1
        
        data = {
            'prompt': content,
            'repeat_prompt': repeat_prompt,
            'params': {
                'do_sample': True,
                'temperature': 1.0,
                'top_k': 50,
                'top_p': 1.0,
                'add_special_tokens': False,
                'skip_special_tokens': True,
            }
        }
        
        headers = {'Content-Type': 'application/json'}
        response = requests.post(self._local_llm_url, data=json.dumps(data), headers=headers)
        
        if response.status_code == 200:
            response = response.json()["content"]
            
            return response if self._batch_inference else response[0]