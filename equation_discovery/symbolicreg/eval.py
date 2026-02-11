import os
import sys
import json
import yaml

from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime
from argparse import ArgumentParser, Namespace

import pandas as pd

from bench.datamodules.feynman import FeynmanDataModule, TransformedFeynmanDataModule
from bench.datamodules.synth import MatSciDataModule, ChemReactKineticsDataModule, PhysOscilDataModule, BioPopGrowthDataModule
from bench.pipelines.base import EvaluationPipeline



load_dotenv()

parser = ArgumentParser()
parser.add_argument('--searcher_config', type=str, required=True)
parser.add_argument('--dataset', type=str, default="feynman")
parser.add_argument('--from_to', nargs=2, required=False, default=None)
parser.add_argument('--resume_from', type=str, default=None)
parser.add_argument('--port', type=int, default=10001)
parser.add_argument('--num_processes', type=int, required=False, default=None)
parser.add_argument('--problem_name', type=str, default=None)
parser.add_argument('--process_id', type=int, required=False, default=None)
args = parser.parse_args()

now = datetime.now()
now_str = now.strftime("%m-%d-%Y_%H-%M-%S-%f")

if args.num_processes is not None:
    assert args.process_id is not None and args.process_id < args.num_processes

if args.dataset == "feynman":
    # pipeline = FeynmanPipeline(
    #     eq_info_path = "datasets/feynman/FeynmanEquations.csv",
    #     units_path = "datasets/feynman/units.csv",
    #     num_samples = 100_000,
    # )
    # pipeline.setup(42)

    dm = FeynmanDataModule()
    dm.setup()
elif args.dataset == "inv_feynman":
    # pipeline = InvFeynmanPipeline(
    #     eq_info_path = "datasets/feynman/FeynmanEquations.csv",
    #     units_path = "datasets/feynman/units.csv",
    #     num_samples = 100_000,
    # )
    # pipeline.setup(42)

    dm = TransformedFeynmanDataModule()
    dm.setup()
elif args.dataset == "srsd":
    # pipeline = SRSDPipeline(
    #     eq_info_path="datasets/srsd/srsd-feynman_eq_info.json",
    #     data_folder_path="datasets/srsd/srsd-feynman_all",
    # )
    # pipeline.setup()
    pass
elif args.dataset == "invsrsd":
    # pipeline = InvSRSDPipeline(
    #     eq_info_path="datasets/srsd/srsd-feynman_eq_info.json",
    #     data_folder_path="datasets/srsd/srsd-feynman_all",
    # )
    pass
elif args.dataset == "matsci":
    dm = MatSciDataModule("datasets/matsci-ss-01142025_split")
    dm.setup()
elif args.dataset == "chem_react":
    dm = ChemReactKineticsDataModule("datasets/chem-react-kinetics_01142025_split")
    dm.setup()
elif args.dataset == "phys_osc":
    dm = PhysOscilDataModule("datasets/phys-oscillator-01142025_split")
    dm.setup()
elif args.dataset == "bio_pop_growth":
    dm = BioPopGrowthDataModule("datasets/bio-pop-growth-01142025_split")
    dm.setup()
else:
    raise ValueError

# pipeline = SimplePipeline()

# pipeline.problems = pipeline.problems[:1]
# print(dm.problems[0])

with open(args.searcher_config) as f:
    searcher_cfg = yaml.safe_load(f)
searcher_cfg = Namespace(**searcher_cfg)

if searcher_cfg.api_type == "hfinf":
    api_key = os.environ['HFINF_API_KEY']
elif searcher_cfg.api_type == "vllm":
    api_key = os.environ['VLLM_API_KEY']
    searcher_cfg.api_url = searcher_cfg.api_url.format(args.port)
elif searcher_cfg.api_type == "openai":
    api_key = os.environ['OPENAI_API_KEY']
elif searcher_cfg.api_type == "deepseek":
    api_key = os.environ['DEEPSEEK_API_KEY']
else:
    api_key = None

pipeline = EvaluationPipeline()

if searcher_cfg.class_name == 'LLMSRSearcher':
    sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
    from methods.llmsr.searcher import LLMSRSearcher
    from methods.llmsr import config, sampler
    os.environ["LLM_SR_SERVER_PORT"] = str(args.port)
    
    exp_conf = config.ExperienceBufferConfig(
        num_islands=searcher_cfg.num_islands
    )
    cfg = config.Config(
        experience_buffer=exp_conf,
        use_api = searcher_cfg.api_type != 'local', 
        api_model = searcher_cfg.api_model,
        samples_per_prompt = searcher_cfg.samples_per_prompt,
    )
    sampler_class = lambda samples_per_prompt: sampler.LocalLLM(
        samples_per_prompt=samples_per_prompt,
        local_llm_url=f"http://127.0.0.1:{args.port}/completions",
        api_url=searcher_cfg.api_url,
        api_key=api_key,
    )
    searcher = LLMSRSearcher(searcher_cfg.name,
                            cfg, 
                            sampler_class,
                            global_max_sample_num=searcher_cfg.global_max_sample_num, 
                            log_path=f"logs/llmsr_runs/{dm.name}/{now_str}")

elif searcher_cfg.class_name == 'PTLLMSRSearcher':
    # Parallel Tempering LLMSR Searcher
    sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
    from methods.llmsr.searcher import PTLLMSRSearcher
    from methods.llmsr import config, sampler
    os.environ["LLM_SR_SERVER_PORT"] = str(args.port)
    
    # Get PT-specific parameters from config (with defaults)
    pool_temperatures = tuple(getattr(searcher_cfg, 'pool_temperatures', [10.0, 1.0]))
    migration_size = getattr(searcher_cfg, 'migration_size', 30)
    migration_interval = getattr(searcher_cfg, 'migration_interval', 50)
    population_size = getattr(searcher_cfg, 'population_size', 100)
    num_islands = getattr(searcher_cfg, 'num_islands', 1)  # Default to 1 for PT mode
    
    # Create PT Experience Buffer config
    pt_exp_conf = config.PTExperienceBufferConfig(
        num_islands=num_islands,
        population_size=population_size,
        pool_temperatures=pool_temperatures,
        migration_size=migration_size,
        migration_interval=migration_interval,
    )
    
    # Create PT Config
    pt_cfg = config.PTConfig(
        experience_buffer=pt_exp_conf,
        use_api=searcher_cfg.api_type != 'local',
        api_model=searcher_cfg.api_model,
        samples_per_prompt=searcher_cfg.samples_per_prompt,
    )
    
    sampler_class = lambda samples_per_prompt: sampler.LocalLLM(
        samples_per_prompt=samples_per_prompt,
        local_llm_url=f"http://127.0.0.1:{args.port}/completions",
        api_url=searcher_cfg.api_url,
        api_key=api_key,
    )
    
    searcher = PTLLMSRSearcher(
        name=searcher_cfg.name,
        cfg=pt_cfg,
        SamplerClass=sampler_class,
        global_max_sample_num=searcher_cfg.global_max_sample_num,
        log_path=f"logs/pt_llmsr_runs/{dm.name}/{now_str}",
        pool_temperatures=pool_temperatures,
        migration_size=migration_size,
        migration_interval=migration_interval,
        population_size=population_size,
    )

elif searcher_cfg.class_name == 'EnsembleLLMSRSearcher':
    # Ensemble LLMSR Searcher (baseline - independent pools without migration)
    sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
    from methods.llmsr.searcher import EnsembleLLMSRSearcher
    from methods.llmsr import config, sampler
    os.environ["LLM_SR_SERVER_PORT"] = str(args.port)
    
    # Get Ensemble-specific parameters from config (with defaults)
    pool_temperatures = tuple(getattr(searcher_cfg, 'pool_temperatures', [10.0, 1.0]))
    population_size = getattr(searcher_cfg, 'population_size', 100)
    num_islands = getattr(searcher_cfg, 'num_islands', 1)
    
    # Create Ensemble Experience Buffer config (no migration parameters)
    ensemble_exp_conf = config.EnsembleExperienceBufferConfig(
        num_islands=num_islands,
        population_size=population_size,
        pool_temperatures=pool_temperatures,
    )
    
    # Create Ensemble Config
    ensemble_cfg = config.EnsembleConfig(
        experience_buffer=ensemble_exp_conf,
        use_api=searcher_cfg.api_type != 'local',
        api_model=searcher_cfg.api_model,
        samples_per_prompt=searcher_cfg.samples_per_prompt,
    )
    
    sampler_class = lambda samples_per_prompt: sampler.LocalLLM(
        samples_per_prompt=samples_per_prompt,
        local_llm_url=f"http://127.0.0.1:{args.port}/completions",
        api_url=searcher_cfg.api_url,
        api_key=api_key,
    )
    
    searcher = EnsembleLLMSRSearcher(
        name=searcher_cfg.name,
        cfg=ensemble_cfg,
        SamplerClass=sampler_class,
        global_max_sample_num=searcher_cfg.global_max_sample_num,
        log_path=f"logs/ensemble_llmsr_runs/{dm.name}/{now_str}",
        pool_temperatures=pool_temperatures,
        population_size=population_size,
    )

elif searcher_cfg.class_name == 'TemperingLLMSRSearcher':
    # Tempering LLMSR Searcher (baseline - single pool at high temperature)
    sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
    from methods.llmsr.searcher import TemperingLLMSRSearcher
    from methods.llmsr import config, sampler
    os.environ["LLM_SR_SERVER_PORT"] = str(args.port)
    
    # Get Tempering-specific parameters from config (with defaults)
    pool_temperature = getattr(searcher_cfg, 'pool_temperature', 1.0)
    population_size = getattr(searcher_cfg, 'population_size', 100)
    num_islands = getattr(searcher_cfg, 'num_islands', 1)
    
    # Create Tempering Experience Buffer config (single pool)
    tempering_exp_conf = config.TemperingExperienceBufferConfig(
        num_islands=num_islands,
        population_size=population_size,
        pool_temperature=pool_temperature,
    )
    
    # Create Tempering Config
    tempering_cfg = config.TemperingConfig(
        experience_buffer=tempering_exp_conf,
        use_api=searcher_cfg.api_type != 'local',
        api_model=searcher_cfg.api_model,
        samples_per_prompt=searcher_cfg.samples_per_prompt,
    )
    
    sampler_class = lambda samples_per_prompt: sampler.LocalLLM(
        samples_per_prompt=samples_per_prompt,
        local_llm_url=f"http://127.0.0.1:{args.port}/completions",
        api_url=searcher_cfg.api_url,
        api_key=api_key,
    )
    
    searcher = TemperingLLMSRSearcher(
        name=searcher_cfg.name,
        cfg=tempering_cfg,
        SamplerClass=sampler_class,
        global_max_sample_num=searcher_cfg.global_max_sample_num,
        log_path=f"logs/tempering_llmsr_runs/{dm.name}/{now_str}",
        pool_temperature=pool_temperature,
        population_size=population_size,
    )

elif searcher_cfg.class_name == 'PySR':
    from bench.searchers.pysr import PySRSearcher
    searcher = PySRSearcher(niterations=40, tempdir=f"logs/pysr_runs/{now_str}")
elif searcher_cfg.class_name == 'LasrSearcher':
    sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
    from methods.lasr.searcher import LasrSearcher
    if searcher_cfg.api_type == "vllm":
        searcher_cfg.model_url = searcher_cfg.model_url.format(args.port)

    searcher = LasrSearcher(
        name=searcher_cfg.name,
        api_key=api_key,
        model=searcher_cfg.api_model,
        model_url=searcher_cfg.model_url,
        prompts_path='methods/lasr/prompts/',
        log_path='tmp',

        num_iterations=searcher_cfg.num_iterations,
        num_populations=searcher_cfg.num_populations,
        llm_weight=searcher_cfg.llm_weight,
        early_stopping_condition=searcher_cfg.early_stopping_condition,
        max_num_samples=searcher_cfg.max_num_samples,
    )
    # raise ValueError
else:
    raise ValueError


if args.resume_from is None:
    output_path = Path(f"logs/{dm.name}/{searcher}/{now_str}")
    output_path.mkdir(parents=True, exist_ok=True)
else:
    output_path = Path(args.resume_from)
searcher_log_path = output_path / "search_logs"
searcher_log_path.mkdir(exist_ok=True, parents=True)
searcher.log_path = str(searcher_log_path)

problems = dm.problems
# print(f"Total number of problems: {len(problems)}")
problems = dm.problems
if args.problem_name is not None:
    problems = list(filter(lambda p: p.equation_idx == args.problem_name, problems))
print(f"Total number of problems: {len(problems)}")

if args.num_processes is not None:
    problems = [p for i, p in enumerate(problems) if (i % args.num_processes) == args.process_id]

result_file_subfix = ""
if args.process_id is not None:
    result_file_subfix = f"_{args.process_id}_{args.num_processes}"
print("result_file_subfix:", result_file_subfix)
pipeline.evaluate_problems(problems, 
                           searcher, 
                           output_path, 
                           result_file_subfix=result_file_subfix)