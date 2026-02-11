#######################
### GPT5

# MatSci Dataset
python eval.py --dataset matsci --searcher_config configs/pt_ensemble_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/MatSci/EnsembleLlmsr-GPT5/main.txt

python eval.py --dataset matsci --searcher_config configs/pt_tempering_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/MatSci/TemperingLlmsr-GPT5/main.txt

python eval.py --dataset matsci --searcher_config configs/pt_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/MatSci/PTLlmsr-GPT5/main.txt


# Chemistry Dataset
python eval.py --dataset chem_react --searcher_config configs/pt_ensemble_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/ChemReactKinetics/EnsembleLlmsr-GPT5/main.txt

python eval.py --dataset chem_react --searcher_config configs/pt_tempering_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/ChemReactKinetics/TemperingLlmsr-GPT5/main.txt

python eval.py --dataset chem_react --searcher_config configs/pt_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/ChemReactKinetics/PTLlmsr-GPT5/main.txt


# Physics Oscillator Dataset
python eval.py --dataset phys_osc --searcher_config configs/pt_ensemble_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/PhysOscillator/EnsembleLlmsr-GPT5/main.txt

python eval.py --dataset phys_osc --searcher_config configs/pt_tempering_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/PhysOscillator/TemperingLlmsr-GPT5/main.txt

python eval.py --dataset phys_osc --searcher_config configs/pt_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/PhysOscillator/PTLlmsr-GPT5/main.txt


# Biology Dataset
python eval.py --dataset bio_pop_growth --searcher_config configs/pt_ensemble_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/BioPopGrowth/EnsembleLlmsr-GPT5/main.txt

python eval.py --dataset bio_pop_growth --searcher_config configs/pt_tempering_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/BioPopGrowth/TemperingLlmsr-GPT5/main.txt

python eval.py --dataset bio_pop_growth --searcher_config configs/pt_llmsr_gpt5.yaml --port 0 2>&1 | tee ./logs/BioPopGrowth/PTLlmsr-GPT5/main.txt


# MatSci Dataset
python eval.py --dataset matsci --searcher_config configs/pt_ensemble_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/MatSci/EnsembleLlmsr-DeepSeekV3.2/main.txt

python eval.py --dataset matsci --searcher_config configs/pt_tempering_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/MatSci/TemperingLlmsr-DeepSeekV3.2/main.txt

python eval.py --dataset matsci --searcher_config configs/pt_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/MatSci/PTLlmsr-DeepSeekV3.2/main.txt


# Chemistry Dataset
python eval.py --dataset chem_react --searcher_config configs/pt_ensemble_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/ChemReactKinetics/EnsembleLlmsr-DeepSeekV3.2/main.txt

python eval.py --dataset chem_react --searcher_config configs/pt_tempering_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/ChemReactKinetics/TemperingLlmsr-DeepSeekV3.2/main.txt

python eval.py --dataset chem_react --searcher_config configs/pt_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/ChemReactKinetics/PTLlmsr-DeepSeekV3.2/main.txt


# Physics Oscillator Dataset
python eval.py --dataset phys_osc --searcher_config configs/pt_tempering_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/PhysOscillator/TemperingLlmsr-DeepSeekV3.2/main.txt

python eval.py --dataset phys_osc --searcher_config configs/pt_ensemble_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/PhysOscillator/EnsembleLlmsr-DeepSeekV3.2/main.txt

python eval.py --dataset phys_osc --searcher_config configs/pt_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/PhysOscillator/PTLlmsr-DeepSeekV3.2/main.txt


# Biology Dataset
python eval.py --dataset bio_pop_growth --searcher_config configs/pt_ensemble_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/BioPopGrowth/EnsembleLlmsr-DeepSeekV3.2/main.txt

python eval.py --dataset bio_pop_growth --searcher_config configs/pt_tempering_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/BioPopGrowth/TemperingLlmsr-DeepSeekV3.2/main.txt

python eval.py --dataset bio_pop_growth --searcher_config configs/pt_llmsr_deepseek.yaml --port 0 2>&1 | tee ./logs/BioPopGrowth/PTLlmsr-DeepSeekV3.2/main.txt

######
# Qwen3-30B-A3B-Instruct-2507
python eval.py --dataset phys_osc --searcher_config configs/pt_tempering_llmsr_vllm.yaml --port 5000 2>&1 | tee ./logs/PhysOscillator/TemperingLlmsr-Qwen3-30B-A3B-Instruct-2507/main.txt

python eval.py --dataset phys_osc --searcher_config configs/pt_ensemble_llmsr_vllm.yaml --port 5000 2>&1 | tee ./logs/PhysOscillator/EnsembleLlmsr-Qwen3-30B-A3B-Instruct-2507/main.txt

python eval.py --dataset phys_osc --searcher_config configs/pt_llmsr_vllm.yaml --port 5000 2>&1 | tee ./logs/PhysOscillator/PTLlmsr-Qwen3-30B-A3B-Instruct-2507/main.txt



python eval.py --dataset bio_pop_growth --searcher_config configs/pt_llmsr_vllm.yaml --port 5000 2>&1 | tee ./logs/BioPopGrowth/PTLlmsr-Qwen3-30B-A3B-Instruct-2507/main.txt

python eval.py --dataset bio_pop_growth --searcher_config configs/pt_ensemble_llmsr_vllm.yaml --port 5000 2>&1 | tee ./logs/BioPopGrowth/EnsembleLlmsr-Qwen3-30B-A3B-Instruct-2507/main.txt

python eval.py --dataset bio_pop_growth --searcher_config configs/llmsr_vllm.yaml --port 5000




python eval.py --dataset phys_osc --searcher_config configs/pt_llmsr_vllm.yaml --port 5000


python eval.py --dataset phys_osc --searcher_config configs/pt_llmsr_deepseekr1.yaml --port 0



python eval.py --dataset phys_osc --searcher_config configs/pt_llmsr_gpt5chat.yaml --port 0