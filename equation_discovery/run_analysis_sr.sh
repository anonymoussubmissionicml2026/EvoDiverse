python run_multi_method_analysis.py


python run_diversity_analysis.py \
    --method1_dir symbolicreg/logs/BioPopGrowth/AllSwapLlmsr-DeepSeekV3.2/{time here} \
    --method2_dir symbolicreg/logs/BioPopGrowth/PTLlmsr-DeepSeekV3.2/{time here} \
    --method1_name AllSwapLlmsr \
    --method2_name PTLlmsr \
    --output_dir symbolicreg/logs/BioPopGrowth/diversity_analysis/AllSwapLlmsr_vs_PTLlmsr \
    --problem_names BPG0 \
    --top_n 10




python run_diversity_analysis.py \
    --output_dir symbolicreg/logs/BioPopGrowth/diversity_analysis/PTLlmsr_vs_AllBaselines \
    --problem_names BPG0 \
    --top_n 10



