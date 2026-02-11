#!/usr/bin/env python3
"""
Quick-run script for buffer diversity analysis on BioPopGrowth experiments.
Run this script directly to compare multiple methods (AllSwapLlmsr, PTLlmsr, EnsembleLlmsr, TemperingLlmsr).

This script analyzes programs from buffer snapshots:
1. All programs in buffer - overall diversity
2. Programs per pool - per-temperature diversity
3. Top 10/100 programs - elite diversity
4. Generates comparison tables between all methods

Usage:
    python run_diversity_analysis.py
"""

import os
import sys
import argparse

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.diversity_analysis import run_multi_method_analysis, AnalysisConfig

# ============================================================================
# Configuration - All methods to compare
# ============================================================================

BASE_LOG_DIR = "logs/BioPopGrowth"

# Define all methods with their directories and display names
METHODS = {
    'AllSwapLlmsr': os.path.join(BASE_LOG_DIR, "AllSwapLlmsr-DeepSeekV3.2/01-22-2026_04-37-32-726759"),
    'PTLlmsr': os.path.join(BASE_LOG_DIR, "PTLlmsr-DeepSeekV3.2/01-22-2026_02-26-46-855546"),
    'EnsembleLlmsr': os.path.join(BASE_LOG_DIR, "EnsembleLlmsr-DeepSeekV3.2/01-22-2026_20-19-23-100255"),
    'TemperingLlmsr': os.path.join(BASE_LOG_DIR, "TemperingLlmsr-DeepSeekV3.2/01-22-2026_20-41-55-400674"),
}

# Method colors for visualization
METHOD_COLORS = {
    'AllSwapLlmsr': ['#1f77b4', '#aec7e8'],      # Blue shades
    'PTLlmsr': ['#ff7f0e', '#ffbb78'],           # Orange shades
    'EnsembleLlmsr': ['#2ca02c', '#98df8a'],     # Green shades
    'TemperingLlmsr': ['#d62728', '#ff9896'],    # Red shades
}

# Output directory
OUTPUT_DIR = os.path.join(BASE_LOG_DIR, "multi_method_analysis")

# Problem names to analyze
PROBLEM_NAMES = ["BPG0", "BPG1", "BPG2", "BPG3"]

# Final step for comparison
FINAL_STEP = 1000

# Steps to sample for diversity over time analysis
SAMPLE_STEPS = list(range(50, 1001, 50))


def main():
    parser = argparse.ArgumentParser(
        description='Run buffer diversity analysis comparing multiple methods'
    )
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR,
                       help='Output directory for results and plots')
    parser.add_argument('--problem_names', type=str, nargs='+', default=PROBLEM_NAMES,
                       help='Problem names to analyze (e.g., BPG0 BPG1 BPG2 BPG3)')
    parser.add_argument('--final_step', type=int, default=FINAL_STEP,
                       help=f'Final step for comparison (default: {FINAL_STEP})')
    parser.add_argument('--sample_interval', type=int, default=50,
                       help='Interval between sample steps for time analysis')
    parser.add_argument('--embedding_types', type=str, nargs='+',
                       default=['sentence_transformer'],
                       help='Embedding types to use (sentence_transformer, codebert, hash)')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("MULTI-METHOD DIVERSITY ANALYSIS CONFIGURATION")
    print("=" * 70)
    print(f"Methods to compare:")
    for name, path in METHODS.items():
        exists = "✓" if os.path.exists(path) else "✗"
        print(f"  [{exists}] {name}: {path}")
    print(f"\nOutput Directory: {args.output_dir}")
    print(f"Problem Names: {args.problem_names}")
    print(f"Final Step: {args.final_step}")
    print(f"Sample Interval: {args.sample_interval}")
    print(f"Embedding Types: {args.embedding_types}")
    print("=" * 70)
    
    # Create configuration
    config = AnalysisConfig()
    config.final_step = args.final_step
    config.problem_names = args.problem_names
    config.sample_steps = list(range(args.sample_interval, args.final_step + 1, args.sample_interval))
    
    # Run analysis with all methods
    run_multi_method_analysis(
        methods=METHODS,
        method_colors=METHOD_COLORS,
        output_dir=args.output_dir,
        problem_names=args.problem_names,
        config=config,
        embedding_types=args.embedding_types
    )
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print(f"Results saved to: {args.output_dir}")
    print("")
    print("Generated outputs:")
    print(f"  - FINAL_REPORT.md : Comprehensive comparison across all methods")
    print(f"  - [EmbedderName]/[problem]/ : Per-embedder, per-problem visualizations")
    print(f"    - combined_all_methods.png : All methods PCA/t-SNE")
    print(f"    - embeddings_by_score.png : Score-colored embeddings")
    print("=" * 70)


if __name__ == '__main__':
    main()
