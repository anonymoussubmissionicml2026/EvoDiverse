#!/usr/bin/env python3
"""
Diversity Analysis for LLMSR and PT-LLMSR Sample Programs.

This script computes and visualizes diversity metrics based on:
1. Score distribution (entropy, uniformness)
2. Code embedding space distances (using code embedding models)

Features:
- Clean code to extract core logic/math (remove docstrings/comments)
- PCA and t-SNE visualization with same mapping for both methods
- Diversity metrics over iterations
- Multi-problem comparison plots

Usage:
    python diversity_analysis.py --llmsr_dir <path> --ptllmsr_dir <path> --output_dir <path>
"""

import os
import re
import json
import glob
import argparse
import ast
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import entropy
from scipy.spatial.distance import pdist, squareform, cdist
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Try to import seaborn (optional, for nicer styling)
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

# Set up matplotlib style
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    try:
        plt.style.use('seaborn-whitegrid')
    except OSError:
        pass  # Use default style

plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.family'] = 'DejaVu Sans'

# Try to import sentence transformers for code embedding
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    print("Warning: sentence-transformers not installed. Using simple hashing for diversity.")

# Try to import transformers for CodeBERT
try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class AnalysisConfig:
    """Configuration for diversity analysis."""
    # Steps to sample for analysis (to reduce computation)
    sample_steps: List[int] = field(default_factory=lambda: list(range(0, 1001, 50)))
    # Final step for comparison
    final_step: int = 1000
    # Embedding model
    embedding_model: str = 'all-MiniLM-L6-v2'
    # Colors for methods
    method_colors: Dict[str, str] = field(default_factory=lambda: {
        'PT-LLMSR': '#E74C3C',  # Red
        'EnsembleLLMSR': '#3498DB',  # Blue
    })
    # Colors for pools (if applicable)
    pool_colors: List[str] = field(default_factory=lambda: [
        '#1ABC9C', '#9B59B6', '#F39C12', '#E91E63',
        '#00BCD4', '#8BC34A', '#FF5722', '#607D8B'
    ])
    # Problem names
    problem_names: List[str] = field(default_factory=lambda: ['BPG0', 'BPG1', 'BPG2', 'BPG3'])


# ============================================================================
# Data Loading Functions
# ============================================================================

def load_sample_file(filepath: str) -> Dict[str, Any]:
    """Load a single sample JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_step_from_filename(filepath: str) -> int:
    """Extract step number from sample filename."""
    match = re.search(r'samples_(\d+)\.json', filepath)
    if match:
        return int(match.group(1))
    return -1


def find_sample_files(log_dir: str, problem_name: str) -> List[str]:
    """Find all sample files in a log directory for a specific problem."""
    pattern = os.path.join(log_dir, f'**/{problem_name}/samples/samples_*.json')
    files = glob.glob(pattern, recursive=True)
    # Sort numerically by step number
    return sorted(files, key=lambda x: extract_step_from_filename(x))


def find_latest_run_dir(base_dir: str) -> Optional[str]:
    """Find the most recent run directory (by timestamp in name)."""
    if not os.path.exists(base_dir):
        return None
    
    subdirs = [d for d in os.listdir(base_dir) 
               if os.path.isdir(os.path.join(base_dir, d)) and d[0].isdigit()]
    
    if not subdirs:
        return None
    
    # Sort by directory name (timestamp format)
    subdirs.sort(reverse=True)
    return os.path.join(base_dir, subdirs[0])


def load_samples_at_steps(
    log_dir: str,
    problem_name: str,
    steps: Optional[List[int]] = None
) -> Dict[int, Dict[str, Any]]:
    """Load samples at specific steps."""
    sample_files = find_sample_files(log_dir, problem_name)
    
    samples_by_step = {}
    for filepath in sample_files:
        step = extract_step_from_filename(filepath)
        if step < 0:
            continue
        if steps is not None and step not in steps:
            continue
        
        try:
            sample = load_sample_file(filepath)
            sample['filepath'] = filepath
            sample['step'] = step
            samples_by_step[step] = sample
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
    
    return samples_by_step


# ============================================================================
# Code Preprocessing - Extract Core Logic
# ============================================================================

def remove_docstrings_and_comments(code: str) -> str:
    """
    Remove docstrings and comments from code, keeping only core logic.
    This extracts the mathematical/logical essence of the function.
    """
    # Remove triple-quoted docstrings (both ''' and """)
    code = re.sub(r'"""[\s\S]*?"""', '', code)
    code = re.sub(r"'''[\s\S]*?'''", '', code)
    
    # Remove single-line comments
    code = re.sub(r'#.*$', '', code, flags=re.MULTILINE)
    
    # Remove empty lines and extra whitespace
    lines = [line.strip() for line in code.split('\n') if line.strip()]
    
    return '\n'.join(lines)


def extract_core_logic(code: str) -> str:
    """
    Extract the core mathematical/logical operations from code.
    Focuses on assignments, computations, and return statements.
    """
    cleaned = remove_docstrings_and_comments(code)
    
    # Find lines with actual computations
    core_lines = []
    for line in cleaned.split('\n'):
        line = line.strip()
        if not line:
            continue
        
        # Skip function definition line
        if line.startswith('def '):
            continue
        
        # Skip import statements (shouldn't be in function body, but just in case)
        if line.startswith('import ') or line.startswith('from '):
            continue
        
        # Keep: assignments, return statements, and mathematical operations
        core_lines.append(line)
    
    return '\n'.join(core_lines)


def normalize_code_for_embedding(code: str) -> str:
    """
    Normalize code for embedding - extract core logic and standardize.
    """
    core = extract_core_logic(code)
    
    # Remove extra whitespace
    core = re.sub(r'\s+', ' ', core)
    
    # Remove parameter extraction boilerplate (common pattern)
    # e.g., "r0 = params[0]" -> keep only the variable name and index
    
    return core.strip()


def extract_mathematical_expressions(code: str) -> List[str]:
    """
    Extract mathematical expressions from code.
    Useful for comparing the actual mathematical content.
    """
    cleaned = remove_docstrings_and_comments(code)
    
    expressions = []
    for line in cleaned.split('\n'):
        line = line.strip()
        
        # Look for assignments with mathematical operations
        if '=' in line and not line.startswith('def '):
            # Get right-hand side of assignment
            parts = line.split('=', 1)
            if len(parts) == 2:
                rhs = parts[1].strip()
                # Check if it contains math operations
                if any(op in rhs for op in ['+', '-', '*', '/', '**', 'np.', 'exp', 'log', 'sin', 'cos']):
                    expressions.append(rhs)
        
        # Look for return statements
        if line.startswith('return '):
            expr = line[7:].strip()
            expressions.append(expr)
    
    return expressions


# ============================================================================
# Score-based Diversity Metrics
# ============================================================================

def compute_score_entropy(scores: List[float], num_bins: int = 20) -> float:
    """
    Compute entropy of score distribution.
    Higher entropy = more uniform/diverse distribution.
    """
    if len(scores) < 2:
        return 0.0
    
    # Filter out None/NaN values
    valid_scores = [s for s in scores if s is not None and np.isfinite(s)]
    if len(valid_scores) < 2:
        return 0.0
    
    # Create histogram
    hist, _ = np.histogram(valid_scores, bins=num_bins, density=True)
    
    # Add small epsilon to avoid log(0)
    hist = hist + 1e-10
    hist = hist / hist.sum()
    
    return entropy(hist)


def compute_score_metrics(scores: List[float]) -> Dict[str, float]:
    """Compute comprehensive score-based metrics."""
    valid_scores = [s for s in scores if s is not None and np.isfinite(s)]
    
    if len(valid_scores) < 2:
        return {
            'entropy': 0.0,
            'mean': 0.0,
            'std': 0.0,
            'min': 0.0,
            'max': 0.0,
            'range': 0.0,
            'num_valid': len(valid_scores)
        }
    
    return {
        'entropy': compute_score_entropy(valid_scores),
        'mean': float(np.mean(valid_scores)),
        'std': float(np.std(valid_scores)),
        'min': float(np.min(valid_scores)),
        'max': float(np.max(valid_scores)),
        'range': float(np.max(valid_scores) - np.min(valid_scores)),
        'num_valid': len(valid_scores)
    }


# ============================================================================
# Embedding-based Diversity Metrics
# ============================================================================

class CodeEmbedder:
    """Code embedding using pre-trained models."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = None
        self.use_sentence_transformer = False
        
        if HAS_SENTENCE_TRANSFORMERS:
            try:
                self.model = SentenceTransformer(model_name)
                self.use_sentence_transformer = True
                print(f"Using SentenceTransformer ({model_name})")
            except Exception as e:
                print(f"Failed to load SentenceTransformer: {e}")
        
        if self.model is None and HAS_TRANSFORMERS:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained('microsoft/codebert-base')
                self.model = AutoModel.from_pretrained('microsoft/codebert-base')
                self.model.eval()
                print("Using CodeBERT for embeddings")
            except Exception as e:
                print(f"Failed to load CodeBERT: {e}")
        
        if self.model is None:
            print("No embedding models available. Using hash-based embeddings.")
    
    def embed_code(self, code: str) -> np.ndarray:
        """Generate embedding for a single code snippet."""
        normalized = normalize_code_for_embedding(code)
        
        if self.model is None:
            return self._hash_embedding(normalized)
        
        if self.use_sentence_transformer:
            return self.model.encode(normalized, convert_to_numpy=True)
        else:
            # Use CodeBERT
            inputs = self.tokenizer(
                normalized,
                return_tensors='pt',
                truncation=True,
                max_length=512,
                padding='max_length'
            )
            with torch.no_grad():
                outputs = self.model(**inputs)
                embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
            return embedding
    
    def embed_codes(self, codes: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for multiple code snippets."""
        if not codes:
            return np.array([])
        
        if self.model is None:
            return np.array([self._hash_embedding(normalize_code_for_embedding(c)) for c in codes])
        
        if self.use_sentence_transformer:
            normalized = [normalize_code_for_embedding(c) for c in codes]
            return self.model.encode(normalized, convert_to_numpy=True, batch_size=batch_size)
        else:
            embeddings = []
            for code in codes:
                embeddings.append(self.embed_code(code))
            return np.array(embeddings)
    
    def _hash_embedding(self, code: str, dim: int = 128) -> np.ndarray:
        """Simple hash-based embedding as fallback."""
        embedding = np.zeros(dim)
        for i in range(len(code) - 2):
            ngram = code[i:i+3]
            idx = hash(ngram) % dim
            embedding[idx] += 1
        
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding


def compute_embedding_diversity(
    embeddings: np.ndarray,
    metric: str = 'cosine'
) -> Dict[str, float]:
    """
    Compute diversity metrics based on embeddings in high-dimensional space.
    """
    if len(embeddings) < 2:
        return {
            'mean_pairwise_distance': 0.0,
            'min_pairwise_distance': 0.0,
            'max_pairwise_distance': 0.0,
            'std_pairwise_distance': 0.0,
            'coverage_radius': 0.0,
            'num_embeddings': len(embeddings)
        }
    
    # Compute pairwise distances
    distances = pdist(embeddings, metric=metric)
    
    # Compute center and distances to center
    center = np.mean(embeddings, axis=0)
    distances_to_center = np.linalg.norm(embeddings - center, axis=1)
    
    return {
        'mean_pairwise_distance': float(np.mean(distances)),
        'min_pairwise_distance': float(np.min(distances)),
        'max_pairwise_distance': float(np.max(distances)),
        'std_pairwise_distance': float(np.std(distances)),
        'coverage_radius': float(np.max(distances_to_center)),
        'num_embeddings': len(embeddings)
    }


# ============================================================================
# Visualization Functions
# ============================================================================

def compute_joint_pca(
    embeddings_dict: Dict[str, np.ndarray],
    n_components: int = 2
) -> Tuple[Dict[str, np.ndarray], PCA]:
    """
    Compute PCA on combined embeddings from all methods.
    Returns transformed embeddings for each method using the same PCA.
    """
    # Combine all embeddings
    all_embeddings = []
    method_indices = {}
    start_idx = 0
    
    for method, embs in embeddings_dict.items():
        if len(embs) > 0:
            all_embeddings.append(embs)
            method_indices[method] = (start_idx, start_idx + len(embs))
            start_idx += len(embs)
    
    if not all_embeddings:
        return {}, None
    
    combined = np.vstack(all_embeddings)
    
    # Fit PCA on combined data
    pca = PCA(n_components=n_components, random_state=42)
    transformed = pca.fit_transform(combined)
    
    # Split back to methods
    result = {}
    for method, (start, end) in method_indices.items():
        result[method] = transformed[start:end]
    
    return result, pca


def compute_joint_tsne(
    embeddings_dict: Dict[str, np.ndarray],
    n_components: int = 2,
    perplexity: int = 30
) -> Dict[str, np.ndarray]:
    """
    Compute t-SNE on combined embeddings from all methods.
    Returns transformed embeddings for each method using the same t-SNE mapping.
    """
    # Combine all embeddings
    all_embeddings = []
    method_indices = {}
    start_idx = 0
    
    for method, embs in embeddings_dict.items():
        if len(embs) > 0:
            all_embeddings.append(embs)
            method_indices[method] = (start_idx, start_idx + len(embs))
            start_idx += len(embs)
    
    if not all_embeddings:
        return {}
    
    combined = np.vstack(all_embeddings)
    
    # Adjust perplexity if needed
    n_samples = len(combined)
    actual_perplexity = min(perplexity, n_samples - 1)
    
    if actual_perplexity < 5:
        print(f"Warning: Not enough samples ({n_samples}) for t-SNE")
        return {}
    
    # Fit t-SNE on combined data
    tsne = TSNE(n_components=n_components, perplexity=actual_perplexity, 
                random_state=42, max_iter=1000)
    transformed = tsne.fit_transform(combined)
    
    # Split back to methods
    result = {}
    for method, (start, end) in method_indices.items():
        result[method] = transformed[start:end]
    
    return result


def plot_embeddings_comparison(
    embeddings_pca: Dict[str, np.ndarray],
    embeddings_tsne: Dict[str, np.ndarray],
    scores_dict: Dict[str, List[float]],
    method_colors: Dict[str, str],
    title: str,
    output_path: str
):
    """
    Plot PCA and t-SNE embeddings for both methods in the same plot.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # PCA plot
    ax1 = axes[0]
    for method, embs in embeddings_pca.items():
        if len(embs) > 0:
            color = method_colors.get(method, '#666666')
            scores = scores_dict.get(method, [])
            
            # Plot points
            scatter = ax1.scatter(
                embs[:, 0], embs[:, 1],
                c=color, label=method,
                alpha=0.6, s=50, edgecolors='white', linewidths=0.5
            )
    
    ax1.set_xlabel('PC1', fontsize=12)
    ax1.set_ylabel('PC2', fontsize=12)
    ax1.set_title(f'{title} - PCA', fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # t-SNE plot
    ax2 = axes[1]
    for method, embs in embeddings_tsne.items():
        if len(embs) > 0:
            color = method_colors.get(method, '#666666')
            
            scatter = ax2.scatter(
                embs[:, 0], embs[:, 1],
                c=color, label=method,
                alpha=0.6, s=50, edgecolors='white', linewidths=0.5
            )
    
    ax2.set_xlabel('t-SNE 1', fontsize=12)
    ax2.set_ylabel('t-SNE 2', fontsize=12)
    ax2.set_title(f'{title} - t-SNE', fontsize=14, fontweight='bold')
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved embedding comparison to {output_path}")


def plot_embeddings_with_scores(
    embeddings_pca: Dict[str, np.ndarray],
    embeddings_tsne: Dict[str, np.ndarray],
    scores_dict: Dict[str, List[float]],
    method_colors: Dict[str, str],
    title: str,
    output_path: str
):
    """
    Plot embeddings colored by both method and score.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    # PCA by method
    ax1 = axes[0, 0]
    for method, embs in embeddings_pca.items():
        if len(embs) > 0:
            color = method_colors.get(method, '#666666')
            ax1.scatter(embs[:, 0], embs[:, 1], c=color, label=method,
                       alpha=0.6, s=50, edgecolors='white', linewidths=0.5)
    
    ax1.set_xlabel('PC1', fontsize=11)
    ax1.set_ylabel('PC2', fontsize=11)
    ax1.set_title('PCA - By Method', fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # PCA by score
    ax2 = axes[0, 1]
    all_scores = []
    all_pca = []
    for method, embs in embeddings_pca.items():
        scores = scores_dict.get(method, [None] * len(embs))
        for i, s in enumerate(scores):
            if s is not None and np.isfinite(s) and i < len(embs):
                all_scores.append(s)
                all_pca.append(embs[i])
    
    if all_pca:
        all_pca = np.array(all_pca)
        scatter = ax2.scatter(all_pca[:, 0], all_pca[:, 1], c=all_scores,
                             cmap='viridis', alpha=0.7, s=50, 
                             edgecolors='white', linewidths=0.5)
        plt.colorbar(scatter, ax=ax2, label='Score')
    
    ax2.set_xlabel('PC1', fontsize=11)
    ax2.set_ylabel('PC2', fontsize=11)
    ax2.set_title('PCA - By Score', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # t-SNE by method
    ax3 = axes[1, 0]
    for method, embs in embeddings_tsne.items():
        if len(embs) > 0:
            color = method_colors.get(method, '#666666')
            ax3.scatter(embs[:, 0], embs[:, 1], c=color, label=method,
                       alpha=0.6, s=50, edgecolors='white', linewidths=0.5)
    
    ax3.set_xlabel('t-SNE 1', fontsize=11)
    ax3.set_ylabel('t-SNE 2', fontsize=11)
    ax3.set_title('t-SNE - By Method', fontsize=13, fontweight='bold')
    ax3.legend(loc='best', fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # t-SNE by score
    ax4 = axes[1, 1]
    all_scores = []
    all_tsne = []
    for method, embs in embeddings_tsne.items():
        scores = scores_dict.get(method, [None] * len(embs))
        for i, s in enumerate(scores):
            if s is not None and np.isfinite(s) and i < len(embs):
                all_scores.append(s)
                all_tsne.append(embs[i])
    
    if all_tsne:
        all_tsne = np.array(all_tsne)
        scatter = ax4.scatter(all_tsne[:, 0], all_tsne[:, 1], c=all_scores,
                             cmap='viridis', alpha=0.7, s=50,
                             edgecolors='white', linewidths=0.5)
        plt.colorbar(scatter, ax=ax4, label='Score')
    
    ax4.set_xlabel('t-SNE 1', fontsize=11)
    ax4.set_ylabel('t-SNE 2', fontsize=11)
    ax4.set_title('t-SNE - By Score', fontsize=13, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved embedding plot with scores to {output_path}")


def plot_diversity_over_iterations(
    diversity_over_time: Dict[str, Dict[int, Dict[str, float]]],
    method_colors: Dict[str, str],
    title: str,
    output_path: str
):
    """
    Plot diversity metrics over iterations for both methods.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics = [
        ('mean_pairwise_distance', 'Mean Pairwise Distance'),
        ('coverage_radius', 'Coverage Radius'),
        ('entropy', 'Score Entropy'),
        ('std', 'Score Std Dev')
    ]
    
    for idx, (metric_key, metric_name) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        
        for method, data in diversity_over_time.items():
            steps = sorted(data.keys())
            values = []
            
            for step in steps:
                if 'embedding_metrics' in data[step] and metric_key in data[step]['embedding_metrics']:
                    values.append(data[step]['embedding_metrics'][metric_key])
                elif 'score_metrics' in data[step] and metric_key in data[step]['score_metrics']:
                    values.append(data[step]['score_metrics'][metric_key])
                else:
                    values.append(np.nan)
            
            color = method_colors.get(method, '#666666')
            ax.plot(steps, values, 'o-', color=color, label=method,
                   linewidth=2, markersize=5, alpha=0.8)
        
        ax.set_xlabel('Step/Iteration', fontsize=11)
        ax.set_ylabel(metric_name, fontsize=11)
        ax.set_title(metric_name, fontsize=13, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved diversity over iterations to {output_path}")


def plot_multi_problem_final_comparison(
    results_by_problem: Dict[str, Dict[str, Any]],
    method_colors: Dict[str, str],
    output_dir: str,
    final_step: int = 1000
):
    """
    Create a comprehensive figure with subplots for different problem_names.
    Shows embeddings (PCA/t-SNE) and diversity metrics at final step.
    """
    problem_names = sorted(results_by_problem.keys())
    n_problems = len(problem_names)
    
    if n_problems == 0:
        print("No problems to plot")
        return
    
    # Figure 1: PCA embeddings for all problems
    fig1, axes1 = plt.subplots(2, 2, figsize=(16, 14))
    axes1 = axes1.flatten()
    
    for idx, problem_name in enumerate(problem_names[:4]):  # Max 4 problems
        ax = axes1[idx]
        
        if problem_name in results_by_problem:
            data = results_by_problem[problem_name]
            
            for method, method_data in data.items():
                if 'pca_embeddings' in method_data and len(method_data['pca_embeddings']) > 0:
                    embs = method_data['pca_embeddings']
                    color = method_colors.get(method, '#666666')
                    ax.scatter(embs[:, 0], embs[:, 1], c=color, label=method,
                              alpha=0.6, s=40, edgecolors='white', linewidths=0.3)
        
        ax.set_xlabel('PC1', fontsize=10)
        ax.set_ylabel('PC2', fontsize=10)
        ax.set_title(f'{problem_name}', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(len(problem_names), 4):
        axes1[idx].set_visible(False)
    
    plt.suptitle(f'PCA Embeddings at Step {final_step} - All Problems', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'multi_problem_pca_comparison.png'), 
               dpi=150, bbox_inches='tight')
    plt.close()
    
    # Figure 2: t-SNE embeddings for all problems
    fig2, axes2 = plt.subplots(2, 2, figsize=(16, 14))
    axes2 = axes2.flatten()
    
    for idx, problem_name in enumerate(problem_names[:4]):
        ax = axes2[idx]
        
        if problem_name in results_by_problem:
            data = results_by_problem[problem_name]
            
            for method, method_data in data.items():
                if 'tsne_embeddings' in method_data and len(method_data['tsne_embeddings']) > 0:
                    embs = method_data['tsne_embeddings']
                    color = method_colors.get(method, '#666666')
                    ax.scatter(embs[:, 0], embs[:, 1], c=color, label=method,
                              alpha=0.6, s=40, edgecolors='white', linewidths=0.3)
        
        ax.set_xlabel('t-SNE 1', fontsize=10)
        ax.set_ylabel('t-SNE 2', fontsize=10)
        ax.set_title(f'{problem_name}', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    for idx in range(len(problem_names), 4):
        axes2[idx].set_visible(False)
    
    plt.suptitle(f't-SNE Embeddings at Step {final_step} - All Problems', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'multi_problem_tsne_comparison.png'), 
               dpi=150, bbox_inches='tight')
    plt.close()
    
    # Figure 3: Diversity metrics comparison bar chart
    fig3, axes3 = plt.subplots(2, 2, figsize=(16, 12))
    
    metrics_to_plot = [
        ('mean_pairwise_distance', 'Mean Pairwise Distance', 'embedding_metrics'),
        ('coverage_radius', 'Coverage Radius', 'embedding_metrics'),
        ('entropy', 'Score Entropy', 'score_metrics'),
        ('std', 'Score Std Dev', 'score_metrics')
    ]
    
    for idx, (metric_key, metric_name, metric_group) in enumerate(metrics_to_plot):
        ax = axes3[idx // 2, idx % 2]
        
        x = np.arange(len(problem_names))
        width = 0.35
        
        methods = list(method_colors.keys())
        
        for i, method in enumerate(methods):
            values = []
            for problem_name in problem_names:
                if problem_name in results_by_problem and method in results_by_problem[problem_name]:
                    method_data = results_by_problem[problem_name][method]
                    if metric_group in method_data and metric_key in method_data[metric_group]:
                        values.append(method_data[metric_group][metric_key])
                    else:
                        values.append(0)
                else:
                    values.append(0)
            
            offset = (i - len(methods)/2 + 0.5) * width
            color = method_colors.get(method, '#666666')
            bars = ax.bar(x + offset, values, width, label=method, color=color, 
                         edgecolor='black', linewidth=0.5)
        
        ax.set_xlabel('Problem', fontsize=11)
        ax.set_ylabel(metric_name, fontsize=11)
        ax.set_title(metric_name, fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(problem_names, fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f'Diversity Metrics at Step {final_step} - All Problems', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'multi_problem_diversity_metrics.png'), 
               dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved multi-problem comparison plots to {output_dir}")


def plot_score_distribution_comparison(
    scores_dict: Dict[str, List[float]],
    method_colors: Dict[str, str],
    title: str,
    output_path: str
):
    """Plot score distribution comparison between methods."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    ax1 = axes[0]
    for method, scores in scores_dict.items():
        valid_scores = [s for s in scores if s is not None and np.isfinite(s)]
        if valid_scores:
            color = method_colors.get(method, '#666666')
            ax1.hist(valid_scores, bins=30, alpha=0.5, label=method, 
                    color=color, edgecolor='black', linewidth=0.5)
    
    ax1.set_xlabel('Score', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title(f'{title} - Score Distribution', fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Box plot
    ax2 = axes[1]
    data_for_box = []
    box_labels = []
    box_colors = []
    
    for method, scores in scores_dict.items():
        valid_scores = [s for s in scores if s is not None and np.isfinite(s)]
        if valid_scores:
            data_for_box.append(valid_scores)
            box_labels.append(method)
            box_colors.append(method_colors.get(method, '#666666'))
    
    if data_for_box:
        bp = ax2.boxplot(data_for_box, labels=box_labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
    
    ax2.set_ylabel('Score', fontsize=12)
    ax2.set_title(f'{title} - Score Box Plot', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved score distribution to {output_path}")


# ============================================================================
# Main Analysis Functions
# ============================================================================

def analyze_samples_at_step(
    samples_by_method: Dict[str, Dict[str, Any]],
    embedder: CodeEmbedder
) -> Dict[str, Any]:
    """Analyze samples at a specific step for all methods."""
    results = {}
    
    codes_by_method = {}
    scores_by_method = {}
    
    for method, sample in samples_by_method.items():
        if sample and 'function' in sample:
            codes_by_method[method] = [sample['function']]
            scores_by_method[method] = [sample.get('score')]
        else:
            codes_by_method[method] = []
            scores_by_method[method] = []
    
    # Compute embeddings for each method
    embeddings_by_method = {}
    for method, codes in codes_by_method.items():
        if codes:
            embeddings_by_method[method] = embedder.embed_codes(codes)
        else:
            embeddings_by_method[method] = np.array([])
    
    # Compute metrics for each method
    for method in samples_by_method.keys():
        results[method] = {
            'codes': codes_by_method.get(method, []),
            'scores': scores_by_method.get(method, []),
            'embeddings': embeddings_by_method.get(method, np.array([])),
            'score_metrics': compute_score_metrics(scores_by_method.get(method, [])),
            'embedding_metrics': compute_embedding_diversity(
                embeddings_by_method.get(method, np.array([]))
            )
        }
    
    return results


def collect_samples_up_to_step(
    samples_by_step: Dict[int, Dict[str, Any]],
    target_step: int
) -> Tuple[List[str], List[float]]:
    """Collect all samples up to a specific step."""
    codes = []
    scores = []
    
    for step in sorted(samples_by_step.keys()):
        if step <= target_step:
            sample = samples_by_step[step]
            if 'function' in sample:
                codes.append(sample['function'])
                scores.append(sample.get('score'))
    
    return codes, scores


def run_full_analysis(
    llmsr_dir: str,
    ptllmsr_dir: str,
    output_dir: str,
    problem_names: List[str],
    config: Optional[AnalysisConfig] = None
):
    """Run complete diversity analysis comparing LLMSR and PT-LLMSR."""
    if config is None:
        config = AnalysisConfig()
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("DIVERSITY ANALYSIS: EnsembleLLMSR vs PT-LLMSR")
    print("=" * 70)
    
    # Find actual run directories
    llmsr_run_dir = find_latest_run_dir(llmsr_dir)
    ptllmsr_run_dir = find_latest_run_dir(ptllmsr_dir)
    
    if llmsr_run_dir:
        print(f"Using LLMSR run: {llmsr_run_dir}")
    else:
        print(f"Warning: No LLMSR run found in {llmsr_dir}")
    
    if ptllmsr_run_dir:
        print(f"Using PT-LLMSR run: {ptllmsr_run_dir}")
    else:
        print(f"Warning: No PT-LLMSR run found in {ptllmsr_dir}")
    
    # Initialize embedder
    print("\nInitializing code embedder...")
    embedder = CodeEmbedder(config.embedding_model)
    
    # Results storage
    all_results = {}
    final_step_results = {}
    
    for problem_name in problem_names:
        print(f"\n{'='*60}")
        print(f"Analyzing Problem: {problem_name}")
        print(f"{'='*60}")
        
        problem_output_dir = os.path.join(output_dir, problem_name)
        os.makedirs(problem_output_dir, exist_ok=True)
        
        # Load samples
        llmsr_samples = {}
        ptllmsr_samples = {}
        
        if llmsr_run_dir:
            llmsr_samples = load_samples_at_steps(llmsr_run_dir, problem_name)
            print(f"  Loaded {len(llmsr_samples)} EnsembleLLMSR samples")
        
        if ptllmsr_run_dir:
            ptllmsr_samples = load_samples_at_steps(ptllmsr_run_dir, problem_name)
            print(f"  Loaded {len(ptllmsr_samples)} PT-LLMSR samples")
        
        if not llmsr_samples and not ptllmsr_samples:
            print(f"  No samples found for {problem_name}, skipping...")
            continue
        
        # Collect samples up to final step for comprehensive analysis
        llmsr_codes, llmsr_scores = collect_samples_up_to_step(
            llmsr_samples, config.final_step
        )
        ptllmsr_codes, ptllmsr_scores = collect_samples_up_to_step(
            ptllmsr_samples, config.final_step
        )
        
        print(f"  EnsembleLLMSR: {len(llmsr_codes)} total samples")
        print(f"  PT-LLMSR: {len(ptllmsr_codes)} total samples")
        
        # Compute embeddings
        print("  Computing embeddings...")
        all_codes = llmsr_codes + ptllmsr_codes
        all_embeddings = embedder.embed_codes(all_codes) if all_codes else np.array([])
        
        # Split embeddings
        llmsr_embeddings = all_embeddings[:len(llmsr_codes)] if llmsr_codes else np.array([])
        ptllmsr_embeddings = all_embeddings[len(llmsr_codes):] if ptllmsr_codes else np.array([])
        
        embeddings_dict = {
            'EnsembleLLMSR': llmsr_embeddings,
            'PT-LLMSR': ptllmsr_embeddings
        }
        
        scores_dict = {
            'EnsembleLLMSR': llmsr_scores,
            'PT-LLMSR': ptllmsr_scores
        }
        
        # Compute joint dimensionality reduction
        print("  Computing PCA and t-SNE...")
        pca_embeddings, pca_model = compute_joint_pca(embeddings_dict)
        tsne_embeddings = compute_joint_tsne(embeddings_dict)
        
        # Compute diversity metrics
        llmsr_embedding_metrics = compute_embedding_diversity(llmsr_embeddings)
        ptllmsr_embedding_metrics = compute_embedding_diversity(ptllmsr_embeddings)
        
        llmsr_score_metrics = compute_score_metrics(llmsr_scores)
        ptllmsr_score_metrics = compute_score_metrics(ptllmsr_scores)
        
        # Store results for final comparison
        final_step_results[problem_name] = {
            'EnsembleLLMSR': {
                'pca_embeddings': pca_embeddings.get('EnsembleLLMSR', np.array([])),
                'tsne_embeddings': tsne_embeddings.get('EnsembleLLMSR', np.array([])),
                'embedding_metrics': llmsr_embedding_metrics,
                'score_metrics': llmsr_score_metrics
            },
            'PT-LLMSR': {
                'pca_embeddings': pca_embeddings.get('PT-LLMSR', np.array([])),
                'tsne_embeddings': tsne_embeddings.get('PT-LLMSR', np.array([])),
                'embedding_metrics': ptllmsr_embedding_metrics,
                'score_metrics': ptllmsr_score_metrics
            }
        }
        
        # Generate per-problem visualizations
        print("  Generating visualizations...")
        
        # Embedding comparison plots
        if pca_embeddings or tsne_embeddings:
            plot_embeddings_comparison(
                pca_embeddings, tsne_embeddings, scores_dict,
                config.method_colors,
                f'{problem_name} - Step {config.final_step}',
                os.path.join(problem_output_dir, f'embeddings_comparison_step{config.final_step}.png')
            )
            
            plot_embeddings_with_scores(
                pca_embeddings, tsne_embeddings, scores_dict,
                config.method_colors,
                f'{problem_name} - Embeddings with Scores',
                os.path.join(problem_output_dir, f'embeddings_with_scores_step{config.final_step}.png')
            )
        
        # Score distribution
        plot_score_distribution_comparison(
            scores_dict, config.method_colors,
            f'{problem_name}',
            os.path.join(problem_output_dir, 'score_distribution.png')
        )
        
        # Diversity over iterations
        print("  Computing diversity over iterations...")
        diversity_over_time = {'EnsembleLLMSR': {}, 'PT-LLMSR': {}}
        
        for step in config.sample_steps:
            # Collect samples up to this step
            llmsr_codes_step, llmsr_scores_step = collect_samples_up_to_step(
                llmsr_samples, step
            )
            ptllmsr_codes_step, ptllmsr_scores_step = collect_samples_up_to_step(
                ptllmsr_samples, step
            )
            
            if llmsr_codes_step:
                llmsr_embs_step = embedder.embed_codes(llmsr_codes_step)
                diversity_over_time['EnsembleLLMSR'][step] = {
                    'embedding_metrics': compute_embedding_diversity(llmsr_embs_step),
                    'score_metrics': compute_score_metrics(llmsr_scores_step)
                }
            
            if ptllmsr_codes_step:
                ptllmsr_embs_step = embedder.embed_codes(ptllmsr_codes_step)
                diversity_over_time['PT-LLMSR'][step] = {
                    'embedding_metrics': compute_embedding_diversity(ptllmsr_embs_step),
                    'score_metrics': compute_score_metrics(ptllmsr_scores_step)
                }
        
        plot_diversity_over_iterations(
            diversity_over_time, config.method_colors,
            f'{problem_name} - Diversity Over Iterations',
            os.path.join(problem_output_dir, 'diversity_over_iterations.png')
        )
        
        # Store all results
        all_results[problem_name] = {
            'diversity_over_time': diversity_over_time,
            'final_metrics': final_step_results[problem_name]
        }
        
        # Print summary for this problem
        print(f"\n  Summary for {problem_name}:")
        print(f"    EnsembleLLMSR:")
        print(f"      Mean Pairwise Distance: {llmsr_embedding_metrics.get('mean_pairwise_distance', 0):.4f}")
        print(f"      Coverage Radius: {llmsr_embedding_metrics.get('coverage_radius', 0):.4f}")
        print(f"      Score Entropy: {llmsr_score_metrics.get('entropy', 0):.4f}")
        print(f"    PT-LLMSR:")
        print(f"      Mean Pairwise Distance: {ptllmsr_embedding_metrics.get('mean_pairwise_distance', 0):.4f}")
        print(f"      Coverage Radius: {ptllmsr_embedding_metrics.get('coverage_radius', 0):.4f}")
        print(f"      Score Entropy: {ptllmsr_score_metrics.get('entropy', 0):.4f}")
    
    # Generate multi-problem comparison plots
    print("\n" + "=" * 60)
    print("Generating Multi-Problem Comparison Plots...")
    print("=" * 60)
    
    if final_step_results:
        plot_multi_problem_final_comparison(
            final_step_results, config.method_colors,
            output_dir, config.final_step
        )
    
    # Save detailed results to JSON
    results_file = os.path.join(output_dir, 'diversity_analysis_results.json')
    
    def convert_for_json(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_for_json(item) for item in obj]
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        else:
            return obj
    
    # Remove large embeddings before saving
    results_to_save = convert_for_json(all_results)
    
    with open(results_file, 'w') as f:
        json.dump(results_to_save, f, indent=2)
    print(f"\nSaved detailed results to {results_file}")
    
    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print("=" * 60)
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description='Diversity Analysis for LLMSR and PT-LLMSR')
    parser.add_argument('--llmsr_dir', type=str, required=True,
                       help='Path to EnsembleLLMSR log directory')
    parser.add_argument('--ptllmsr_dir', type=str, required=True,
                       help='Path to PT-LLMSR log directory')
    parser.add_argument('--output_dir', type=str, default='./diversity_analysis_output',
                       help='Output directory for results and plots')
    parser.add_argument('--problem_names', type=str, nargs='+',
                       default=['BPG0', 'BPG1', 'BPG2', 'BPG3'],
                       help='Problem names to analyze')
    parser.add_argument('--final_step', type=int, default=1000,
                       help='Final step for comparison (default: 1000)')
    
    args = parser.parse_args()
    
    config = AnalysisConfig()
    config.final_step = args.final_step
    config.problem_names = args.problem_names
    
    run_full_analysis(
        args.llmsr_dir,
        args.ptllmsr_dir,
        args.output_dir,
        args.problem_names,
        config
    )


if __name__ == '__main__':
    main()
