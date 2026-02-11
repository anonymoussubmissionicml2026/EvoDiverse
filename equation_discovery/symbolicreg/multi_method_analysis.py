# !/usr/bin/env python3
"""
Multi-Method Diversity Analysis for comparing AllSwapLlmsr, PTLlmsr, EnsembleLlmsr, TemperingLlmsr.

This script:
1. Loads buffer snapshots from all methods at all iterations
2. Generates combined embedding plots (PCA/t-SNE) at each iteration
3. Tracks diversity and score evolution over time (whole buffer, top-N, and also per pool)
4. Produces comprehensive reports and summaries
5. Outputs a per-problem summary .md table after each problem, including a table comparing methods based on score, and then creates a 'final' report with the aggregate of all problems.
6. NEW: Aggregation for scores uses -NMSE (per-problem normalization using data loaded via BioPopGrowth class).
7. NEW: Reports accuracy-to-threshold metrics for Top-10 and Top-100 *only as its own table* (not mixed into diversity or score tables).
"""

import os
import sys
import re
import json
import glob
import argparse
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.spatial.distance import pdist

import seaborn as sns  # For color palette
plt.switch_backend('agg')  # For safer headless plotting

MAX_NPARAMS = 10

# Try to use scienceplots for better publication styling with LaTeX
try:
    import scienceplots  # noqa: F401
    plt.style.use(['science', 'no-latex', 'grid'])
    HAS_SCIENCEPLOTS = True
except Exception:
    try:
        plt.style.use(['science', 'grid'])
        HAS_SCIENCEPLOTS = True
    except Exception:
        HAS_SCIENCEPLOTS = False

plt.rcParams.update({
    "figure.dpi": 150,
    "figure.figsize": (7, 5),
    "savefig.pad_inches": 0.0,
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "legend.fontsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.frameon": False,
    # "axes.spines.right": False,
    # "axes.spines.top": False,
    "axes.linewidth": 1.5,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "pdf.fonttype": 42
})

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    print("Warning: sentence-transformers not installed. Using hash-based embeddings.")

try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

def try_import_biopopgrowth():
    import importlib
    try:
        bench_mod = importlib.import_module('bench.datamodules.synth')
        return getattr(bench_mod, 'BioPopGrowthDataModule')
        # return getattr(bench_mod, 'PhysOscilDataModule')
        # return getattr(bench_mod, 'ChemReactKineticsDataModule')
        # return getattr(bench_mod, 'MatSciDataModule')
    except Exception as e:
        print("WARNING: Could not import bench.datamodules.synth.BioPopGrowth:", e)
        return None

import importlib

def get_biopop_task(problem_name, biopop_dataset_path):
    BioPopGrowth = try_import_biopopgrowth()
    if BioPopGrowth is None:
        raise RuntimeError("BioPopGrowthDataModule unavailable")
    dm = BioPopGrowth(biopop_dataset_path)
    dm.setup()
    name_id_map = getattr(dm, "name2id", None)
    name_idx = name_id_map[problem_name] if (name_id_map is not None and problem_name in name_id_map) else None
    problem_list = dm.problems
    idx = None
    if name_idx is not None:
        idx = name_idx
    else:
        for i, prob in enumerate(problem_list):
            if hasattr(prob, "name") and prob.name == problem_name:
                idx = i
                break
    if idx is None:
        raise RuntimeError(f"Problem {problem_name} not found in BioPopGrowthDataModule")
    return problem_list[idx]

def acc_threshold2(y_true, y_pred, rtol=0.1, atol=0, tolerance_point=0.95):
    if y_pred is None or np.isnan(np.min(y_pred)):
        result = np.nan
    else:
        try:
            is_close = np.isclose(y_pred, y_true, atol=atol, rtol=rtol)
            result = float(is_close.mean() >= tolerance_point)
        except Exception as e:
            result = np.nan
    return result

def program2lambda(task, test_data, best_program_str, sandbox=None, evaluate_timeout_seconds=30):
    import numpy as np
    from scipy.optimize import minimize
    import inspect

    if hasattr(task, "symbols"):
        var_names = [s for s in getattr(task, "symbols")]
    elif hasattr(task, "gt_equation") and hasattr(task.gt_equation, "symbols"):
        var_names = [s for s in getattr(task.gt_equation, "symbols")]
    elif hasattr(task, "samples"):
        var_names = ["x%d" % i for i in range(task.samples.shape[1])]
    else:
        raise ValueError("Could not infer variable names from task object.")

    var_names = [str(n).strip("$").strip("\\") for n in var_names]
    var_names = [n.replace(" ", "_").replace("text", "") for n in var_names]

    args = var_names[1:]  # 0th column is y/output

    fn_args = ", ".join(args + ["params"])
    fn_name = "program_func"
    MAX_NPARAMS = 10  # Define MAX_NPARAMS in outer scope before use
    import re
    lines = best_program_str.splitlines()
    if lines:
        first_line = lines[0]
        match = re.match(r'^(\s*)', first_line)
        indent = match.group(1) if match else ''
        new_first_line = f"{indent}MAX_NPARAMS=10\n{first_line}"
        new_body = "\n".join([new_first_line] + lines[1:])
    else:
        new_body = "    MAX_NPARAMS=10\n"
    fn_str = f"def {fn_name}({fn_args}):\n{new_body}\n"

    global_ns = {"np": np}
    local_ns = {}
    try:
        exec(fn_str, global_ns, local_ns)
    except Exception as e:
        print(f"Error executing function: {e}")
        print(f"Function string: {fn_str}")
        print(f"Global namespace: {global_ns}")
        print(f"Local namespace: {local_ns}")
        return None, None
    program_func = local_ns[fn_name]

    sig = inspect.signature(program_func)
    fn_param_names = list(sig.parameters)
    arg_param_names = fn_param_names[:-1]  # all except last (assumed 'params')

    X = test_data[:, 1:]
    y = test_data[:, 0]
    input_dim = X.shape[1]
    n_params = max(len(arg_param_names) + 1, MAX_NPARAMS)

    def _split_X_cols(Xarr):
        if Xarr.ndim == 1:
            Xarr = Xarr.reshape(1, -1)
        n_expected = len(arg_param_names)
        if Xarr.shape[1] != n_expected:
            raise ValueError(f"Incoming shape {Xarr.shape[1]} does not match expected arg count {n_expected} (expected names: {arg_param_names})")
        return [Xarr[:, i] for i in range(n_expected)]

    def loss(params):
        try:
            fn_args = _split_X_cols(X)
            y_pred = program_func(*fn_args, params=params)
            y_pred = np.asarray(y_pred)
            if y_pred is None or y_pred.shape[0] != y.shape[0]:
                return 1e6
            if np.any(np.isnan(y_pred)):
                return 1e6
            return np.mean((y_pred - y) ** 2)
        except Exception:
            return 1e6

    params_guess = np.ones(n_params)
    try:
        opt_result = minimize(loss, params_guess, method="BFGS")
        optimized_params = opt_result.x
    except Exception:
        optimized_params = params_guess

    def callable_on_X(X_new):
        X_new = np.asarray(X_new)
        fn_args = _split_X_cols(X_new)
        return program_func(*fn_args, params=optimized_params)

    return callable_on_X, optimized_params

def compute_metrics_for_program(program_code_str, task, test_data, eval_timeout_s=30):
    fn, _ = program2lambda(task, test_data, program_code_str, evaluate_timeout_seconds=eval_timeout_s)
    y_true = test_data[:, 0]
    if fn is None:
        return {"y_true": y_true, "y_pred": None}
    try:
        X = test_data[:, 1:]
        y_pred = fn(X)
    except Exception as e:
        print(f"Error executing function: {e}")
        return {"y_true": y_true, "y_pred": None}
    if y_pred is None: 
        return {"y_true": y_true, "y_pred": None}
    elif (
        # (isinstance(y_pred, (list, np.ndarray)) and len(y_pred) == 0) or 
        (isinstance(y_pred, (float, int, np.floating, np.integer)) and not np.isfinite(y_pred))
    ):
        return {"y_true": y_true, "y_pred": None}
    # elif (hasattr(y_pred, "shape") and y_pred.shape[0] != y_true.shape[0]):
    #     return {"y_true": y_true, "y_pred": None}
    if isinstance(y_pred, list):
        y_pred = np.array(y_pred)
    y_pred = np.array(y_pred).flatten()
    return {"y_true": y_true, "y_pred": y_pred}

@dataclass
class AnalysisConfig:
    sample_steps: List[int] = field(default_factory=lambda: list(range(50, 1001, 50)))
    final_step: int = 1000
    problem_names: List[str] = field(default_factory=lambda: ['BPG0', 'BPG1', 'BPG2', 'BPG3'])

class CodeEmbedder:
    def __init__(self, model_type: str = 'auto', model_name: str = 'all-MiniLM-L6-v2'):
        self.model = None
        self.tokenizer = None
        self.tfidf_vectorizer = None
        self.use_sentence_transformer = False
        self.use_tfidf = False
        self.display_name = "Hash"
        if model_type == 'tf-idf':
            self.use_tfidf = True
            self.display_name = "TF-IDF"
            print("Using TF-IDF embeddings")
            return
        if model_type in ('sentence_transformer', 'auto') and HAS_SENTENCE_TRANSFORMERS:
            try:
                self.model = SentenceTransformer(model_name)
                self.use_sentence_transformer = True
                self.display_name = "SentenceTransformer"
                print(f"Using SentenceTransformer ({model_name})")
                if model_type == 'sentence_transformer':
                    return
            except Exception as e:
                print(f"Failed to load SentenceTransformer: {e}")
        if model_type == 'codebert' or (model_type == 'auto' and self.model is None):
            if HAS_TRANSFORMERS:
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained('microsoft/codebert-base')
                    self.model = AutoModel.from_pretrained('microsoft/codebert-base')
                    self.model.eval()
                    self.use_sentence_transformer = False
                    self.display_name = "CodeBERT"
                    print("Using CodeBERT for embeddings")
                    return
                except Exception as e:
                    print(f"Failed to load CodeBERT: {e}")
        if self.model is None and not self.use_tfidf:
            self.display_name = "Hash"
            print("Using hash-based embeddings.")

    def embed_codes(self, codes: List[str]) -> np.ndarray:
        if not codes:
            return np.array([])
        if self.use_tfidf:
            return self._tfidf_embedding(codes)
        normalized = [self._normalize(c) for c in codes]
        if self.model is None:
            return np.array([self._hash_embedding(c) for c in normalized])
        if self.use_sentence_transformer:
            return self.model.encode(normalized, convert_to_numpy=True)
        else:  # CodeBERT
            embeddings = []
            for code in normalized:
                inputs = self.tokenizer(code, return_tensors='pt', truncation=True, max_length=512, padding=True)
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    mask = inputs['attention_mask'].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                    sum_emb = torch.sum(outputs.last_hidden_state * mask, dim=1)
                    sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                    embeddings.append((sum_emb / sum_mask).squeeze().numpy())
            return np.array(embeddings)

    def _normalize(self, code: str) -> str:
        code = re.sub(r'"""[\s\S]*?"""', '', code)
        code = re.sub(r"'''[\s\S]*?'''", '', code)
        code = re.sub(r'#.*$', '', code, flags=re.MULTILINE)
        return re.sub(r'\s+', ' ', code).strip()

    def _hash_embedding(self, code: str, dim: int = 128) -> np.ndarray:
        embedding = np.zeros(dim)
        for i in range(len(code) - 2):
            idx = hash(code[i:i+3]) % dim
            embedding[idx] += 1
        norm = np.linalg.norm(embedding)
        return embedding / norm if norm > 0 else embedding

    def _tokenize_code(self, code: str) -> List[str]:
        """
        Tokenize code into meaningful tokens (identifiers, operators, keywords, etc.)
        """
        # Extract tokens: identifiers, numbers, operators, and punctuation
        tokens = []
        # Find all identifiers (words), numbers, and operators
        token_pattern = r'\b[a-zA-Z_][a-zA-Z0-9_]*\b|\b\d+\.?\d*\b|[+\-*/=<>!&|()\[\]{},.;:]+|\S'
        matches = re.findall(token_pattern, code)
        return matches

    def _tfidf_embedding(self, codes: List[str]) -> np.ndarray:
        """
        TF-IDF (Term Frequency - Inverse Document Frequency) embedding.
        Extracts tokens from code and computes TF-IDF vectors.
        """
        # Normalize codes
        normalized = [self._normalize(c) for c in codes]
        
        # Initialize TF-IDF vectorizer with custom analyzer
        # The analyzer will be called on each normalized code string
        def code_analyzer(text):
            """Custom analyzer that tokenizes code"""
            return self._tokenize_code(text)
        
        try:
            self.tfidf_vectorizer = TfidfVectorizer(
                analyzer=code_analyzer,
                max_features=5000,  # Limit vocabulary size
                min_df=1,  # Include terms that appear in at least 1 document
                max_df=0.95,  # Exclude terms that appear in more than 95% of documents
                ngram_range=(1, 2),  # Use unigrams and bigrams
                lowercase=False  # Preserve case for code
            )
            
            # Fit and transform to get TF-IDF embeddings
            # Pass normalized codes directly; analyzer will tokenize them
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(normalized)
            # Convert sparse matrix to dense numpy array
            embeddings = tfidf_matrix.toarray()
            return embeddings
        except Exception as e:
            print(f"Warning: TF-IDF embedding failed: {e}. Falling back to hash embeddings.")
            return np.array([self._hash_embedding(c) for c in normalized])

def find_latest_run_dir(base_dir: str) -> Optional[str]:
    if not os.path.exists(base_dir):
        return None
    if os.path.exists(os.path.join(base_dir, 'search_logs')):
        return base_dir
    basename = os.path.basename(base_dir)
    if basename and basename[0].isdigit():
        return base_dir
    subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and d[0].isdigit()]
    if not subdirs:
        return None
    subdirs.sort(reverse=True)
    return os.path.join(base_dir, subdirs[0])

def load_buffer_snapshot(filepath: str) -> Dict[str, Any]:
    with open(filepath, 'r') as f:
        return json.load(f)

def find_buffer_snapshots(run_dir: str, problem_name: str) -> List[str]:
    search_path = os.path.join(run_dir, 'search_logs', problem_name, 'buffer_snapshots')
    if not os.path.exists(search_path):
        return []
    files = glob.glob(os.path.join(search_path, 'snapshot_step*.json'))
    return sorted(files, key=lambda x: int(re.search(r'step(\d+)', x).group(1)))

def load_snapshots_at_steps(run_dir: str, problem_name: str, steps: List[int]) -> Dict[int, Dict]:
    snapshots = {}
    for filepath in find_buffer_snapshots(run_dir, problem_name):
        match = re.search(r'step(\d+)', filepath)
        if match:
            step = int(match.group(1))
            if step in steps:
                try:
                    snapshots[step] = load_buffer_snapshot(filepath)
                except Exception as e:
                    print(f"Error loading {filepath}: {e}")
    return snapshots

def extract_programs(snapshot: Dict) -> List[Dict]:
    return snapshot.get('programs', [])

def get_program_code(prog: Dict) -> str:
    for key in ['program_body', 'body', 'code']:
        if key in prog and isinstance(prog[key], str):
            return prog[key]
    return ''

def get_top_n(programs: List[Dict], n: int) -> List[Dict]:
    valid = [p for p in programs if p.get('score') is not None]
    return sorted(valid, key=lambda x: x.get('score', float('-inf')), reverse=True)[:n]

def compute_diversity(embeddings: np.ndarray) -> float:
    if len(embeddings) < 2:
        return 0.0
    return float(np.mean(pdist(embeddings, metric='cosine')))

def _prepare_log_scaled_colors(scores, cmap_name='viridis'):
    """
    Given a list/array of scores, return RGBA colors based on a log-scaled
    normalization so that small variations around a dominant range remain visible.
    """
    scores = np.asarray(scores, dtype=float)
    finite_mask = np.isfinite(scores)
    if not finite_mask.any():
        return None, None, None, None

    valid_scores = scores[finite_mask]
    # Shift all scores to be positive before log; this works for arbitrary
    # ranges (including negative) while preserving ordering.
    min_s = valid_scores.min()
    shifted = valid_scores - min_s + 1e-8

    log_vals = np.log10(shifted)
    # Use robust percentiles to avoid a single outlier collapsing the colormap.
    p_low, p_high = np.percentile(log_vals, [5, 95])
    if p_high - p_low < 1e-9:
        # Fall back to full range if distribution is extremely tight.
        vmin, vmax = log_vals.min(), log_vals.max()
    else:
        vmin, vmax = p_low, p_high

    # Clip to [vmin, vmax] and normalize to [0, 1].
    clipped = np.clip(log_vals, vmin, vmax)
    if vmax - vmin < 1e-9:
        norm_vals = np.zeros_like(clipped)
    else:
        norm_vals = (clipped - vmin) / (vmax - vmin)

    cmap = plt.get_cmap(cmap_name)
    colors = np.full((len(scores), 4), (0.7, 0.7, 0.7, 0.3))  # default light gray
    colors[finite_mask] = cmap(norm_vals)

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    return colors, sm, vmin, vmax

def plot_embeddings(all_progs_by_method, method_colors, embedder, output_path, title=""):
    all_codes, all_labels = [], []
    for method, progs in all_progs_by_method.items():
        for prog in progs:
            all_codes.append(get_program_code(prog))
            all_labels.append((method, prog.get('pool_id', 0)))

    if len(all_codes) < 2:
        return

    embeddings = embedder.embed_codes(all_codes)
    if len(embeddings) < 2 or np.std(embeddings) < 1e-10:
        return

    pca = PCA(n_components=2, random_state=42)
    pca_emb = pca.fit_transform(embeddings)

    perplexity = min(30, len(embeddings) - 1)
    if perplexity >= 5:
        try:
            tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, max_iter=1000)
            tsne_emb = tsne.fit_transform(embeddings)
        except:
            tsne_emb = pca_emb
    else:
        tsne_emb = pca_emb

    markers = ['s', 'o', 'v', 'D', 'D', 'p']
    fig, (ax1) = plt.subplots(1, 1, figsize=(9, 7))
    # Define custom order: Tempering (Single Pool), Ensemble (LLM-SR), EvoDiverse
    # For each method, order pools as P0, P1
    method_order = ["Single Pool", "LLM-SR", "EvoDiverse"]
    unique_methods_in_data = set(l[0] for l in all_labels)
    # Filter to only methods that exist in data, maintaining the desired order
    ordered_methods = [m for m in method_order if m in unique_methods_in_data]
    # Add any other methods not in the predefined order (shouldn't happen, but safe)
    for m in sorted(unique_methods_in_data):
        if m not in ordered_methods:
            ordered_methods.append(m)
    
    for m_idx, method in enumerate(ordered_methods):
        colors = method_colors.get(method, ['gray', 'lightgray'])
        # Order pools explicitly as [0, 1] instead of sorting
        available_pool_ids = set(l[1] for l in all_labels if l[0] == method)
        pool_ids = [pid for pid in [0, 1] if pid in available_pool_ids]
        # Add any other pool IDs not in [0, 1] (shouldn't happen, but safe)
        for pid in sorted(available_pool_ids):
            if pid not in pool_ids:
                pool_ids.append(pid)
        
        for p_idx, pool_id in enumerate(pool_ids):
            mask = np.array([l == (method, pool_id) for l in all_labels])
            if mask.sum() == 0:
                continue
            color = colors[p_idx % len(colors)]
            marker = markers[m_idx % len(markers)]
            label = f'{method} P{pool_id}'
            if method == 'Single Pool':
                alpha = 0.4
            else:
                alpha = 1.0
            # ax1.scatter(pca_emb[mask, 0], pca_emb[mask, 1], c=color, marker=marker, label=label, alpha=alpha, s=100)
            ax1.scatter(tsne_emb[mask, 0], tsne_emb[mask, 1], c=color, marker=marker, label=label, alpha=alpha, s=100)
    # ax1.set_title(f'{title}PCA'); 
    ax1.set_xlabel('t-SNE dim 1')
    ax1.set_ylabel('t-SNE dim 2')
    ax1.legend(fontsize=14, ncol=1); ax1.grid(True, alpha=0.3)
    # ax1.set_title(f'{title}t-SNE'); ax2.legend(fontsize=14, ncol=1); ax2.grid(True, alpha=0.3)
    # plt.tight_layout()
    plt.savefig(output_path, dpi=150,)
    plt.close()
    print(f"    Saved: {output_path}")

def plot_embeddings_by_score(all_progs_by_method, embedder, output_path, title=""):
    """
    Embedding plots (PCA/t-SNE) where each point is colored by its score
    using a smooth log-scaled colormap.
    """
    all_codes, all_scores = [], []
    for _, progs in all_progs_by_method.items():
        for prog in progs:
            all_codes.append(get_program_code(prog))
            all_scores.append(prog.get('score', np.nan))

    if len(all_codes) < 2:
        return

    embeddings = embedder.embed_codes(all_codes)
    if len(embeddings) < 2 or np.std(embeddings) < 1e-10:
        return

    pca = PCA(n_components=2, random_state=42)
    pca_emb = pca.fit_transform(embeddings)

    perplexity = min(30, len(embeddings) - 1)
    if perplexity >= 5:
        try:
            tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, max_iter=1000)
            tsne_emb = tsne.fit_transform(embeddings)
        except Exception:
            tsne_emb = pca_emb
    else:
        tsne_emb = pca_emb

    colors, sm, _, _ = _prepare_log_scaled_colors(all_scores)
    if colors is None:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    ax1.scatter(pca_emb[:, 0], pca_emb[:, 1], c=colors, s=60)
    ax2.scatter(tsne_emb[:, 0], tsne_emb[:, 1], c=colors, s=60)

    ax1.set_title(f'{title}PCA (colored by score)')
    ax2.set_title(f'{title}t-SNE (colored by score)')
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)

    cbar = fig.colorbar(sm, ax=[ax1, ax2], shrink=0.8)
    cbar.set_label("log10(shifted score)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {output_path}")

def plot_evolution(data_over_time, method_colors, output_path, ylabel, title):
    fig, ax = plt.subplots(figsize=(12, 6))
    for method, step_data in data_over_time.items():
        if not step_data:
            continue
        steps = sorted(step_data.keys())
        values = [step_data[s] for s in steps]
        valid_steps = [s for s, v in zip(steps, values) if v is not None]
        valid_values = [v for v in values if v is not None]
        if valid_values:
            colors = method_colors.get(method, ['gray'])
            ax.plot(valid_steps, valid_values, 'o-', color=colors[1], label=method, linewidth=2, markersize=5)
    ax.set_xlabel('Step')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")

def plot_pool_evolution(data_over_time_pools, method_colors, output_path, ylabel, title):
    fig, ax = plt.subplots(figsize=(12, 6))
    pool_ids_seen = set()
    for method, pool_dict in data_over_time_pools.items():
        colors = method_colors.get(method, ['gray', 'lightgray'])
        for pool_idx, (pool_id, step_data) in enumerate(pool_dict.items()):
            steps = sorted(step_data.keys())
            values = [step_data[s] for s in steps]
            valid_steps = [s for s, v in zip(steps, values) if v is not None]
            valid_values = [v for v in values if v is not None]
            if valid_values:
                color = colors[(pool_idx+1) % len(colors)]  # pool colors offset by +1
                label = f"{method} Pool {pool_id}"
                pool_ids_seen.add(pool_id)
                ax.plot(valid_steps, valid_values, '-', color=color, label=label, linewidth=1.5, alpha=0.9)
    if not pool_ids_seen:
        print(f"  Warning: No per-pool data for figure {output_path}")
    ax.set_xlabel('Step')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=11, ncol=2, frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")

def load_nmse_denoms_biopopgrowth(data_dir: str, problem_names: List[str]) -> Dict[str, float]:
    denoms = {}
    BioPopGrowth = try_import_biopopgrowth()
    if BioPopGrowth is None:
        print("NMSE normalization unavailable (BioPopGrowth could not be imported). Scores will not be normalized.")
        for pr in problem_names:
            denoms[pr] = None
        return denoms
    try:
        dm = BioPopGrowth(data_dir)
        dm.setup()
    except Exception as e:
        print("Failed to load BioPopGrowth or setup:", e)
        for pr in problem_names:
            denoms[pr] = None
        return denoms
    for pr in problem_names:
        name_id_map = getattr(dm, "name2id", None)
        problems_list = getattr(dm, "problems", [])
        idx = None
        if name_id_map is not None and pr in name_id_map:
            idx = name_id_map[pr]
        elif isinstance(problems_list, list):
            idx = None
            for i, prob in enumerate(problems_list):
                if hasattr(prob, "name") and prob.name == pr:
                    idx = i
                    break
        y = None
        if idx is not None and 0 <= idx < len(problems_list):
            prob = problems_list[idx]
            data = getattr(prob, "test_samples", None)
            if data is not None:
                try:
                    y = np.array(data[:, 0])
                except Exception as e:
                    print(f"Error extracting test_samples for {pr}: {e}")
        if y is None or len(y) == 0:
            print(f"Could not get test targets for problem {pr} from BioPopGrowth (id {idx}).")
            denoms[pr] = None
        else:
            mse_zero = np.mean((y - 0) ** 2)
            if mse_zero == 0.0:
                mse_zero = 1.0
            denoms[pr] = mse_zero
    return denoms

def normalize_scores_per_problem(all_problem_score_vals, nmse_denoms):
    normed = {}
    for problem, per_method_d in all_problem_score_vals.items():
        probnorm = {}
        denom = nmse_denoms.get(problem, None)
        for method, d in per_method_d.items():
            d_norm = {}
            for k, v in d.items():
                if v is None or denom is None:
                    d_norm[k] = None
                else:
                    d_norm[k] = v / denom
            probnorm[method] = d_norm
        normed[problem] = probnorm
    return normed

def run_analysis(methods: Dict[str, str], method_colors: Dict, output_dir: str,
                 problem_names: List[str], config: AnalysisConfig, embedding_types: List[str]):
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("MULTI-METHOD DIVERSITY ANALYSIS")
    print(f"Methods: {', '.join(methods.keys())}")
    print("=" * 70)

    method_run_dirs = {}
    for name, path in methods.items():
        run_dir = find_latest_run_dir(path)
        if run_dir:
            method_run_dirs[name] = run_dir
            print(f"  Found {name}: {run_dir}")
        else:
            print(f"  Warning: No run found for {name}")

    all_results = {}

    TOP_N = 100  # for top100
    TOP_10 = 10  # for top10

    def get_program_acc_to_threshold(program_code_str, test_data, problem_task):
        result = np.nan
        eval_result = compute_metrics_for_program(program_code_str, problem_task, test_data)
        acc = acc_threshold2(eval_result["y_true"], eval_result["y_pred"], rtol=0.1, atol=0, tolerance_point=0.95)
        result = acc
        return result

    def get_acc_mean_for_proglist(prog_dicts, problem_task, test_data):
        vals = []
        for prog in prog_dicts:
            code = get_program_code(prog)
            acc = get_program_acc_to_threshold(code, test_data, problem_task)
            if acc is not None and not np.isnan(acc):
                vals.append(acc)
        return np.mean(vals) if vals else None

    def plot_topn_embeddings(all_progs_by_method, method_colors, embedder, output_path, title="", n=100):
        all_codes, all_labels = [], []
        for method, progs in all_progs_by_method.items():
            top_progs = get_top_n(progs, n)
            for prog in top_progs:
                all_codes.append(get_program_code(prog))
                all_labels.append((method, prog.get('pool_id', 0)))
        if len(all_codes) < 2:
            return
        embeddings = embedder.embed_codes(all_codes)
        if len(embeddings) < 2 or np.std(embeddings) < 1e-10:
            return
        pca = PCA(n_components=2, random_state=42)
        pca_emb = pca.fit_transform(embeddings)
        perplexity = min(30, len(embeddings) - 1)
        if perplexity >= 5:
            try:
                tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, max_iter=1000)
                tsne_emb = tsne.fit_transform(embeddings)
            except:
                tsne_emb = pca_emb
        else:
            tsne_emb = pca_emb

        markers = ['o', 's', 'v', 'v', 'D', 'p']
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
        # Define custom order: Tempering (Single Pool), Ensemble (LLM-SR), EvoDiverse
        # For each method, order pools as P0, P1
        method_order = ["Single Pool", "LLM-SR", "EvoDiverse"]
        unique_methods_in_data = set(l[0] for l in all_labels)
        # Filter to only methods that exist in data, maintaining the desired order
        ordered_methods = [m for m in method_order if m in unique_methods_in_data]
        # Add any other methods not in the predefined order (shouldn't happen, but safe)
        for m in sorted(unique_methods_in_data):
            if m not in ordered_methods:
                ordered_methods.append(m)
        
        for m_idx, method in enumerate(ordered_methods):
            colors = method_colors.get(method, ['gray', 'lightgray'])
            # Order pools explicitly as [0, 1] instead of sorting
            available_pool_ids = set(l[1] for l in all_labels if l[0] == method)
            pool_ids = [pid for pid in [0, 1] if pid in available_pool_ids]
            # Add any other pool IDs not in [0, 1] (shouldn't happen, but safe)
            for pid in sorted(available_pool_ids):
                if pid not in pool_ids:
                    pool_ids.append(pid)
            
            for p_idx, pool_id in enumerate(pool_ids):
                mask = np.array([l == (method, pool_id) for l in all_labels])
                if mask.sum() == 0:
                    continue
                color = colors[p_idx % len(colors)]
                marker = markers[m_idx % len(markers)]
                label = f'{method} P{pool_id}'
                if method == 'Single Pool':
                    alpha = 0.4
                else:
                    alpha = 0.8
                ax1.scatter(pca_emb[mask, 0], pca_emb[mask, 1], c=color, marker=marker, label=label, alpha=alpha, s=60)
                ax2.scatter(tsne_emb[mask, 0], tsne_emb[mask, 1], c=color, marker=marker, label=label, alpha=alpha, s=60)
        ax1.set_title(f'{title}PCA (Top{n})')
        ax1.legend(fontsize=10, ncol=3)
        ax1.grid(True, alpha=0.3)
        ax2.set_title(f'{title}t-SNE (Top{n})')
        ax2.legend(fontsize=10, ncol=3)
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    Saved: {output_path}")

    def plot_topn_embeddings_by_score(all_progs_by_method, embedder, output_path, title="", n=100):
        """
        Top-N embedding plots (PCA/t-SNE) colored by score on a log scale.
        """
        all_codes, all_scores = [], []
        for _, progs in all_progs_by_method.items():
            top_progs = get_top_n(progs, n)
            for prog in top_progs:
                all_codes.append(get_program_code(prog))
                all_scores.append(prog.get('score', np.nan))

        if len(all_codes) < 2:
            return

        embeddings = embedder.embed_codes(all_codes)
        if len(embeddings) < 2 or np.std(embeddings) < 1e-10:
            return

        pca = PCA(n_components=2, random_state=42)
        pca_emb = pca.fit_transform(embeddings)

        perplexity = min(30, len(embeddings) - 1)
        if perplexity >= 5:
            try:
                tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, max_iter=1000)
                tsne_emb = tsne.fit_transform(embeddings)
            except Exception:
                tsne_emb = pca_emb
        else:
            tsne_emb = pca_emb

        colors, sm, _, _ = _prepare_log_scaled_colors(all_scores)
        if colors is None:
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
        ax1.scatter(pca_emb[:, 0], pca_emb[:, 1], c=colors, s=60)
        ax2.scatter(tsne_emb[:, 0], tsne_emb[:, 1], c=colors, s=60)

        ax1.set_title(f'{title}PCA (Top{n}, colored by score)')
        ax2.set_title(f'{title}t-SNE (Top{n}, colored by score)')
        for ax in (ax1, ax2):
            ax.grid(True, alpha=0.3)

        cbar = fig.colorbar(sm, ax=[ax1, ax2], shrink=0.8)
        cbar.set_label("log10(shifted score)")

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    Saved: {output_path}")

    # Utility for diversity summary + numeric results (for aggregation)
    def summary_table_for_problem(
        problem: str,
        all_results: dict,
        method_names: list,
        step: int = None,
        pool_names: list = None,
        top_n: int = 100,
        return_as_dict: bool = False,
        acc_top10: dict = None,
        acc_top100: dict = None,
    ):
        def is_valid(v):
            return v is not None and not (isinstance(v, float) and np.isnan(v))
        methods = method_names
        res = all_results[problem]
        lines = []
        lines.append("| Method      | Diversity (All)        | Diversity (Pool 0 / Pool 1) [Weighted avg] | Diversity (Top-100) | Diversity (Top-100 Pool 0 / Pool 1) [Weighted avg] |")
        lines.append("|-------------|------------------------|---------------------------------------------|----------------------|-----------------------------------------------------|")
        num_results = {}
        score_results = {}

        for method in methods:
            available_steps = sorted(list(res["diversity_over_time"][method].keys()))
            final_step = step if (step is not None and step in available_steps) else (available_steps[-1] if available_steps else None)
            if final_step is None:
                lines.append(f"| {method} | - | - | - | - |")
                num_results[method] = dict(
                    div_all=None, div_p0=None, div_p1=None, pools_weighted_avg=None,
                    div_topn=None, div_topn_p0=None, div_topn_p1=None, pools_topn_weighted_avg=None
                )
                score_results[method] = dict(
                    best=None, top10_avg=None, top10_med=None, top100_avg=None, top100_med=None
                )
                continue
            div_all = res["diversity_over_time"][method].get(final_step, None)
            div_all_str = f"{div_all:.4f}" if is_valid(div_all) else "-"
            pool_divs = res["diversity_over_time_pools"][method]
            div_p0 = pool_divs.get(0, {}).get(final_step, None)
            div_p1 = pool_divs.get(1, {}).get(final_step, None)
            n0 = len(res["diversity_over_time_pools"][method].get(0, {}))
            n1 = len(res["diversity_over_time_pools"][method].get(1, {}))
            weighted_avg = None
            num0 = num1 = 0
            if 0 in pool_divs and final_step in pool_divs[0]:
                num0 = n0 if n0 > 0 else 1
            if 1 in pool_divs and final_step in pool_divs[1]:
                num1 = n1 if n1 > 0 else 1
            vals = []
            nums = []
            if is_valid(div_p0):
                vals.append(div_p0)
                nums.append(num0)
            if is_valid(div_p1):
                vals.append(div_p1)
                nums.append(num1)
            if len(vals) == 2 and sum(nums) > 0:
                weighted_avg = (vals[0]*nums[0] + vals[1]*nums[1]) / (nums[0] + nums[1])
            elif len(vals) > 0:
                weighted_avg = np.mean(vals)
            if is_valid(div_p0) and is_valid(div_p1):
                pools_str = f"{div_p0:.4f} / {div_p1:.4f}"
                avg_str = f" ({weighted_avg:.4f})" if is_valid(weighted_avg) else ""
            elif is_valid(div_p0):
                pools_str = f"{div_p0:.4f}"
                avg_str = ""
            elif is_valid(div_p1):
                pools_str = f"{div_p1:.4f}"
                avg_str = ""
            else:
                pools_str = "-"
                avg_str = ""
            pools_summary = pools_str + avg_str
            div_topn = res["diversity_topn_over_time"][method].get(final_step, None)
            div_topn_str = f"{div_topn:.4f}" if is_valid(div_topn) else "-"

            pool_topn_divs = res["diversity_topn_over_time_pools"][method]
            div_topn_p0 = pool_topn_divs.get(0, {}).get(final_step, None)
            div_topn_p1 = pool_topn_divs.get(1, {}).get(final_step, None)
            n0_topn = len(res["diversity_topn_over_time_pools"][method].get(0, {}))
            n1_topn = len(res["diversity_topn_over_time_pools"][method].get(1, {}))
            num0_topn = n0_topn if (0 in pool_topn_divs and final_step in pool_topn_divs[0]) else 0
            num1_topn = n1_topn if (1 in pool_topn_divs and final_step in pool_topn_divs[1]) else 0
            vals_topn = []
            nums_topn = []
            if is_valid(div_topn_p0):
                vals_topn.append(div_topn_p0)
                nums_topn.append(num0_topn)
            if is_valid(div_topn_p1):
                vals_topn.append(div_topn_p1)
                nums_topn.append(num1_topn)
            if len(vals_topn) == 2 and sum(nums_topn) > 0:
                pools_topn_weighted_avg = (vals_topn[0]*nums_topn[0] + vals_topn[1]*nums_topn[1]) / (nums_topn[0] + nums_topn[1])
            elif len(vals_topn) > 0:
                pools_topn_weighted_avg = np.mean(vals_topn)
            else:
                pools_topn_weighted_avg = None
            if is_valid(div_topn_p0) and is_valid(div_topn_p1):
                pools_topn_str = f"{div_topn_p0:.4f} / {div_topn_p1:.4f}"
                avg_topn_str = f" ({pools_topn_weighted_avg:.4f})" if is_valid(pools_topn_weighted_avg) else ""
            elif is_valid(div_topn_p0):
                pools_topn_str = f"{div_topn_p0:.4f}"
                avg_topn_str = ""
            elif is_valid(div_topn_p1):
                pools_topn_str = f"{div_topn_p1:.4f}"
                avg_topn_str = ""
            else:
                pools_topn_str = "-"
                avg_topn_str = ""
            pools_topn_summary = pools_topn_str + avg_topn_str

            lines.append(f"| {method:11s} | {div_all_str:22s} | {pools_summary:43s} | {div_topn_str:20s} | {pools_topn_summary:49s} |")
            num_results[method] = dict(
                div_all=div_all,
                div_p0=div_p0, div_p1=div_p1,
                pools_weighted_avg=weighted_avg,
                div_topn=div_topn,
                div_topn_p0=div_topn_p0, div_topn_p1=div_topn_p1,
                pools_topn_weighted_avg=pools_topn_weighted_avg
            )
            score_results[method] = dict(
                best=None,
                top10_avg=None,
                top10_med=None,
                top100_avg=None,
                top100_med=None,
            )
        if return_as_dict:
            return '\n'.join(lines), num_results, score_results
        return '\n'.join(lines)
# 
    BIOPOP_DATASET_PATH = "datasets/bio-pop-growth-01142025_split"

    nmse_denoms = load_nmse_denoms_biopopgrowth(BIOPOP_DATASET_PATH, problem_names)

    for emb_type in embedding_types:
        print(f"\n{'#'*70}\nEMBEDDING: {emb_type}\n{'#'*70}")
        embedder = CodeEmbedder(model_type=emb_type)
        emb_name = embedder.display_name
        emb_dir = os.path.join(output_dir, emb_name)
        os.makedirs(emb_dir, exist_ok=True)
        all_problem_final_tables = {}
        all_problem_score_tables = {}
        all_problem_score_vals = {}
        all_problem_acc10_vals = {}
        all_problem_acc100_vals = {}
        all_problem_acc1_vals = {}
        all_problem_prog_acc_vals = {}
        problems_with_results = []
        problem_aggregate_data = {}

        for problem in problem_names:
            print(f"\n{'='*60}\n{problem} ({emb_name})\n{'='*60}")
            prob_dir = os.path.join(emb_dir, problem)
            iter_dir = os.path.join(prob_dir, 'iterations')
            topn_iter_dir = os.path.join(prob_dir, 'iterations_top100')
            os.makedirs(iter_dir, exist_ok=True)
            os.makedirs(topn_iter_dir, exist_ok=True)

            all_snapshots = {}
            all_steps = set()
            for method, run_dir in method_run_dirs.items():
                snaps = load_snapshots_at_steps(run_dir, problem, config.sample_steps)
                all_snapshots[method] = snaps
                all_steps.update(snaps.keys())
                print(f"  {method}: {len(snaps)} snapshots")

            if not all_steps:
                continue

            sorted_steps = sorted(all_steps)
            print(f"  Steps: {sorted_steps}")

            diversity_over_time = {m: {} for m in methods}
            score_over_time = {m: {} for m in methods}
            diversity_topn_over_time = {m: {} for m in methods}
            score_top100_over_time = {m: {} for m in methods}
            score_top10_over_time = {m: {} for m in methods}
            diversity_over_time_pools = {m: {} for m in methods}
            score_over_time_pools = {m: {} for m in methods}
            diversity_topn_over_time_pools = {m: {} for m in methods}
            score_top100_over_time_pools = {m: {} for m in methods}
            score_top10_over_time_pools = {m: {} for m in methods}

            method_top10_scores = {m: None for m in methods}
            method_top100_scores = {m: None for m in methods}

            method_acc10 = {m: None for m in methods}
            method_acc100 = {m: None for m in methods}
            method_acc1 = {m: None for m in methods}

            # Per-program accuracy (full buffer) at the final step for each method
            method_prog_acc_each = {m: None for m in methods}
            method_prog_scores_each = {m: None for m in methods}

            try:
                problem_task = get_biopop_task(problem, BIOPOP_DATASET_PATH)
                test_samples = getattr(problem_task, "test_samples", None)
            except Exception:
                problem_task = None
                test_samples = None
            if problem_task is None or test_samples is None:
                print(f"Warning: Could not load problem task for accuracy eval for {problem}. Skipping acc-to-threshold reporting for this problem.")
            else:
                test_samples = np.array(test_samples)

            for step in sorted_steps:
                progs_at_step = {}
                progs_at_step_method_pool = {m: {} for m in methods}
                for method in methods:
                    snap = all_snapshots.get(method, {}).get(step, {})
                    found_progs = extract_programs(snap) if snap else []
                    progs_at_step[method] = found_progs
                    pool_map = {}
                    for prog in found_progs:
                        pool_id = prog.get('pool_id', 0)
                        if pool_id not in pool_map:
                            pool_map[pool_id] = []
                        pool_map[pool_id].append(prog)
                    progs_at_step_method_pool[method] = pool_map
                for method, progs in progs_at_step.items():
                    if progs:
                        codes = [get_program_code(p) for p in progs]
                        embs = embedder.embed_codes(codes)
                        div = compute_diversity(embs)
                        diversity_over_time[method][step] = div
                        top_progs = get_top_n(progs, 1)
                        best_score = top_progs[0].get('score') if top_progs else None
                        score_over_time[method][step] = best_score

                        topn = get_top_n(progs, TOP_N)
                        if topn:
                            topn_codes = [get_program_code(p) for p in topn]
                            topn_embs = embedder.embed_codes(topn_codes)
                            topn_div = compute_diversity(topn_embs)
                            avg_top100 = np.median([p.get('score') for p in topn if p.get('score') is not None]) if topn else None
                            top100_scores_step = [p.get('score') for p in topn if p.get('score') is not None]
                        else:
                            topn_div = None
                            avg_top100 = None
                            top100_scores_step = []
                        diversity_topn_over_time[method][step] = topn_div
                        score_top100_over_time[method][step] = avg_top100

                        top10 = get_top_n(progs, TOP_10)
                        if top10:
                            avg_top10 = np.median([p.get('score') for p in top10 if p.get('score') is not None]) if top10 else None
                            top10_scores_step = [p.get('score') for p in top10 if p.get('score') is not None]
                        else:
                            avg_top10 = None
                            top10_scores_step = []
                        score_top10_over_time[method][step] = avg_top10

                        if step == sorted_steps[-1]:
                            method_top10_scores[method] = top10_scores_step
                            method_top100_scores[method] = top100_scores_step
                            if test_samples is not None:
                                method_acc10[method] = get_acc_mean_for_proglist(get_top_n(progs, TOP_10), problem_task, test_samples)
                                method_acc100[method] = get_acc_mean_for_proglist(get_top_n(progs, TOP_N), problem_task, test_samples)
                                # Accuracy-to-threshold for best-score (top-1) program
                                if top_progs:
                                    best_prog = top_progs[0]
                                    method_acc1[method] = get_program_acc_to_threshold(get_program_code(best_prog), test_samples, problem_task)
                                else:
                                    method_acc1[method] = None
                                # Accuracy-to-threshold for every program in the final-step buffer
                                per_prog_acc = []
                                per_prog_scores = []
                                for prog in progs:
                                    per_prog_scores.append(prog.get('score', None))
                                    acc_val = get_program_acc_to_threshold(get_program_code(prog), test_samples, problem_task)
                                    per_prog_acc.append(acc_val)
                                method_prog_acc_each[method] = per_prog_acc
                                method_prog_scores_each[method] = per_prog_scores
                            else:
                                method_acc10[method] = None
                                method_acc100[method] = None
                                method_acc1[method] = None

                for method, pool_map in progs_at_step_method_pool.items():
                    for pool_id, pool_progs in pool_map.items():
                        codes = [get_program_code(p) for p in pool_progs]
                        embs = embedder.embed_codes(codes) if codes else np.array([])
                        div = compute_diversity(embs) if len(codes) > 0 else None
                        if pool_id not in diversity_over_time_pools[method]:
                            diversity_over_time_pools[method][pool_id] = {}
                        diversity_over_time_pools[method][pool_id][step] = div
                        top_progs = get_top_n(pool_progs, 1)
                        best_score = top_progs[0].get('score') if top_progs else None
                        if pool_id not in score_over_time_pools[method]:
                            score_over_time_pools[method][pool_id] = {}
                        score_over_time_pools[method][pool_id][step] = best_score
                        topn = get_top_n(pool_progs, TOP_N)
                        if topn:
                            topn_codes = [get_program_code(p) for p in topn]
                            topn_embs = embedder.embed_codes(topn_codes) if topn_codes else np.array([])
                            topn_div = compute_diversity(topn_embs) if len(topn_codes) > 0 else None
                            avg_top100 = np.median([p.get('score') for p in topn if p.get('score') is not None]) if topn else None
                        else:
                            topn_div = None
                            avg_top100 = None
                        if pool_id not in diversity_topn_over_time_pools[method]:
                            diversity_topn_over_time_pools[method][pool_id] = {}
                        if pool_id not in score_top100_over_time_pools[method]:
                            score_top100_over_time_pools[method][pool_id] = {}
                        diversity_topn_over_time_pools[method][pool_id][step] = topn_div
                        score_top100_over_time_pools[method][pool_id][step] = avg_top100
                        top10 = get_top_n(pool_progs, TOP_10)
                        if top10:
                            avg_top10 = np.median([p.get('score') for p in top10 if p.get('score') is not None]) if top10 else None
                        else:
                            avg_top10 = None
                        if pool_id not in score_top10_over_time_pools[method]:
                            score_top10_over_time_pools[method][pool_id] = {}
                        score_top10_over_time_pools[method][pool_id][step] = avg_top10

                if any(progs_at_step.values()):
                    print(f"  Step {step}...")
                    plot_embeddings(progs_at_step, method_colors, embedder,
                        os.path.join(iter_dir, f'step_{step:06d}.pdf'), f'{problem} Step {step} - ')
                    # plot_embeddings_by_score(
                    #     progs_at_step,
                    #     embedder,
                    #     os.path.join(iter_dir, f'step_{step:06d}_by_score.png'),
                    #     f'{problem} Step {step} - '
                    # )
                    # plot_topn_embeddings(progs_at_step, method_colors, embedder,
                    #     os.path.join(topn_iter_dir, f'step_{step:06d}.png'),
                    #     f'{problem} Step {step} - ', n=TOP_N)
                    # plot_topn_embeddings_by_score(
                    #     progs_at_step,
                    #     embedder,
                    #     os.path.join(topn_iter_dir, f'step_{step:06d}_by_score.png'),
                    #     f'{problem} Step {step} - ',
                    #     n=TOP_N
                    # )

            print("  Creating total/aggregate evolution plots...")
            plot_evolution(diversity_over_time, method_colors, os.path.join(prob_dir, 'diversity_evolution.png'),
                'Mean Pairwise Distance', f'{problem} - Diversity')
            plot_evolution(diversity_topn_over_time, method_colors,
                os.path.join(prob_dir, f'diversity_top{TOP_N}_evolution.png'),
                f'Mean Pairwise Distance (Top{TOP_N})', f'{problem} - Top{TOP_N} Diversity')
            plot_evolution(score_over_time, method_colors, os.path.join(prob_dir, 'score_evolution.png'),
                'Best Score', f'{problem} - Score')
            plot_evolution(score_top100_over_time, method_colors,
                os.path.join(prob_dir, 'score_top100_evolution.png'), 'Average Top100 Score', f'{problem} - Avg Top100 Score')
            plot_evolution(score_top10_over_time, method_colors,
                os.path.join(prob_dir, 'score_top10_evolution.png'), 'Average Top10 Score', f'{problem} - Avg Top10 Score')

            print("  Creating per-pool evolution plots...")
            plot_pool_evolution(diversity_over_time_pools, method_colors, os.path.join(prob_dir, 'diversity_per_pool_evolution.png'),
                'Mean Pairwise Distance', f'{problem} - Diversity (Per Pool)')
            plot_pool_evolution(diversity_topn_over_time_pools, method_colors,
                os.path.join(prob_dir, f'diversity_top{TOP_N}_per_pool_evolution.png'),
                f'Mean Pairwise Distance (Top{TOP_N})', f'{problem} - Top{TOP_N} Diversity (Per Pool)')
            plot_pool_evolution(score_over_time_pools, method_colors, os.path.join(prob_dir, 'score_per_pool_evolution.png'),
                'Best Score', f'{problem} - Score (Per Pool)')
            plot_pool_evolution(score_top100_over_time_pools, method_colors,
                os.path.join(prob_dir, 'score_top100_per_pool_evolution.png'), 'Average Top100 Score', f'{problem} - Avg Top100 Score (Per Pool)')
            plot_pool_evolution(score_top10_over_time_pools, method_colors,
                os.path.join(prob_dir, 'score_top10_per_pool_evolution.png'), 'Average Top10 Score', f'{problem} - Avg Top10 Score (Per Pool)')

            all_results[problem] = {
                'diversity_over_time': diversity_over_time,
                'diversity_topn_over_time': diversity_topn_over_time,
                'score_over_time': score_over_time,
                'score_top100_over_time': score_top100_over_time,
                'score_top10_over_time': score_top10_over_time,
                'diversity_over_time_pools': diversity_over_time_pools,
                'diversity_topn_over_time_pools': diversity_topn_over_time_pools,
                'score_over_time_pools': score_over_time_pools,
                'score_top100_over_time_pools': score_top100_over_time_pools,
                'score_top10_over_time_pools': score_top10_over_time_pools,
            }
            method_names = list(methods.keys())
            problems_with_results.append(problem)

            all_problem_acc10_vals[problem] = method_acc10.copy()
            all_problem_acc100_vals[problem] = method_acc100.copy()
            all_problem_acc1_vals[problem] = method_acc1.copy()
            # Store per-program accuracies for this problem (only if computed)
            prog_acc_problem = {}
            for m in method_names:
                if method_prog_acc_each[m] is not None:
                    prog_acc_problem[m] = {
                        "final_step": sorted_steps[-1],
                        "scores": method_prog_scores_each[m],
                        "accuracy": method_prog_acc_each[m],
                    }
            all_problem_prog_acc_vals[problem] = prog_acc_problem

            final_table, per_method_results, score_table_empty = summary_table_for_problem(
                problem, all_results, method_names, return_as_dict=True,
                acc_top10=method_acc10, acc_top100=method_acc100
            )
            all_problem_final_tables[problem] = final_table
            problem_aggregate_data[problem] = per_method_results
            score_table_lines = []
            score_table_lines.append("| Method      | Best Score | Top10 Avg | Top10 Median | Top100 Avg | Top100 Median |")
            score_table_lines.append("|-------------|------------|-----------|--------------|------------|---------------|")
            score_vals = {}
            for method in method_names:
                scores10 = method_top10_scores[method] if method in method_top10_scores else None
                scores100 = method_top100_scores[method] if method in method_top100_scores else None
                best_score = score_over_time[method][sorted_steps[-1]] if sorted_steps and method in score_over_time and sorted_steps[-1] in score_over_time[method] else None
                top10avg = np.mean(scores10) if scores10 and len(scores10) else None
                top10med = np.median(scores10) if scores10 and len(scores10) else None
                top100avg = np.mean(scores100) if scores100 and len(scores100) else None
                top100med = np.median(scores100) if scores100 and len(scores100) else None
                fmt = lambda v: f"{v:.6g}" if v is not None and not np.isnan(v) else "-"
                score_table_lines.append(f"| {method:11s} | {fmt(best_score):10s} | {fmt(top10avg):9s} | {fmt(top10med):12s} | {fmt(top100avg):10s} | {fmt(top100med):13s} |")
                score_vals[method] = dict(
                    best=best_score,
                    top10_avg=top10avg,
                    top10_med=top10med,
                    top100_avg=top100avg,
                    top100_med=top100med
                )
            score_table_str = '\n'.join(score_table_lines)
            all_problem_score_tables[problem] = score_table_str
            all_problem_score_vals[problem] = score_vals

            normed_scores = normalize_scores_per_problem({problem: score_vals}, nmse_denoms)[problem]
            normed_score_table_lines = []
            normed_score_table_lines.append("| Method      | Best -NMSE | Top10 Avg -NMSE | Top10 Median -NMSE | Top100 Avg -NMSE | Top100 Median -NMSE |")
            normed_score_table_lines.append("|-------------|------------|-----------------|--------------------|------------------|---------------------|")
            for method in method_names:
                norm_d = normed_scores[method]
                fmt = lambda v: f"{v:.6g}" if v is not None and not np.isnan(v) else "-"
                normed_score_table_lines.append(
                    f"| {method:11s} | {fmt(norm_d['best']):10s} | {fmt(norm_d['top10_avg']):15s} | {fmt(norm_d['top10_med']):18s} | {fmt(norm_d['top100_avg']):16s} | {fmt(norm_d['top100_med']):19s} |"
                )
            normed_score_table_str = '\n'.join(normed_score_table_lines)

            # Separate Accuracy-to-threshold table
            acc1 = method_acc1
            acc10 = method_acc10
            acc100 = method_acc100
            acc_table_lines = []
            acc_table_lines.append("## Top-10 and Top-100 Accuracy-to-Threshold\n")
            acc_table_lines.append("| Method      | Top1 Acc-to-thresh | Top10 Acc-to-thresh | Top100 Acc-to-thresh |")
            acc_table_lines.append("|-------------|--------------------|---------------------|----------------------|")
            for method in method_names:
                av1 = acc1.get(method, None)
                av10 = acc10.get(method, None)
                av100 = acc100.get(method, None)
                av1s = f"{av1:.3f}" if av1 is not None and not np.isnan(av1) else "-"
                av10s = f"{av10:.3f}" if av10 is not None and not np.isnan(av10) else "-"
                av100s = f"{av100:.3f}" if av100 is not None and not np.isnan(av100) else "-"
                acc_table_lines.append(f"| {method:11s} | {av1s:18s} | {av10s:19s} | {av100s:20s} |")
            acc_table_str = '\n'.join(acc_table_lines)

            problem_md_path = os.path.join(emb_dir, f"summary_{problem}.md")
            with open(problem_md_path, 'w') as fmd:
                fmd.write(f"# Diversity Summary for {problem}\n\n")
                fmd.write(final_table)
                fmd.write("\n\n")
                fmd.write("## Score Comparison Table\n\n")
                fmd.write(score_table_str)
                fmd.write("\n\n")
                fmd.write("## Normalized Score Comparison Table (-NMSE)\n\n")
                fmd.write(normed_score_table_str)
                fmd.write("\n\n")
                # Write the new Accuracy-to-threshold table (as a separate block)
                fmd.write(acc_table_str)
                fmd.write("\n")
            print(f"  Wrote summary .md table for {problem} to: {problem_md_path}")

        normed_scores = normalize_scores_per_problem(all_problem_score_vals, nmse_denoms)

        print("\n" + "=" * 70 + "\nGENERATING FINAL REPORT (AVERAGE OVER ALL PROBLEMS)\n" + "=" * 70)
        report_path = os.path.join(output_dir, f'FINAL_REPORT_{emb_name}.md')
        with open(report_path, 'w') as f:
            f.write(f"# Multi-Method Diversity Analysis (Averaged Across Problems)\n\n")
            f.write(f"**Methods**: {', '.join(methods.keys())}\n\n")
            for problem in problems_with_results:
                f.write(f"## {problem}\n\n")
                f.write("See plots in respective directories.\n\n")
                f.write("\n### Diversity Summary Table\n")
                f.write(all_problem_final_tables[problem])
                f.write("\n\n")
                f.write("### Score Comparison Table\n")
                f.write(all_problem_score_tables[problem])
                f.write("\n\n")
                normed_scores_this = normalize_scores_per_problem(
                    {problem: all_problem_score_vals[problem]}, nmse_denoms
                )[problem]
                normed_score_table_lines = []
                normed_score_table_lines.append("| Method      | Best -NMSE | Top10 Avg -NMSE | Top10 Median -NMSE | Top100 Avg -NMSE | Top100 Median -NMSE |")
                normed_score_table_lines.append("|-------------|------------|-----------------|--------------------|------------------|---------------------|")
                for method in methods.keys():
                    norm_d = normed_scores_this[method]
                    fmt = lambda v: f"{v:.6g}" if v is not None and not np.isnan(v) else "-"
                    normed_score_table_lines.append(
                        f"| {method:11s} | {fmt(norm_d['best']):10s} | {fmt(norm_d['top10_avg']):15s} | {fmt(norm_d['top10_med']):18s} | {fmt(norm_d['top100_avg']):16s} | {fmt(norm_d['top100_med']):19s} |"
                    )
                normed_score_table_str = '\n'.join(normed_score_table_lines)
                f.write("### Normalized Score Comparison Table (-NMSE)\n\n")
                f.write(normed_score_table_str)
                f.write("\n\n")
                # Write the per-problem acc-threshold table as a separate block
                acc1 = all_problem_acc1_vals.get(problem, {})
                acc10 = all_problem_acc10_vals.get(problem, {})
                acc100 = all_problem_acc100_vals.get(problem, {})
                lines = ["### Top-1, Top-10 and Top-100 Accuracy-to-Threshold\n"]
                lines.append("| Method      | Top1 Acc-to-thresh | Top10 Acc-to-thresh | Top100 Acc-to-thresh |")
                lines.append("|-------------|--------------------|---------------------|----------------------|")
                for method in methods.keys():
                    av1 = acc1.get(method, None)
                    av10 = acc10.get(method, None)
                    av100 = acc100.get(method, None)
                    av1s = f"{av1:.3f}" if av1 is not None and not np.isnan(av1) else "-"
                    av10s = f"{av10:.3f}" if av10 is not None and not np.isnan(av10) else "-"
                    av100s = f"{av100:.3f}" if av100 is not None and not np.isnan(av100) else "-"
                    lines.append(f"| {method:11s} | {av1s:18s} | {av10s:19s} | {av100s:20s} |")
                acc_table_str = '\n'.join(lines)
                f.write(acc_table_str)
                f.write("\n\n")
                f.write(f"_(See also: `{emb_dir}/summary_{problem}.md`)_\n\n")

            f.write("\n# Average Results Across Problems (for each method)\n")
            method_names = list(methods.keys())
            agg_header = "| Method      | Mean Diversity (All) | Mean Pool 0 | Mean Pool 1 | Mean Weighted Pool | Mean Diversity (Top-100) | Mean Top-100 Pool 0 | Mean Top-100 Pool 1 | Mean Weighted Top-100 Pool |\n"
            agg_header += "|-------------|----------------------|-------------|-------------|--------------------|--------------------------|----------------------|----------------------|---------------------------|\n"
            f.write(agg_header)
            for method in method_names:
                list_div_all = []
                list_p0 = []
                list_p1 = []
                list_pavg = []
                list_topn = []
                list_topn_p0 = []
                list_topn_p1 = []
                list_topn_pavg = []
                def is_valid_agg(v):
                    return v is not None and not (isinstance(v, float) and np.isnan(v))
                for problem in problems_with_results:
                    d = problem_aggregate_data[problem][method]
                    if is_valid_agg(d['div_all']):
                        list_div_all.append(d['div_all'])
                    if is_valid_agg(d['div_p0']):
                        list_p0.append(d['div_p0'])
                    if is_valid_agg(d['div_p1']):
                        list_p1.append(d['div_p1'])
                    if is_valid_agg(d['pools_weighted_avg']):
                        list_pavg.append(d['pools_weighted_avg'])
                    if is_valid_agg(d['div_topn']):
                        list_topn.append(d['div_topn'])
                    if is_valid_agg(d['div_topn_p0']):
                        list_topn_p0.append(d['div_topn_p0'])
                    if is_valid_agg(d['div_topn_p1']):
                        list_topn_p1.append(d['div_topn_p1'])
                    if is_valid_agg(d['pools_topn_weighted_avg']):
                        list_topn_pavg.append(d['pools_topn_weighted_avg'])
                avg_div_all = np.nanmean(list_div_all) if list_div_all else None
                avg_p0 = np.nanmean(list_p0) if list_p0 else None
                avg_p1 = np.nanmean(list_p1) if list_p1 else None
                avg_pavg = np.nanmean(list_pavg) if list_pavg else None
                avg_topn = np.nanmean(list_topn) if list_topn else None
                avg_topn_p0 = np.nanmean(list_topn_p0) if list_topn_p0 else None
                avg_topn_p1 = np.nanmean(list_topn_p1) if list_topn_p1 else None
                avg_topn_pavg = np.nanmean(list_topn_pavg) if list_topn_pavg else None
                def fmt(v):
                    return f"{v:.4f}" if v is not None and not np.isnan(v) else "-"
                f.write(
                    f"| {method:11s} | {fmt(avg_div_all):22s} | {fmt(avg_p0):11s} | {fmt(avg_p1):11s} | {fmt(avg_pavg):18s} | {fmt(avg_topn):24s} | {fmt(avg_topn_p0):20s} | {fmt(avg_topn_p1):20s} | {fmt(avg_topn_pavg):25s} |\n"
                )
            f.write("\n\n")

            f.write("## Average Score Comparison Across Problems (Normalized Per Problem: -NMSE)\n\n")
            f.write(
                "*For each problem, scores are normalized to -NMSE by dividing by the test MSE of the zero function using the BioPopGrowth loader.*\n\n"
            )
            agg_score_header = "| Method      | Avg Best -NMSE | Avg Top10 Avg -NMSE | Avg Top10 Median -NMSE | Avg Top100 Avg -NMSE | Avg Top100 Median -NMSE |\n"
            agg_score_header += "|-------------|----------------|---------------------|------------------------|----------------------|-------------------------|\n"
            f.write(agg_score_header)
            for method in method_names:
                bests_nmse, top10avg_nmse, top10med_nmse, top100avg_nmse, top100med_nmse = [], [], [], [], []
                def is_valid_agg(v):
                    return v is not None and not (isinstance(v, float) and np.isnan(v))
                for problem in problems_with_results:
                    d = normed_scores[problem][method]
                    if is_valid_agg(d['best']):
                        bests_nmse.append(d['best'])
                    if is_valid_agg(d['top10_avg']):
                        top10avg_nmse.append(d['top10_avg'])
                    if is_valid_agg(d['top10_med']):
                        top10med_nmse.append(d['top10_med'])
                    if is_valid_agg(d['top100_avg']):
                        top100avg_nmse.append(d['top100_avg'])
                    if is_valid_agg(d['top100_med']):
                        top100med_nmse.append(d['top100_med'])
                def fmt2(v):
                    return f"{v:.6g}" if v is not None and not np.isnan(v) else "-"
                f.write(
                    f"| {method:11s} | {fmt2(np.mean(bests_nmse) if bests_nmse else None):16s} | {fmt2(np.mean(top10avg_nmse) if top10avg_nmse else None):19s} | {fmt2(np.mean(top10med_nmse) if top10med_nmse else None):22s} | {fmt2(np.mean(top100avg_nmse) if top100avg_nmse else None):20s} | {fmt2(np.mean(top100med_nmse) if top100med_nmse else None):23s} |\n"
                )

            f.write("\n\n")
            f.write("## [Reference] Average Raw Score Comparison (Mean -MSE, unnormalized)\n\n")
            agg_score_header2 = "| Method      | Avg Best Score | Avg Top10 Avg | Avg Top10 Median | Avg Top100 Avg | Avg Top100 Median |\n"
            agg_score_header2 += "|-------------|----------------|---------------|------------------|----------------|-------------------|\n"
            f.write(agg_score_header2)
            for method in method_names:
                bests_raw, top10_avgs, top10_meds, top100_avgs, top100_meds = [], [], [], [], []
                def is_valid_agg(v):
                    return v is not None and not (isinstance(v, float) and np.isnan(v))
                for problem in problems_with_results:
                    d = all_problem_score_vals[problem][method]
                    if is_valid_agg(d['best']):
                        bests_raw.append(d['best'])
                    if is_valid_agg(d['top10_avg']):
                        top10_avgs.append(d['top10_avg'])
                    if is_valid_agg(d['top10_med']):
                        top10_meds.append(d['top10_med'])
                    if is_valid_agg(d['top100_avg']):
                        top100_avgs.append(d['top100_avg'])
                    if is_valid_agg(d['top100_med']):
                        top100_meds.append(d['top100_med'])
                def fmt3(v):
                    return f"{v:.6g}" if v is not None and not np.isnan(v) else "-"
                f.write(
                    f"| {method:11s} | {fmt3(np.mean(bests_raw) if bests_raw else None):14s} | {fmt3(np.mean(top10_avgs) if top10_avgs else None):13s} | {fmt3(np.mean(top10_meds) if top10_meds else None):16s} | {fmt3(np.mean(top100_avgs) if top100_avgs else None):14s} | {fmt3(np.mean(top100_meds) if top100_meds else None):17s} |\n"
                )

            f.write("\n\n")
            # --- Aggregate Accuracy-to-Threshold table (standalone, separated)
            f.write("## Average Accuracy-to-Threshold Across Problems (Top-1, Top-10 and Top-100)\n")
            f.write("| Method      | Mean Top-1 Acc-to-thresh | Mean Top-10 Acc-to-thresh | Mean Top-100 Acc-to-thresh |\n")
            f.write("|-------------|---------------------------|---------------------------|----------------------------|\n")
            for method in method_names:
                acc1_list, acc10_list, acc100_list = [], [], []
                for problem in problems_with_results:
                    av1 = all_problem_acc1_vals.get(problem, {}).get(method, None)
                    av10 = all_problem_acc10_vals.get(problem, {}).get(method, None)
                    av100 = all_problem_acc100_vals.get(problem, {}).get(method, None)
                    if av1 is not None and not np.isnan(av1):
                        acc1_list.append(av1)
                    if av10 is not None and not np.isnan(av10):
                        acc10_list.append(av10)
                    if av100 is not None and not np.isnan(av100):
                        acc100_list.append(av100)
                av1agg = np.nanmean(acc1_list) if acc1_list else None
                av10agg = np.nanmean(acc10_list) if acc10_list else None
                av100agg = np.nanmean(acc100_list) if acc100_list else None
                av1str = f"{av1agg:.3f}" if av1agg is not None and not np.isnan(av1agg) else "-"
                av10str = f"{av10agg:.3f}" if av10agg is not None and not np.isnan(av10agg) else "-"
                av100str = f"{av100agg:.3f}" if av100agg is not None and not np.isnan(av100agg) else "-"
                f.write(f"| {method:11s} | {av1str:27s} | {av10str:27s} | {av100str:28s} |\n")

            f.write("\n\n")
            f.write("## Figures\n\n")
            f.write("- `[embedder]/[problem]/iterations/step_XXXXXX.png` - Embedding plots at each step (full buffer)\n")
            f.write("- `[embedder]/[problem]/iterations_top100/step_XXXXXX.png` - Embedding plots at each step (top 100)\n")
            f.write("- `[embedder]/[problem]/diversity_evolution.png` - Diversity over time (total/aggregate)\n")
            f.write(f"- `[embedder]/[problem]/diversity_top{TOP_N}_evolution.png` - Diversity over time (top {TOP_N}, aggregate)\n")
            f.write("- `[embedder]/[problem]/score_evolution.png` - Best Score evolution (total/aggregate)\n")
            f.write("- `[embedder]/[problem]/score_top100_evolution.png` - Average Top100 Score evolution (aggregate)\n")
            f.write("- `[embedder]/[problem]/score_top10_evolution.png` - Average Top10 Score evolution (aggregate)\n")
            f.write("- `[embedder]/[problem]/diversity_per_pool_evolution.png` - Diversity (per pool curves)\n")
            f.write(f"- `[embedder]/[problem]/diversity_top{TOP_N}_per_pool_evolution.png` - Diversity for top {TOP_N} (per pool curves)\n")
            f.write("- `[embedder]/[problem]/score_per_pool_evolution.png` - Best Score (per pool curves)\n")
            f.write("- `[embedder]/[problem]/score_top100_per_pool_evolution.png` - Average Top100 Score (per pool curves)\n")
            f.write("- `[embedder]/[problem]/score_top10_per_pool_evolution.png` - Average Top10 Score (per pool curves)\n")
        print(f"Saved: {report_path}")
        
        # Helper function to clean data for JSON (convert NaN to None)
        def clean_for_json(obj):
            if isinstance(obj, dict):
                return {k: clean_for_json(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [clean_for_json(item) for item in obj]
            elif isinstance(obj, float) and np.isnan(obj):
                return None
            elif obj is None:
                return None
            else:
                return obj
        
        # Write JSONL output file
        jsonl_path = os.path.join(output_dir, f'results_{emb_name}.jsonl')
        print(f"\nWriting JSONL results to: {jsonl_path}")
        with open(jsonl_path, 'w') as fjsonl:
            # Write per-problem results
            for problem in problems_with_results:
                problem_data = {
                    "type": "per_problem",
                    "problem": problem,
                    "embedding": emb_name,
                    "diversity": {},
                    "scores": {},
                    "scores_normalized": {},
                    "accuracy": {}
                }
                
                # Diversity metrics
                for method in method_names:
                    if problem in problem_aggregate_data and method in problem_aggregate_data[problem]:
                        d = problem_aggregate_data[problem][method]
                        problem_data["diversity"][method] = {
                            "all": d['div_all'],
                            "pool_0": d['div_p0'],
                            "pool_1": d['div_p1'],
                            "pools_weighted_avg": d['pools_weighted_avg'],
                            "top100_all": d['div_topn'],
                            "top100_pool_0": d['div_topn_p0'],
                            "top100_pool_1": d['div_topn_p1'],
                            "top100_pools_weighted_avg": d['pools_topn_weighted_avg']
                        }
                
                # Score metrics
                if problem in all_problem_score_vals:
                    problem_data["scores"] = all_problem_score_vals[problem].copy()
                
                # Normalized scores
                if problem in normed_scores:
                    problem_data["scores_normalized"] = normed_scores[problem].copy()
                
                # Accuracy metrics
                if problem in all_problem_acc10_vals:
                    problem_data["accuracy"] = {
                        "top1": all_problem_acc1_vals.get(problem, {}).copy(),
                        "top10": all_problem_acc10_vals[problem].copy(),
                        "top100": all_problem_acc100_vals[problem].copy()
                    }

                # Per-program accuracy at final step (if computed)
                if problem in all_problem_prog_acc_vals:
                    problem_data["accuracy_per_program"] = all_problem_prog_acc_vals[problem].copy()
                
                # Convert NaN/None to null for JSON
                problem_data = clean_for_json(problem_data)
                fjsonl.write(json.dumps(problem_data) + '\n')
            
            # Write aggregated results across all problems
            agg_data = {
                "type": "aggregated",
                "embedding": emb_name,
                "problems": problems_with_results,
                "diversity_avg": {},
                "scores_avg": {},
                "scores_normalized_avg": {},
                "accuracy_avg": {}
            }
            
            # Aggregate diversity
            for method in method_names:
                list_div_all = []
                list_p0 = []
                list_p1 = []
                list_pavg = []
                list_topn = []
                list_topn_p0 = []
                list_topn_p1 = []
                list_topn_pavg = []
                for problem in problems_with_results:
                    if problem in problem_aggregate_data and method in problem_aggregate_data[problem]:
                        d = problem_aggregate_data[problem][method]
                        if d['div_all'] is not None and not (isinstance(d['div_all'], float) and np.isnan(d['div_all'])):
                            list_div_all.append(d['div_all'])
                        if d['div_p0'] is not None and not (isinstance(d['div_p0'], float) and np.isnan(d['div_p0'])):
                            list_p0.append(d['div_p0'])
                        if d['div_p1'] is not None and not (isinstance(d['div_p1'], float) and np.isnan(d['div_p1'])):
                            list_p1.append(d['div_p1'])
                        if d['pools_weighted_avg'] is not None and not (isinstance(d['pools_weighted_avg'], float) and np.isnan(d['pools_weighted_avg'])):
                            list_pavg.append(d['pools_weighted_avg'])
                        if d['div_topn'] is not None and not (isinstance(d['div_topn'], float) and np.isnan(d['div_topn'])):
                            list_topn.append(d['div_topn'])
                        if d['div_topn_p0'] is not None and not (isinstance(d['div_topn_p0'], float) and np.isnan(d['div_topn_p0'])):
                            list_topn_p0.append(d['div_topn_p0'])
                        if d['div_topn_p1'] is not None and not (isinstance(d['div_topn_p1'], float) and np.isnan(d['div_topn_p1'])):
                            list_topn_p1.append(d['div_topn_p1'])
                        if d['pools_topn_weighted_avg'] is not None and not (isinstance(d['pools_topn_weighted_avg'], float) and np.isnan(d['pools_topn_weighted_avg'])):
                            list_topn_pavg.append(d['pools_topn_weighted_avg'])
                
                agg_data["diversity_avg"][method] = {
                    "all": float(np.nanmean(list_div_all)) if list_div_all else None,
                    "pool_0": float(np.nanmean(list_p0)) if list_p0 else None,
                    "pool_1": float(np.nanmean(list_p1)) if list_p1 else None,
                    "pools_weighted_avg": float(np.nanmean(list_pavg)) if list_pavg else None,
                    "top100_all": float(np.nanmean(list_topn)) if list_topn else None,
                    "top100_pool_0": float(np.nanmean(list_topn_p0)) if list_topn_p0 else None,
                    "top100_pool_1": float(np.nanmean(list_topn_p1)) if list_topn_p1 else None,
                    "top100_pools_weighted_avg": float(np.nanmean(list_topn_pavg)) if list_topn_pavg else None
                }
            
            # Aggregate scores (normalized)
            for method in method_names:
                bests_nmse, top10avg_nmse, top10med_nmse, top100avg_nmse, top100med_nmse = [], [], [], [], []
                for problem in problems_with_results:
                    if problem in normed_scores and method in normed_scores[problem]:
                        d = normed_scores[problem][method]
                        if d['best'] is not None and not (isinstance(d['best'], float) and np.isnan(d['best'])):
                            bests_nmse.append(d['best'])
                        if d['top10_avg'] is not None and not (isinstance(d['top10_avg'], float) and np.isnan(d['top10_avg'])):
                            top10avg_nmse.append(d['top10_avg'])
                        if d['top10_med'] is not None and not (isinstance(d['top10_med'], float) and np.isnan(d['top10_med'])):
                            top10med_nmse.append(d['top10_med'])
                        if d['top100_avg'] is not None and not (isinstance(d['top100_avg'], float) and np.isnan(d['top100_avg'])):
                            top100avg_nmse.append(d['top100_avg'])
                        if d['top100_med'] is not None and not (isinstance(d['top100_med'], float) and np.isnan(d['top100_med'])):
                            top100med_nmse.append(d['top100_med'])
                
                agg_data["scores_normalized_avg"][method] = {
                    "best": float(np.mean(bests_nmse)) if bests_nmse else None,
                    "top10_avg": float(np.mean(top10avg_nmse)) if top10avg_nmse else None,
                    "top10_median": float(np.mean(top10med_nmse)) if top10med_nmse else None,
                    "top100_avg": float(np.mean(top100avg_nmse)) if top100avg_nmse else None,
                    "top100_median": float(np.mean(top100med_nmse)) if top100med_nmse else None
                }
            
            # Aggregate scores (raw)
            for method in method_names:
                bests_raw, top10_avgs, top10_meds, top100_avgs, top100_meds = [], [], [], [], []
                for problem in problems_with_results:
                    if problem in all_problem_score_vals and method in all_problem_score_vals[problem]:
                        d = all_problem_score_vals[problem][method]
                        if d['best'] is not None and not (isinstance(d['best'], float) and np.isnan(d['best'])):
                            bests_raw.append(d['best'])
                        if d['top10_avg'] is not None and not (isinstance(d['top10_avg'], float) and np.isnan(d['top10_avg'])):
                            top10_avgs.append(d['top10_avg'])
                        if d['top10_med'] is not None and not (isinstance(d['top10_med'], float) and np.isnan(d['top10_med'])):
                            top10_meds.append(d['top10_med'])
                        if d['top100_avg'] is not None and not (isinstance(d['top100_avg'], float) and np.isnan(d['top100_avg'])):
                            top100_avgs.append(d['top100_avg'])
                        if d['top100_med'] is not None and not (isinstance(d['top100_med'], float) and np.isnan(d['top100_med'])):
                            top100_meds.append(d['top100_med'])
                
                agg_data["scores_avg"][method] = {
                    "best": float(np.mean(bests_raw)) if bests_raw else None,
                    "top10_avg": float(np.mean(top10_avgs)) if top10_avgs else None,
                    "top10_median": float(np.mean(top10_meds)) if top10_meds else None,
                    "top100_avg": float(np.mean(top100_avgs)) if top100_avgs else None,
                    "top100_median": float(np.mean(top100_meds)) if top100_meds else None
                }
            
            # Aggregate accuracy
            for method in method_names:
                acc10_list, acc100_list = [], []
                for problem in problems_with_results:
                    av10 = all_problem_acc10_vals.get(problem, {}).get(method, None)
                    av100 = all_problem_acc100_vals.get(problem, {}).get(method, None)
                    if av10 is not None and not (isinstance(av10, float) and np.isnan(av10)):
                        acc10_list.append(av10)
                    if av100 is not None and not (isinstance(av100, float) and np.isnan(av100)):
                        acc100_list.append(av100)
                
                agg_data["accuracy_avg"][method] = {
                    "top10": float(np.nanmean(acc10_list)) if acc10_list else None,
                    "top100": float(np.nanmean(acc100_list)) if acc100_list else None
                }
            
            # Clean for JSON
            agg_data = clean_for_json(agg_data)
            fjsonl.write(json.dumps(agg_data) + '\n')
        
        print(f"Saved JSONL results to: {jsonl_path}")
        print("\n" + "=" * 70 + "\nDONE!\n" + "=" * 70)

def main():
    BASE_LOG_DIR = "logs/BioPopGrowth"
    METHODS = {
        'Tempering': os.path.join(BASE_LOG_DIR, "TemperingLlmsr-DeepSeekV3.2/01-22-2026_20-41-55-400674"),
        'Ensemble\n(LLM-SR)': os.path.join(BASE_LOG_DIR, "EnsembleLlmsr-DeepSeekV3.2/01-22-2026_20-19-23-100255"),
        'EvoDiverse': os.path.join(BASE_LOG_DIR, "PTLlmsr-DeepSeekV3.2/01-22-2026_02-26-46-855546"),
        
    }
    # Color palette for each method, inspired by the Carbon design palette
    # used in `analysis.py` (purple for Tempering / Single Pool, teal for
    # Ensemble / LLM-SR, orange for EvoDiverse).
    #
    # We provide a few shades per method so that different pools can use
    # slightly different intensities while staying in the same color family.
    METHOD_COLORS = {
        'Tempering': [
            "#be95ff",  # purple 20
            "#be95ff",  # purple 40
            "#8a3ffc",  # purple 60
        ],
        'Ensemble\n(LLM-SR)': [
            "#3ddbd9",  # teal 10
            "#009d9a",  # teal 40
            "#007d79",  # teal 60
        ],
        'EvoDiverse': [
            "#ffb784",  # orange 10
             "#eb6200",  # orange 40
            "#ba4e00",  # orange 60
        ],
    }
    parser = argparse.ArgumentParser(description='Multi-Method Diversity Analysis')
    parser.add_argument('--output_dir', type=str,
                       default=os.path.join(BASE_LOG_DIR, "multi_method_analysis/Bio/DeepSeekV3.2/V5"))
    parser.add_argument('--problem_names', type=str, nargs='+',
                       default=[f'BPG{i}' for i in range(0,24)])
    parser.add_argument('--embedding_types', type=str, nargs='+', default=['codebert,sentence_transformer'])
    parser.add_argument('--sample_interval', type=int, default=50)
    parser.add_argument('--final_step', type=int, default=1000)

    args = parser.parse_args()

    config = AnalysisConfig()
    config.sample_steps = list(range(args.sample_interval, args.final_step + 1, args.sample_interval))
    config.final_step = args.final_step
    config.problem_names = args.problem_names

    print("=" * 70)
    print("CONFIGURATION")
    print("=" * 70)
    for name, path in METHODS.items():
        exists = "✓" if os.path.exists(path) else "✗"
        print(f"  [{exists}] {name}: {path}")
    print(f"\nOutput: {args.output_dir}")
    print(f"Problems: {args.problem_names}")
    print(f"Embeddings: {args.embedding_types}")
    print("=" * 70)
    run_analysis(METHODS, METHOD_COLORS, args.output_dir, args.problem_names, config, args.embedding_types)

if __name__ == '__main__':
    main()
