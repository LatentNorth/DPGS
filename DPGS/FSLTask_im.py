import pickle
import numpy as np
import torch
import math
from pathlib import Path

SEED = 2
_maxRuns = 1000
_min_examples = -1
_alpha = 2
data = None


def get_dirichlet_query_dist(alpha, n_tasks, n_ways, q_shots, rng):
    """Sample per-class query counts from a Dirichlet distribution."""
    alpha = np.full(n_ways, alpha)
    prob_dist = rng.dirichlet(alpha, n_tasks)
    return convert_prob_to_samples(prob=prob_dist, q_shot=q_shots)


def convert_prob_to_samples(prob, q_shot):
    """Convert class probabilities to integer counts with a fixed total."""
    prob = prob * q_shot
    for i in range(len(prob)):
        if sum(np.round(prob[i])) > q_shot:
            while sum(np.round(prob[i])) != q_shot:
                idx = 0
                for j in range(len(prob[i])):
                    frac, whole = math.modf(prob[i, j])
                    if j == 0:
                        frac_clos = abs(frac - 0.5)
                    else:
                        if abs(frac - 0.5) < frac_clos:
                            idx = j
                            frac_clos = abs(frac - 0.5)
                prob[i, idx] = np.floor(prob[i, idx])
            prob[i] = np.round(prob[i])
        elif sum(np.round(prob[i])) < q_shot:
            while sum(np.round(prob[i])) != q_shot:
                idx = 0
                for j in range(len(prob[i])):
                    frac, whole = math.modf(prob[i, j])
                    if j == 0:
                        frac_clos = abs(frac - 0.5)
                    else:
                        if abs(frac - 0.5) < frac_clos:
                            idx = j
                            frac_clos = abs(frac - 0.5)
                prob[i, idx] = np.ceil(prob[i, idx])
            prob[i] = np.round(prob[i])
        else:
            prob[i] = np.round(prob[i])
    return prob.astype(int)


def loadDataSet(backbone, dsname, features_root="features"):
    """Read a trusted class-to-features pickle, preserving the original class order."""
    global data, _min_examples
    path = Path(features_root) / backbone / dsname / "novel.plk"
    print(f"Loading features from {path}")
    with path.open("rb") as f:
        groups = pickle.load(f)
    if not groups:
        raise ValueError(f"Empty feature file: {path}")
    # Match the historical loader: use the first min_count examples per class.
    _min_examples = min(len(samples) for samples in groups.values())
    if not _min_examples:
        raise ValueError(f"Empty class in {path}")
    vectors = np.stack([np.asarray(samples[:_min_examples]).reshape(_min_examples, -1)
                        for samples in groups.values()])
    data = torch.as_tensor(vectors, dtype=torch.float32)
    print(f"Classes, examples per class, feature dimension: {tuple(data.shape)}")


def _one_task(cfg, rng):
    """Draw supports and queries without replacement inside each class."""
    ways, shot, queries = cfg["ways"], cfg["shot"], cfg["queries"]
    classes = rng.permutation(data.shape[0])[:ways]
    order = np.arange(_min_examples)
    # Keep the two original Dirichlet draws per task, including in balanced
    # mode, so that later permutations match the seed-2 reference sequence.
    # Only the first draw can determine the query counts.
    counts = get_dirichlet_query_dist(_alpha, 1, ways, ways * queries, rng)[0]
    rng.dirichlet(np.full(ways, _alpha), 1)
    for _ in range(10000):
        if max(counts) <= _min_examples - shot:
            break
        counts = get_dirichlet_query_dist(_alpha, 1, ways, ways * queries, rng)[0]
    else:
        raise ValueError("Cannot sample query counts. Check shot, queries and class sizes.")
    balanced = cfg["sample"] == "uniform"
    if balanced:
        counts = np.full(ways, queries)
    supports, query_sets = [], []
    for i, cls in enumerate(classes):
        order = rng.permutation(order)
        samples = data[cls, order[:shot + counts[i]]]
        supports.append(samples[:shot])
        query_sets.append(samples[shot:])
    if balanced:
        return torch.cat((torch.stack(supports), torch.stack(query_sets)), dim=1)
    labels = torch.arange(ways, dtype=torch.float32)
    counts = torch.from_numpy(counts)
    y = torch.cat((labels.repeat_interleave(shot), labels.repeat_interleave(counts)))
    return torch.cat(supports + query_sets), y, counts


def GenerateRunSet(start=None, end=None, cfg=None, *, seed=SEED):
    """Read a reproducible slice of episodes without reading or writing state files."""
    if data is None:
        raise RuntimeError("Load a feature file before generating tasks.")
    if cfg is None:
        cfg = {"shot": 1, "ways": 5, "queries": 15, "sample": "uniform"}
    start = 0 if start is None else start
    end = cfg.get("tasks", _maxRuns) if end is None else end
    ways, shot, queries = cfg["ways"], cfg["shot"], cfg["queries"]
    if not (0 <= start < end and 2 <= ways <= len(data) and shot > 0 and queries > 0):
        raise ValueError("Invalid episode range, class count, shot or query count.")
    if shot + queries > _min_examples or _alpha <= 0:
        raise ValueError("Insufficient examples per class or invalid Dirichlet concentration.")
    if cfg["sample"] not in ("uniform", "dirichlet"):
        raise ValueError("Expected uniform or dirichlet tasks.")
    # Reset for each shot. A single-shot run and a multi-shot run now match.
    rng = np.random.RandomState(seed)
    for _ in range(start):
        _one_task(cfg, rng)
    n = end - start
    print(f"Generating tasks [{start}, {end}) with seed {seed}")
    if cfg["sample"] == "uniform":
        return torch.stack([_one_task(cfg, rng) for _ in range(n)]), None, None
    x = torch.empty(n, ways * (shot + queries), data.shape[2])
    y = torch.empty(n, ways * (shot + queries))
    counts = torch.empty(n, ways, dtype=torch.long)
    for i in range(n):
        x[i], y[i], counts[i] = _one_task(cfg, rng)
    return x, y, counts
