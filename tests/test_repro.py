"""Small regression tests. No download, model weights or private data needed."""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import FSLTask_im as fs
from eval import parse_args, fix_seed, get_tasks
from methods.dpgs import DPGS, prototype_contrast_transform


def config(shot=1, protocol="dirichlet"):
    cfg, _ = parse_args(["--opts", "balanced", protocol, "number_tasks", "3"])
    cfg.shot = shot
    return cfg


def model(shot=1, protocol="dirichlet"):
    return DPGS(None, torch.device("cpu"), None, config(shot, protocol))


class Episodes(unittest.TestCase):
    def setUp(self):
        self.original = fs.data, fs._min_examples, fs._alpha
        fs._min_examples = 100
        fs.data = torch.arange(700, dtype=torch.float32).view(7, 100, 1)
        fs._alpha = 2

    def tearDown(self):
        fs.data, fs._min_examples, fs._alpha = self.original

    def test_order_and_cache_independence(self):
        cfg = config()
        five = config(5)
        x, y = get_tasks(cfg)
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                Path("cache").mkdir()
                stale = Path("cache/old.pt")
                stale.write_bytes(b"unused")
                state = np.random.get_state()
                get_tasks(five)
                u, v = get_tasks(cfg)
                after = np.random.get_state()
                np.testing.assert_array_equal(after[1], state[1])
                self.assertEqual(after[2:], state[2:])
                self.assertEqual(list(Path("cache").iterdir()), [stale])
                self.assertEqual(stale.read_bytes(), b"unused")
            finally:
                os.chdir(old)
        self.assertTrue(torch.equal(x, u) and torch.equal(y, v))
        self.assertEqual(fs.SEED, 2)

    def test_counts_and_slices(self):
        cfg = dict(ways=5, shot=5, queries=15, tasks=4, sample="dirichlet")
        x, y, c = fs.GenerateRunSet(cfg=cfg)
        part = fs.GenerateRunSet(1, 3, cfg)
        for tensor, subset in zip((x, y, c), part):
            self.assertTrue(torch.equal(tensor[1:3], subset))
        for i in range(4):
            self.assertEqual(len(x[i].unique()), 100)
            self.assertTrue(torch.equal(y[i, 25:].long().bincount(minlength=5), c[i]))
            self.assertEqual(c[i].sum(), 75)
            for cls in range(5):
                sample_ids = x[i, y[i] == cls, 0]
                self.assertEqual(len((sample_ids // 100).unique()), 1)

    def test_balanced_non_five_way(self):
        cfg = config(2, "balanced")
        cfg.n_ways = 3
        x, y = get_tasks(cfg)
        self.assertEqual(x.shape, (3, 51, 1))
        self.assertTrue(torch.equal(y[0], torch.arange(3).repeat(17)))
        self.assertEqual((cfg.T_km, cfg.nIter_km), (15, 40))


class Algorithm(unittest.TestCase):
    def test_defaults_and_overrides(self):
        for protocol in ("dirichlet", "balanced"):
            with self.subTest(protocol=protocol):
                cfg = config(protocol=protocol)
                self.assertEqual((cfg.pct_attraction, cfg.ambiguity_width), (0.1, 0.03))
                self.assertEqual((cfg.gamma, cfg.chain_order), (0.15, "density"))
                self.assertEqual((cfg.k_min, cfg.k_max), (3, 6))
                del cfg["pct_attraction"], cfg["ambiguity_width"]
                m = DPGS(None, torch.device("cpu"), None, cfg)
                self.assertEqual((m.pct_attraction, m.ambiguity_width), (0.1, 0.03))

        cfg, _ = parse_args(["--opts", "pct_attraction", "1.0", "ambiguity_width", "0.0"])
        cfg.shot = 1
        m = DPGS(None, torch.device("cpu"), None, cfg)
        self.assertEqual((m.pct_attraction, m.ambiguity_width), (1.0, 0.0))

    def test_graph_gate(self):
        self.assertFalse(model(1).use_pslp)
        self.assertTrue(model(5).use_pslp)
        self.assertFalse(model(1, "balanced").use_pslp)
        self.assertFalse(model(5, "balanced").use_pslp)

    def test_local_bandwidth_and_symmetrization(self):
        m = model(5)
        x = np.array([[0.], [1.], [3.], [7.]])
        _, dist = m.calculate_density_and_distance(x)
        W = np.zeros((4, 4))
        for i, nn in enumerate([[1, 2], [0, 2], [1, 0], [2, 1]]):
            ds = dist[i, nn]
            W[i, nn] = np.exp(-0.5 * (ds / ds.mean()) ** 2)
        W = (W + W.T) / 2
        D = np.diag((W.sum(1) + 1e-8) ** -0.5)
        expected = np.linalg.inv(np.eye(4) - 0.3 * (np.eye(4) - D @ W @ D))
        actual = m.build_propagation_matrix(x, dist, k=2, alpha=0.3).numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_tied_densities_and_no_self_neighbors(self):
        m = model()
        rho, _ = m.calculate_density_and_distance(np.ones((8, 3)))
        self.assertTrue(np.isfinite(rho).all())
        for idx, nn in m.knn_neighbors.items():
            self.assertNotIn(idx, nn)
            self.assertEqual(len(nn), 3)

    def test_chain_order_tail_and_ambiguity(self):
        m = model()
        support, y = np.array([[0.], [10.]]), np.array([0, 1])
        query = np.array([[1.], [2.], [4.9]])
        rho = np.array([1., 1., 2., 4., 5.])
        m.knn_neighbors = {0: [1, 2, 3], 1: [], 2: [], 3: [4], 4: []}

        def anchors():
            return m.assign_chain_labels_and_find_centers(support, y, query, rho)[0]

        self.assertEqual(anchors(), {3})
        m.ambiguity_width = 0.0
        self.assertEqual(anchors(), {4})
        m.ambiguity_width = 0.03
        m.chain_order = "nearest"
        self.assertEqual(anchors(), {2})

    def test_pct_and_clipping(self):
        support = np.array([[0., 1.], [8., 1.]])
        y = np.array([0, 1])
        x = np.vstack([support, [1., 2.]])
        result = prototype_contrast_transform(x, support, y)
        self.assertTrue((np.linalg.norm(result-x, axis=1) <= .15*np.linalg.norm(x, axis=1)+1e-8).all())
        explicit = prototype_contrast_transform(x, support, y, pct_attraction=0.1)
        np.testing.assert_array_equal(result, explicit)
        unit = prototype_contrast_transform(x, support, y, pct_attraction=1.0)
        np.testing.assert_array_equal(unit[:2], result[:2])
        self.assertFalse(np.allclose(unit[2], result[2]))

    def test_query_labels_used_for_evaluation_only(self):
        args = config()
        args.n_query = 2
        args.film_inner_steps = 2
        x = torch.rand((1, 15, 20), generator=torch.Generator().manual_seed(11))
        y = torch.arange(5).repeat(1, 3)
        m = DPGS(None, torch.device("cpu"), None, args)
        original = m.assign_unlabeled_points
        outputs = []

        def capture(*a, **kw):
            out = original(*a, **kw)
            outputs.append((out[0].copy(), out[2].clone()))
            return out

        m.assign_unlabeled_points = capture
        for _ in range(2):
            fix_seed()
            m.run_task(x, y, args)
            y[:, 5:] = (y[:, 5:] + 1) % 5
        self.assertEqual(len(outputs), 4)
        for (pred_a, scores_a), (pred_b, scores_b) in zip(outputs[:2], outputs[2:]):
            np.testing.assert_array_equal(pred_a, pred_b)
            self.assertTrue(torch.equal(scores_a, scores_b))


if __name__ == "__main__":
    unittest.main()
