"""Regression tests and independent synthetic cases for the student notebook.

Run from the project folder with:
    python -B -m unittest discover -s tests -v
    python -B tests/test_graph_signal_recovery.py --export-cases

Requires the notebook's existing NumPy and NetworkX dependencies. The suite
loads the selected model directly from the notebook without running plots or
writing the submission CSV.
"""

import argparse
import ast
import csv
import hashlib
import json
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import networkx as nx
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "Student_Graph_Signal_Assignment.ipynb"
CASES_PATH = ROOT / "public_cases.json"
GENERATED_CASES_PATH = ROOT / "public_cases_generated.json"
SUBMISSION_PATH = ROOT / "submission_2670359.csv"
ASSIGNED_CASE = "20260060"
REPRESENTATIVE = "2670359"
NOISE_SCALE = 0.65
SYNTHETIC_TRIALS = 256


def load_notebook_model():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    wanted = {"assign_mssv_to_case", "get_problem", "GraphSignalRecovery", "run_all_cases"}
    statements = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        for statement in ast.parse(source).body:
            if isinstance(statement, (ast.FunctionDef, ast.ClassDef)) and statement.name in wanted:
                statements.append(statement)
    if {statement.name for statement in statements} != wanted:
        raise AssertionError("The notebook's model functions changed. Update the test loader.")
    return compile(ast.Module(body=statements, type_ignores=[]), str(NOTEBOOK_PATH), "exec")


class NotebookModel:
    def __init__(self, code, graph):
        scope = dict(np=np, nx=nx)
        exec(code, scope)
        self.graph = scope["GraphSignalRecovery"](graph)

    def predict(self, observations):
        return self.graph.predict(observations)

    def previous(self, observations):
        medians, residual, scale = self.graph.observation_statistics(observations)
        threshold = np.minimum(1.75, 12 * scale)
        filtered = medians + np.clip(residual, -threshold, threshold)
        laplacian = self.graph.weighted_laplacian(observations, np.maximum(5 * scale, 1e-10))
        for _ in range(3):
            update = (laplacian @ filtered[..., None])[..., 0]
            filtered = filtered - (1.0 / self.graph.max_eigenvalue) * update
        return 0.70 * filtered + 0.30 * self.graph.spatial_estimate(observations)


def weighted_grid(rows, columns):
    graph = nx.convert_node_labels_to_integers(
        nx.grid_2d_graph(rows, columns), ordering="sorted", label_attribute="pos"
    )
    for start, end in graph.edges:
        graph[start][end]["weight"] = 0.55 + 0.1 * ((start + 3 * end) % 5)
    return graph


def weighted_ring(size):
    graph = nx.cycle_graph(size)
    for node in graph:
        angle = 2 * np.pi * node / size
        graph.nodes[node]["pos"] = (np.cos(angle), np.sin(angle))
    for start, end in graph.edges:
        graph[start][end]["weight"] = 0.6 + 0.08 * ((start + 2 * end) % 5)
    return graph


@dataclass(frozen=True)
class SyntheticCase:
    name: str
    graph: nx.Graph
    truth: np.ndarray
    observed: np.ndarray
    corrupted_nodes: tuple[int, ...] = ()


def synthetic_problems(count=SYNTHETIC_TRIALS):
    grid = weighted_grid(4, 8)
    ring = weighted_ring(24)
    row, column = np.array([grid.nodes[i]["pos"] for i in range(len(grid))]).T
    surface = 18.4 + 0.19 * row + 0.18 * column + 0.6 * np.sin(column / 2)
    step = 18.2 + 0.09 * row + 3.0 * (column >= 4)
    peak = surface.copy()
    peak[13] += 3.5
    angles = 2 * np.pi * np.arange(len(ring)) / len(ring)
    cyclic = 19.0 + 1.1 * np.cos(angles) - 0.6 * np.sin(2 * angles)

    def case(name, graph, clean, seed, *, sigma=NOISE_SCALE, noise="gaussian", offsets=()):
        rng = np.random.default_rng(seed)
        truth = np.broadcast_to(clean, (count, len(graph))).copy()
        if noise == "student":
            error = sigma * rng.standard_t(3, truth.shape) / np.sqrt(3)
        else:
            error = sigma * rng.standard_normal(truth.shape)
        if noise == "heterogeneous":
            scales = np.where(np.arange(len(graph)) % 4 == 0, 1.8, 0.6)
            error *= scales / np.sqrt(np.mean(scales**2))
        for node, offset in offsets:
            error[:, node] += offset
        return SyntheticCase(name, graph, truth, truth + error, tuple(i for i, _ in offsets))

    return (
        case("Grid, smooth Gaussian", grid, surface, 1391),
        case("Ring, smooth Gaussian", ring, cyclic, 2531),
        case("Grid, real step with light noise", grid, step, 3623, sigma=0.26),
        case("Grid, genuine isolated peak", grid, peak, 4691, sigma=0.55),
        case("Grid, large error at degree-2 corner", grid, surface, 5711, offsets=((0, 7.0),)),
        case("Grid, three adjacent same-sign errors", grid, surface, 6781,
             offsets=((9, 3.2), (10, 4.4), (11, 3.8))),
        case("Ring, heavy-tailed noise", ring, cyclic, 7877, noise="student"),
        case("Grid, heterogeneous noise", grid, surface, 8941, noise="heterogeneous"),
    )


def generated_public_cases(trials_per_scenario=1):
    """Export synthetic trials with the public graph fields plus clean x_true."""
    if not 1 <= trials_per_scenario <= SYNTHETIC_TRIALS:
        raise ValueError(f"Select between 1 and {SYNTHETIC_TRIALS} trials per scenario.")

    cases = {}
    for scenario_number, scenario in enumerate(synthetic_problems(), start=1):
        nodes = list(range(len(scenario.graph)))
        positions = [list(scenario.graph.nodes[node]["pos"]) for node in nodes]
        edges = sorted(
            [min(start, end), max(start, end), float(weight)]
            for start, end, weight in scenario.graph.edges(data="weight")
        )
        for trial_index in range(trials_per_scenario):
            trial_number = trial_index + 1
            case_id = f"209{scenario_number:02d}{trial_number:03d}"
            cases[case_id] = {
                "student_id": case_id,
                "nodes": nodes,
                "positions": positions,
                "edges": edges,
                "y": scenario.observed[trial_index].tolist(),
                "x_true": scenario.truth[trial_index].tolist(),
            }
    return {"version": "CST-GRAPH-V1", "cases": cases}


def export_cases():
    parser = argparse.ArgumentParser(description="Export public-format synthetic cases with x_true.")
    parser.add_argument("--export-cases", action="store_true", required=True)
    parser.add_argument("--trials-per-scenario", type=int, default=1,
                        choices=range(1, SYNTHETIC_TRIALS + 1), metavar=f"1–{SYNTHETIC_TRIALS}")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    destination = args.output
    if destination is None:
        destination = GENERATED_CASES_PATH
        if args.trials_per_scenario > 1:
            destination = destination.with_stem(f"{destination.stem}_{args.trials_per_scenario}")
    if destination.resolve() == CASES_PATH.resolve():
        parser.error("Choose a separate path for the generated dataset.")

    dataset = generated_public_cases(args.trials_per_scenario)
    destination.write_text(json.dumps(dataset, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Exported {len(dataset['cases'])} cases to {destination.resolve()}")


def rmse(actual, expected):
    return float(np.sqrt(np.mean((actual - expected)**2)))


class GraphSignalRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = load_notebook_model()
        scope = dict(np=np, nx=nx, json=json, hashlib=hashlib, Path=Path)
        exec(cls.code, scope)
        cls.load_case = staticmethod(scope["get_problem"])
        cls.assign_case = staticmethod(scope["assign_mssv_to_case"])
        cls.cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
        cls.assigned_graph, cls.observations = cls.load_case(REPRESENTATIVE, CASES_PATH)
        cls.model = NotebookModel(cls.code, cls.assigned_graph)

    def test_representative_case_mapping(self):
        self.assertEqual(self.assign_case(REPRESENTATIVE, self.cases), ASSIGNED_CASE)
        self.assertEqual(self.assign_case("20260001", self.cases), "20260001")
        self.assertEqual(len(self.assigned_graph), 32)
        self.assertEqual(self.assigned_graph.number_of_edges(), 81)

    def test_invalid_length_and_nonfinite_input(self):
        for value in (np.zeros(31), np.full(32, np.nan), np.full(32, np.inf)):
            with self.subTest(value=value.shape), self.assertRaises(ValueError):
                self.model.predict(value)

    def test_outlier_detection_matches_assigned_case_diagnostics(self):
        candidates = self.model.graph.find_outliers(self.observations)
        self.assertEqual([row["node_id"] for row in candidates], [1, 10])
        np.testing.assert_allclose(
            [[row["graph_residual"], row["spatial_residual"]] for row in candidates],
            [[-2.065, -1.744], [2.081, 1.845]],
            atol=0.001,
            rtol=0,
        )

    def test_outlier_detection_on_constant_and_corrupted_signal(self):
        model = NotebookModel(self.code, weighted_grid(4, 8)).graph
        values = np.full(32, 19.0)
        self.assertEqual(model.find_outliers(values), [])
        values[13] += 12.0
        candidates = model.find_outliers(values)
        self.assertEqual([row["node_id"] for row in candidates], [13])
        self.assertAlmostEqual(candidates[0]["spatial_residual"], 12.0)
        self.assertEqual(model.find_outliers(values, sigma_multiplier=20), [])

    def test_outlier_detection_rejects_invalid_input(self):
        model = self.model.graph
        for values, multiplier in ((self.observations[None, :], 2.5),
                                   (np.full(32, np.nan), 2.5),
                                   (self.observations, 0.0),
                                   (self.observations, np.inf)):
            with self.subTest(shape=values.shape, multiplier=multiplier), self.assertRaises(ValueError):
                model.find_outliers(values, sigma_multiplier=multiplier)

    def test_case_report_prints_four_lines_per_case(self):
        scope = dict(np=np, nx=nx, json=json, hashlib=hashlib, Path=Path)
        exec(self.code, scope)
        with redirect_stdout(StringIO()) as capture:
            results = scope["run_all_cases"](GENERATED_CASES_PATH)
        printed = capture.getvalue()
        cases = json.loads(GENERATED_CASES_PATH.read_text(encoding="utf-8"))["cases"]
        self.assertEqual(set(results), set(cases))
        blocks = printed.strip().split("\n\n")
        self.assertEqual(len(blocks), len(cases))
        for (case_id, case), block in zip(cases.items(), blocks):
            with self.subTest(case=case_id):
                graph, observed = self.load_case(case_id, GENERATED_CASES_PATH)
                truth = np.asarray(case["x_true"])
                model = NotebookModel(self.code, graph).graph
                prediction, (clipped, _, _, _) = model.predict(observed)
                np.testing.assert_allclose(results[case_id]["x_hat"], prediction, atol=1e-10, rtol=0)
                self.assertAlmostEqual(results[case_id]["rmse_before"], rmse(observed, truth))
                self.assertAlmostEqual(results[case_id]["rmse_after"], rmse(prediction, truth))
                self.assertAlmostEqual(results[case_id]["detection_threshold"], 1.625)
                lines = block.splitlines()
                self.assertEqual(len(lines), 4)
                self.assertEqual(lines[:3], [
                    f"Đề {case_id}",
                    f"RMSE trước: {rmse(observed, truth):.4f}",
                    f"RMSE sau: {rmse(prediction, truth):.4f}",
                ])
                self.assertTrue(lines[3].startswith("Đỉnh ngoại lệ:"))
                if case_id == "20901001":
                    self.assertEqual(lines[3], "Đỉnh ngoại lệ: Không có")
                if case_id == "20905001":
                    self.assertIn("Đỉnh 0 (ΔG = +7.634, ΔT = +7.281)", lines[3])
                    clipped_node = results[case_id]["clipped"][0]
                    self.assertEqual(clipped_node["node_id"], 0)
                    self.assertAlmostEqual(clipped_node["clipping_delta"], observed[0] - clipped[0])

    def test_run_all_cases_processes_public_file_without_truth(self):
        scope = dict(np=np, nx=nx, json=json, hashlib=hashlib, Path=Path)
        exec(self.code, scope)
        with redirect_stdout(StringIO()) as capture:
            results = scope["run_all_cases"](CASES_PATH, verbose=False)
        self.assertEqual(set(results), set(self.cases))
        for case_id, result in results.items():
            with self.subTest(case=case_id):
                self.assertEqual(len(result["x_hat"]), 32)
                self.assertTrue(np.isfinite(result["x_hat"]).all())
                self.assertIsNone(result["rmse_before"])
                self.assertIsNone(result["rmse_after"])
        self.assertEqual([row["node_id"] for row in results[ASSIGNED_CASE]["outliers"]], [1, 10])
        self.assertIn("Đã chạy 100/100 đề. Có x_true: 0.", capture.getvalue())

    def test_constant_signal_on_new_topologies(self):
        for graph in (weighted_grid(4, 8), weighted_ring(24)):
            with self.subTest(nodes=len(graph)):
                model = NotebookModel(self.code, graph)
                values = np.full(len(graph), 19.0)
                np.testing.assert_allclose(model.predict(values)[0], values, atol=1e-10, rtol=0)

    def test_prediction_is_translation_equivariant(self):
        estimate = self.model.predict(self.observations)[0]
        shifted = self.model.predict(self.observations + 21.5)[0]
        np.testing.assert_allclose(shifted, estimate + 21.5, atol=1e-10, rtol=0)

    def test_prediction_is_sign_equivariant(self):
        estimate = self.model.predict(self.observations)[0]
        negative = self.model.predict(-self.observations)[0]
        np.testing.assert_allclose(negative, -estimate, atol=1e-10, rtol=0)

    def test_clipping_matches_scalar_solution_and_respects_support(self):
        values = np.array([10.0, 10.0, -10.0, 0.5])
        medians = np.array([10.0, 0.0, 0.0, 0.0])
        trend = np.zeros_like(values)
        actual = self.model.graph.clip_observations(values, medians, trend)
        np.testing.assert_allclose(actual, [2.4, 2.0, -2.0, 0.5], atol=1e-12, rtol=0)

    def test_guided_laplacian_is_symmetric_and_only_reduces_edge_weights(self):
        _, (_, _, laplacian, _) = self.model.predict(self.observations)
        np.testing.assert_allclose(laplacian, laplacian.T, atol=1e-12, rtol=0)
        np.testing.assert_allclose(laplacian.sum(axis=1), 0.0, atol=1e-12, rtol=0)
        start, end = self.model.graph.edge_start, self.model.graph.edge_end
        weights = -laplacian[start, end]
        self.assertTrue(np.all(weights > 0))
        self.assertTrue(np.all(weights <= self.model.graph.weights[start, end]))
        self.assertLessEqual(np.linalg.eigvalsh(laplacian)[-1],
                             self.model.graph.max_eigenvalue + 1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(laplacian)[0], -1e-12)

    def test_smoothing_operator_and_energy(self):
        _, (clipped, filtered, laplacian, weight) = self.model.predict(self.observations)
        update = np.eye(len(clipped)) - laplacian / self.model.graph.max_eigenvalue
        expected = np.linalg.matrix_power(update, 4) @ clipped
        np.testing.assert_allclose(filtered, expected, atol=1e-10, rtol=0)
        self.assertLessEqual(filtered @ laplacian @ filtered, clipped @ laplacian @ clipped + 1e-9)
        self.assertTrue(0 <= weight.item() <= 0.85)

    def test_batch_matches_individual_and_preserves_input(self):
        batch = np.stack([self.observations, self.observations[::-1], self.observations + 2])
        original = batch.copy()
        actual = self.model.predict(batch)[0]
        expected = np.stack([self.model.predict(values)[0] for values in batch])
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(batch, original)

    def test_single_extreme_error_is_attenuated(self):
        for graph in (weighted_grid(4, 8), weighted_ring(24)):
            with self.subTest(nodes=len(graph)):
                model = NotebookModel(self.code, graph)
                truth = np.full(len(graph), 19.0)
                corrupted = truth.copy()
                corrupted[0] += 12.0
                estimate, (clipped, _, _, _) = model.predict(corrupted)
                self.assertLess(abs(clipped[0] - truth[0]), 3.0)
                self.assertLess(rmse(estimate, truth), 0.5 * rmse(corrupted, truth))

    def test_all_public_cases_produce_finite_predictions(self):
        for case_id in sorted(self.cases):
            with self.subTest(case=case_id):
                graph, observed = self.load_case(case_id, CASES_PATH)
                model = NotebookModel(self.code, graph)
                estimate = model.predict(observed)[0]
                self.assertEqual(estimate.shape, observed.shape)
                self.assertTrue(np.isfinite(estimate).all())

    def test_exported_cases_match_generator_and_load_like_public_cases(self):
        fixture = GENERATED_CASES_PATH
        with fixture.open(encoding="utf-8") as file:
            generated = json.load(file)
        self.assertEqual(generated, generated_public_cases())
        self.assertEqual(set(generated), {"version", "cases"})
        self.assertEqual(generated["version"], "CST-GRAPH-V1")
        self.assertTrue(set(generated["cases"]).isdisjoint(self.cases))
        expected = synthetic_problems()
        self.assertEqual(len(generated["cases"]), len(expected))
        for (case_id, case), synthetic in zip(generated["cases"].items(), expected):
            with self.subTest(case=case_id):
                self.assertEqual(set(case), {"student_id", "nodes", "positions", "edges", "y", "x_true"})
                self.assertEqual(case["student_id"], case_id)
                graph, observed = self.load_case(case_id, fixture)
                self.assertEqual(case["nodes"], list(range(len(synthetic.graph))))
                self.assertEqual(dict(graph.nodes(data="pos")), dict(synthetic.graph.nodes(data="pos")))
                self.assertEqual(
                    nx.to_dict_of_dicts(graph),
                    nx.to_dict_of_dicts(synthetic.graph),
                )
                np.testing.assert_array_equal(observed, synthetic.observed[0])
                truth = np.asarray(case["x_true"], dtype=float)
                self.assertEqual(truth.shape, observed.shape)
                self.assertTrue(np.isfinite(truth).all())
                np.testing.assert_array_equal(truth, synthetic.truth[0])
                estimate = NotebookModel(self.code, graph).predict(observed)[0]
                self.assertEqual(estimate.shape, truth.shape)
                self.assertTrue(np.isfinite(estimate).all())
                self.assertTrue(np.isfinite(rmse(estimate, truth)))

    def test_submission_matches_selected_model(self):
        with SUBMISSION_PATH.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            self.assertEqual(reader.fieldnames,
                             ["representative_mssv", "group_mssvs", "node_id", "x_hat"])
            rows = list(reader)
        self.assertEqual([int(row["node_id"]) for row in rows], list(range(32)))
        self.assertEqual({row["representative_mssv"] for row in rows}, {REPRESENTATIVE})
        groups = {row["group_mssvs"] for row in rows}
        self.assertEqual(len(groups), 1)
        self.assertIn(REPRESENTATIVE, groups.pop().split("|"))
        expected = self.model.predict(self.observations)[0]
        np.testing.assert_allclose([float(row["x_hat"]) for row in rows], expected,
                                   atol=5.1e-11, rtol=0)

    def test_independent_synthetic_problems(self):
        print("\nIndependent synthetic problems (256 trials per case)")
        print(f"{'Case':43} {'Raw y':>8} {'Previous':>8} {'Current':>8}")
        cases = synthetic_problems()
        scores = []
        for case in cases:
            with self.subTest(case=case.name):
                model = NotebookModel(self.code, case.graph)
                estimate = model.predict(case.observed)[0]
                self.assertEqual(estimate.shape, case.truth.shape)
                self.assertTrue(np.isfinite(estimate).all())
                raw = rmse(case.observed, case.truth)
                previous = rmse(model.previous(case.observed), case.truth)
                current = rmse(estimate, case.truth)
                print(f"{case.name:43} {raw:8.4f} {previous:8.4f} {current:8.4f}")
                scores.append((raw, previous, current))
                if case.corrupted_nodes:
                    indices = list(case.corrupted_nodes)
                    self.assertLess(rmse(estimate[:, indices], case.truth[:, indices]),
                                    rmse(case.observed[:, indices], case.truth[:, indices]))
        self.assertEqual(len(scores), len(cases))
        raw_mean, previous_mean, current_mean = np.mean(scores, axis=0)
        print(f"{'Mean across cases':43} {raw_mean:8.4f} {previous_mean:8.4f} {current_mean:8.4f}")
        self.assertLess(current_mean, raw_mean)
        self.assertLess(current_mean, previous_mean)


if __name__ == "__main__":
    if "--export-cases" in sys.argv[1:]:
        export_cases()
    else:
        unittest.main(verbosity=2)
