import unittest

from transit_rl.rewards import (calculate_normalized_reward as reward,
                                calculate_normalized_candidate_score as score, failed_hour)


class Rewards(unittest.TestCase):
    routes = ((1, 2),)

    def candidate(self, fleet=33, coverage=0.90, converged=True):
        return dict(state=self.routes, travel_time={"average": 30}, served_ratio=coverage,
                    fleet=fleet, feasible=converged and fleet <= 99, converged=converged)

    def test_baseline_and_shortfall(self):
        for v, expected in zip(("R0", "R1", "R2"), (.355, .255, .255)):
            self.assertAlmostEqual(reward(self.routes, self.candidate(), v)["reward"], expected)
            self.assertAlmostEqual(score(self.routes, self.candidate(), v), expected)
            for coverage in (.95, 1.0):
                self.assertEqual(reward(self.routes, self.candidate(coverage=coverage), v)["coverage_penalty"], 0)

    def test_r3_operating_time(self):
        plan = dict(self.candidate(), vehicle_minutes=990)
        expected = 0.405 - 0.10 * 33/99 - 0.05 * 990/5940 - 0.10
        result = reward(self.routes, plan, "R3")
        self.assertAlmostEqual(result["operating_time_cost"], 990/5940)
        self.assertAlmostEqual(result["reward"], expected)
        self.assertAlmostEqual(score(self.routes, plan, "R3"), expected)
        shorter = dict(plan, vehicle_minutes=980)
        self.assertAlmostEqual(score(self.routes, shorter, "R3") - expected, 0.05 * 10/5940)
        for variant in ("R0", "R1", "R2"):
            self.assertEqual(score(self.routes, plan, variant), score(self.routes, shorter, variant))
        over = dict(plan, fleet=105, feasible=False)
        self.assertEqual(reward(self.routes, over, "R3")["reward"], -1)
        self.assertAlmostEqual(score(self.routes, over, "R3"),
                               reward(self.routes, over, "R3")["score"] - 6/99)
        self.assertEqual(failed_hour("R3", [over], over), (-1, over))

    def test_vehicle_minutes(self):
        import networkx as nx
        from transit_rl.service.evaluator import evaluate_network
        graph = nx.Graph()
        graph.add_edge(1, 2, travel_time=8)
        graph.add_edge(2, 3, travel_time=5)
        result = evaluate_network(graph, ((1, 2), (2, 3)), {(1, 2): 100, (2, 3): 25})
        self.assertAlmostEqual(result["vehicle_minutes"], 2 * (8 * 2 + 5), places=4)

    def test_fleet_and_failure(self):
        low, last = self.candidate(105), self.candidate(139)
        invalid = self.candidate(80, converged=False)
        self.assertAlmostEqual(score(self.routes, low, "R1") - score(self.routes, low, "R2"), 6/99)
        for v in ("R0", "R1"):
            self.assertEqual(failed_hour(v, [low, last], last), (-1, last))
        value, selected = failed_hour("R2", [invalid, low, last], last)
        self.assertIs(selected, low)
        self.assertAlmostEqual(value, -1 - 12/99)
        self.assertEqual(failed_hour("R2", [invalid], invalid)[0], -3)
