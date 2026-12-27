from functools import partial
from config import REWARD_VARIANT, REWARD_VARIANTS, COVERAGE_TARGET, PREVENT_REVISITS
from config import MIN_STOPS, EVALUATION_BUDGET


from transit_rl.service.evaluator import evaluate_network

from transit_rl.actions import (
    FINISH_HOUR,
    generate_edit_candidates
)

from transit_rl.rewards import (
    calculate_normalized_reward, calculate_normalized_candidate_score, failed_hour
)




class ScalableTransitEnvironment:

    def __init__(
        self,
        graph,
        hourly_demands,
        initial_routes,
        max_stops,
        min_stops=MIN_STOPS,
        evaluation_budget=EVALUATION_BUDGET,
        reward_function=None,
        score_function=None,
        reward_variant=REWARD_VARIANT
    ):

        if not hourly_demands:
            raise ValueError("No demand matrices.")

        if evaluation_budget < 1:
            raise ValueError("Invalid budget.")

        self.graph = graph
        self.hourly_demands = hourly_demands

        self.initial_routes = tuple(
            tuple(route) for route in initial_routes
        )

        self.max_stops = max_stops
        self.min_stops = min_stops
        self.evaluation_budget = evaluation_budget

        if reward_variant not in REWARD_VARIANTS:
            raise ValueError(f"Unknown reward variant {reward_variant}")
        self.reward_variant = reward_variant
        self.reward_function = reward_function or partial(
            calculate_normalized_reward, variant=reward_variant)

        self.score_function = score_function or partial(
            calculate_normalized_candidate_score, variant=reward_variant)

        self.done = True

    def reset(self):

        self.hour = 0
        self.routes = self.initial_routes
        self.frequencies = {}
        self.done = False

        self.start_hour()

        return self.get_state()

    def start_hour(self):

        self.candidate_routes = self.routes

        self.edits_used = 0
        self.evaluations_used = 0
        self.exact_evaluations = 0

        self.best_result = None
        self.best_reward = float("-inf")

        self.evaluation_cache = {}

        # Cache generated actions for the current network

        self.action_cache_key = None
        self.action_cache = {}

        self.evaluate_candidate()

        self.initial_score = self.score_function(
            self.routes,
            self.current_result
        )

        self.potential = 0.0

    def evaluate_candidate(self):

        self.evaluations_used += 1

        key = self.candidate_routes

        if key not in self.evaluation_cache:

            self.evaluation_cache[key] = evaluate_network(
                self.graph,
                self.candidate_routes,
                self.hourly_demands[self.hour]
            )

            self.exact_evaluations += 1

        self.current_result = self.evaluation_cache[key]

        reward_info = self.reward_function(
            self.routes,
            self.current_result
        )

        if self.current_result["feasible"]:

            if reward_info["reward"] > self.best_reward:

                self.best_result = self.current_result
                self.best_reward = reward_info["reward"]

    def get_state(self):

        if self.done:
            return None

        return {
            "hour": self.hour,

            "demand": self.hourly_demands[
                self.hour
            ].copy(),

            "routes": self.candidate_routes,

            "committed_routes": self.routes,

            "frequencies": self.frequencies.copy(),

            "candidate_frequencies":
                self.current_result["frequencies"].copy(),

            "fleet": self.current_result["fleet"],

            "coverage": self.current_result["served_ratio"],

            "feasible": self.current_result["feasible"],

            "best_routes":
                self.best_result["state"]
                if self.best_result is not None
                else None,

            "best_reward":
                self.best_reward
                if self.best_result is not None
                else None,

            "edits_used": self.edits_used,

            "remaining_budget":
                self.evaluation_budget
                - self.evaluations_used,

            "initial_score": self.initial_score,

            "potential": self.potential
        }

    def get_edit_candidates(self):

        if self.action_cache_key != self.candidate_routes:

            self.action_cache = generate_edit_candidates(
                self.graph,
                self.candidate_routes,
                max_stops=self.max_stops,
                min_stops=self.min_stops
            )

            self.action_cache_key = self.candidate_routes

        return self.action_cache

    def get_valid_actions(self):

        if self.done:
            return []

        if self.evaluations_used >= self.evaluation_budget:
            return [FINISH_HOUR]

        candidates = self.get_edit_candidates()

        edit_actions = list(candidates.keys())

        if not edit_actions:
            return [FINISH_HOUR]

        if self.best_result is not None:

            return [FINISH_HOUR] + edit_actions

        return edit_actions

    def step(self, action):

        if self.done:
            raise RuntimeError("Episode finished.")

        if action not in self.get_valid_actions():

            raise ValueError(f"Invalid action: {action}")

        if action == FINISH_HOUR:

            return self.finish_hour()

        old_potential = self.potential

        # Retrieve the selected candidate network

        candidates = self.get_edit_candidates()

        self.candidate_routes = candidates[action]

        self.edits_used += 1

        # Evaluate selected candidate only

        self.evaluate_candidate()

        current_score = self.score_function(
            self.routes,
            self.current_result
        )

        self.potential = (
            current_score - self.initial_score
        )

        reward = self.potential - old_potential

        info = {
            "hour": self.hour,
            "action": action,
            "event": "EDIT",

            "fleet": self.current_result["fleet"],

            "feasible": self.current_result["feasible"],

            "edits_used": self.edits_used,

            "evaluations_used": self.evaluations_used,

            "exact_evaluations": self.exact_evaluations,

            "candidate_score": current_score,

            "intermediate_reward": reward,

            "committed": False
        }

        return self.get_state(), reward, False, info

    def finish_hour(self):

        info = {
            "hour": self.hour,

            "event": "FINISH_HOUR",

            "action": FINISH_HOUR,

            "edits_used": self.edits_used,

            "evaluations_used": self.evaluations_used,

            "exact_evaluations": self.exact_evaluations,

            "forced_finish":
                len(self.get_valid_actions()) == 1
        }

        # Case 1: No feasible solution found

        if self.best_result is None:

            self.done = True

            base_reward, failed_result = failed_hour(
                self.reward_variant, self.evaluation_cache.values(), self.current_result)

            reward = base_reward - self.potential

            info["base_reward"] = base_reward
            info["committed"] = False
            info["evaluation"] = failed_result

            return None, reward, True, info

        # Case 2: Commit best feasible network

        result = self.best_result

        reward_info = self.reward_function(
            self.routes,
            result
        )

        base_reward = reward_info["reward"]

        reward = base_reward - self.potential

        self.routes = result["state"]

        self.frequencies = result["frequencies"].copy()

        info["evaluation"] = result
        info["reward_components"] = reward_info
        info["base_reward"] = base_reward
        info["committed"] = True

        self.hour += 1

        self.done = (
            self.hour >= len(self.hourly_demands)
        )

        if not self.done:

            self.start_hour()

        return self.get_state(), reward, self.done, info

class ConstraintAwareEnvironment(
    ScalableTransitEnvironment
):

    def __init__(
        self,
        *args,
        prevent_revisits=PREVENT_REVISITS,
        **kwargs
    ):

        super().__init__(*args, **kwargs)

        self.prevent_revisits = prevent_revisits

    def meets_target(self, result):

        return (
            result is not None
            and result["feasible"]
            and result["served_ratio"] >= COVERAGE_TARGET
        )

    def candidate_key(self, result, reward):

        coverage = result["served_ratio"]

        if self.meets_target(result):

            # Target achieved:
            # Prioritize reward.

            return (
                1,
                reward,
                coverage
            )

        # Feasible fallback:
        # Prioritize coverage.

        return (
            0,
            coverage,
            reward
        )

    def evaluate_candidate(self):

        self.evaluations_used += 1

        key = self.candidate_routes

        # Evaluate only if not already cached.

        if key not in self.evaluation_cache:

            self.evaluation_cache[key] = (
                evaluate_network(
                    self.graph,
                    self.candidate_routes,
                    self.hourly_demands[self.hour]
                )
            )

            self.exact_evaluations += 1

        self.current_result = (
            self.evaluation_cache[key]
        )

        # Never store an infeasible solution as best.

        if not self.current_result["feasible"]:

            return

        reward_info = self.reward_function(
            self.routes,
            self.current_result
        )

        current_reward = reward_info["reward"]

        current_key = self.candidate_key(
            self.current_result,
            current_reward
        )

        # First feasible solution.

        if self.best_result is None:

            self.best_result = self.current_result

            self.best_reward = current_reward

            return

        best_key = self.candidate_key(
            self.best_result,
            self.best_reward
        )

        # Update only when the new candidate
        # is better according to our priorities.

        if current_key > best_key:

            self.best_result = self.current_result

            self.best_reward = current_reward

    def get_valid_actions(self):

        if self.done:

            return []

        # Budget exhausted:
        # Commit best available feasible solution.

        if self.evaluations_used >= self.evaluation_budget:

            return [FINISH_HOUR]

        candidates = self.get_edit_candidates()

        edit_actions = []

        for action, routes in candidates.items():

            network_key = tuple(
                tuple(route)
                for route in routes
            )

            # Prevent repeated network visits.

            if (
                self.prevent_revisits
                and network_key in self.evaluation_cache
            ):

                continue

            edit_actions.append(action)

        # No more available edits.

        if not edit_actions:

            return [FINISH_HOUR]

        # FINISH is allowed voluntarily only
        # if a feasible target network exists.

        if self.meets_target(self.best_result):

            return [FINISH_HOUR] + edit_actions

        return edit_actions

    def finish_hour(self):

        next_state, reward, done, info = (
            super().finish_hour()
        )

        result = info["evaluation"]

        info["target_met"] = (
            info["committed"]
            and self.meets_target(result)
        )

        info["fallback_used"] = (
            info["committed"]
            and not info["target_met"]
        )

        if self.prevent_revisits:

            assert (
                info["evaluations_used"]
                == info["exact_evaluations"]
            ), "Repeated evaluation detected."

        return next_state, reward, done, info
