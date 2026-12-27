from config import LEARNING_RATE, EPSILON_START, EPSILON_END, EPSILON_DECAY_EPISODES, TARGET_UPDATE_INTERVAL, WARMUP_STEPS, GRADIENT_CLIP, HUBER_BETA, SEED

import random

import torch
import torch.nn as nn

from transit_rl.models.q_network import (
    DynamicQNetwork
)

from transit_rl.replay import (
    DynamicReplayBuffer,
    BUFFER_CAPACITY,
    BATCH_SIZE
)






class GNNDoubleDQNAgent:

    def __init__(
        self,
        seed=SEED,
        batch_size=BATCH_SIZE,
        warmup_steps=WARMUP_STEPS,
        target_update_interval=TARGET_UPDATE_INTERVAL
    ):

        torch.manual_seed(seed)

        self.rng = random.Random(seed)

        self.online_network = DynamicQNetwork()

        self.target_network = DynamicQNetwork()

        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )

        self.target_network.eval()

        self.target_network.requires_grad_(False)

        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(),
            lr=LEARNING_RATE
        )

        self.loss_function = nn.SmoothL1Loss(beta=HUBER_BETA)

        self.replay_buffer = DynamicReplayBuffer(
            capacity=BUFFER_CAPACITY,
            seed=seed
        )

        self.batch_size = batch_size

        self.warmup_steps = warmup_steps

        self.target_update_interval = (
            target_update_interval
        )

        self.epsilon = EPSILON_START

        self.environment_steps = 0
        self.legacy_decay_steps = None

        self.learning_steps = 0

    def select_action(
        self,
        encoded_state,
        valid_actions,
        explore=True
    ):

        if not valid_actions:
            raise ValueError("No valid actions.")

        if len(valid_actions) == 1:
            return valid_actions[0]

        # Exploration

        if explore and self.rng.random() < self.epsilon:

            return self.rng.choice(valid_actions)

        # Exploitation

        with torch.no_grad():

            q_values = self.online_network(
                encoded_state,
                valid_actions
            )

        best_index = q_values.argmax().item()

        return valid_actions[best_index]

    def start_episode(self, episode):
        if self.legacy_decay_steps is not None:
            return
        if episode < 1:
            raise ValueError("Training episodes start at 1.")
        if episode >= EPSILON_DECAY_EPISODES:
            self.epsilon = EPSILON_END
        else:
            fraction = (episode - 1) / (EPSILON_DECAY_EPISODES - 1)
            self.epsilon = EPSILON_START + fraction * (EPSILON_END - EPSILON_START)

    def record_environment_step(self):
        self.environment_steps += 1
        # Preserve the original exploration schedule only for version 1 resumes.
        if self.legacy_decay_steps is not None:
            elapsed = max(0, self.environment_steps - self.warmup_steps)
            fraction = min(elapsed / self.legacy_decay_steps, 1.0)
            self.epsilon = EPSILON_START + fraction * (EPSILON_END - EPSILON_START)

    @torch.no_grad()
    def calculate_targets(self, batch):
        targets = torch.tensor([experience.reward for experience in batch], dtype=torch.float32)
        continuing = [(index, exp) for index, exp in enumerate(batch) if not exp.done]
        if not continuing:
            return targets

        indices, experiences = zip(*continuing)
        states = [exp.next_state for exp in experiences]
        next_actions = [exp.next_actions for exp in experiences]

        # A state with one valid action already has its next action selected.
        choices = [index for index, actions in enumerate(next_actions) if len(actions) > 1]
        best_actions = [actions[0] for actions in next_actions]
        online_values = self.online_network.forward_batch(
            [states[index] for index in choices],
            [next_actions[index] for index in choices],
        )
        for index, values in zip(choices, online_values):
            best_actions[index] = next_actions[index][values.argmax().item()]

        # The target network evaluates only the actions selected above.
        next_values = torch.cat(self.target_network.forward_batch(
            states, [(action,) for action in best_actions]
        ))
        discounts = targets.new_tensor([exp.discount for exp in experiences])
        targets[list(indices)] += discounts * next_values
        return targets

    def calculate_target(self, experience):
        return self.calculate_targets((experience,))[0]

    def learn(self):
        if len(self.replay_buffer) < max(self.warmup_steps, self.batch_size):
            return None

        batch = self.replay_buffer.sample(self.batch_size)
        self.online_network.train()
        self.optimizer.zero_grad()
        predictions = torch.cat(self.online_network.forward_batch(
            [exp.state for exp in batch], [(exp.action,) for exp in batch]
        ))
        loss = self.loss_function(predictions, self.calculate_targets(batch))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.online_network.parameters(), GRADIENT_CLIP, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.learning_steps += 1
        if self.learning_steps % self.target_update_interval == 0:
            self.update_target_network()
        return loss.item()

    def update_target_network(self):

        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )
