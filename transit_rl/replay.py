from config import BUFFER_CAPACITY, BATCH_SIZE, HOURLY_GAMMA, EDIT_GAMMA, SEED

import random
import torch

from collections import deque
from dataclasses import dataclass


@dataclass
class Experience:

    state: dict
    action: tuple
    reward: float
    next_state: dict | None
    done: bool
    next_actions: tuple
    discount: float

def copy_state(value):

    if isinstance(value, torch.Tensor):

        return value.detach().cpu().clone()

    if isinstance(value, dict):

        return {
            key: copy_state(item)
            for key, item in value.items()
        }

    if isinstance(value, tuple):

        return tuple(
            copy_state(item)
            for item in value
        )

    return value

def calculate_discount(event, done):

    if done:
        return 0.0

    if event == "EDIT":
        return EDIT_GAMMA

    if event == "FINISH_HOUR":
        return HOURLY_GAMMA

    raise ValueError(f"Unknown event: {event}")

class DynamicReplayBuffer:

    def __init__(
        self,
        capacity=BUFFER_CAPACITY,
        seed=SEED
    ):

        if capacity < 1:
            raise ValueError("Invalid capacity.")

        self.buffer = deque(maxlen=capacity)

        self.rng = random.Random(seed)

    def push(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_actions,
        event
    ):

        discount = calculate_discount(
            event,
            done
        )

        if done:

            next_state = None
            next_actions = ()

        elif next_state is None or not next_actions:

            raise ValueError(
                "Non-terminal experience requires "
                "next state and valid actions."
            )

        experience = Experience(

            state=copy_state(state),

            action=action,

            reward=float(reward),

            next_state=copy_state(next_state),

            done=bool(done),

            next_actions=tuple(next_actions),

            discount=discount
        )

        self.buffer.append(experience)

    def sample(self, batch_size=BATCH_SIZE):

        if not 1 <= batch_size <= len(self.buffer):

            raise ValueError(
                "Invalid batch size."
            )

        return self.rng.sample(
            list(self.buffer),
            batch_size
        )

    def __len__(self):

        return len(self.buffer)
