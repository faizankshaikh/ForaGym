# import important libraries and modules
import gymnasium as gym
import numpy as np

from itertools import product
from gymnasium import spaces


class ForaGym(gym.Env):
    """
    ForaGym Simple Environment.

    ### Description
    A simple foraging environment where an agent has to survive for a given number of days
    by choosing to forage or wait, while managing life points and weather conditions.

    ### Actions
    The action space is discrete with 2 actions:
    0: "Wait" - Stay and do nothing, costs 1 life point.
    1: "Forage" - Attempt to find food, outcome depends on field state and weather.

    ### Observations
    The observation space is a dictionary containing:
    - days_left: discrete value (0 to 5)
    - life_points: discrete value (0 to 4)
    - field_state: multi-binary array indicating field states
    - weather_type: discrete value (0: Clear, 1: Rainy)

    ### Reward
    - -1 if the agent runs out of life points (dies).
    - 0 otherwise.

    ### Arguments
    - render_mode: "human" or "text" for output rendering.
    """
    metadata = {"render_modes": ["human", "text"]}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode

        self.ACTION_DICT = {0: "Wait", 1: "Forage"}
        self.WEATHER_DICT = {0: "Clear", 1: "Rainy"}

        self.NUM_DAYS_LEFT = 6
        self.NUM_LIFE_POINTS = 5
        self.NUM_FIELDS = 5
        self.NUM_WEATHER_TYPES = 2
        self.BAD_WEATHER_EFFECT = 0.1
        self.NUM_ACTIONS = len(self.ACTION_DICT)

        self.action_space = spaces.Discrete(self.NUM_ACTIONS)
        self.observation_space = spaces.Dict(
            {
                "days_left": spaces.Discrete(self.NUM_DAYS_LEFT),
                "life_points": spaces.Discrete(self.NUM_LIFE_POINTS),
                "field_state": spaces.MultiBinary(self.NUM_FIELDS),
                "weather_type": spaces.Discrete(self.NUM_WEATHER_TYPES)
            }
        )

        self.NUM_STATES = (
            self.NUM_DAYS_LEFT * self.NUM_LIFE_POINTS * (self.NUM_FIELDS + 1) * self.NUM_WEATHER_TYPES
        )

        self.NUM_INTERNAL_STATES = self.NUM_FIELDS * self.NUM_WEATHER_TYPES

        self.is_dead = False
        
        self.P = {
            state: {action: [] for action in range(self.NUM_ACTIONS)}
            for state in range(self.NUM_STATES)
        }

        self._get_new_day(with_life_points=True)

        self._get_transition_probs()

    def _get_new_day(self, with_days_left=False, with_life_points=True):
        """Advances the environment to a new day, sampling new weather and field states.

        Args:
            with_days_left (bool, optional): If True, resets days_left to 5. Defaults to False.
            with_life_points (bool, optional): If True, samples new life_points. Defaults to True.
        """
        if with_days_left:
            self.days_left = 5


        if with_life_points:
            self.life_points = 0
            while not self.life_points:
                self.life_points = int(self.np_random.integers(0, self.NUM_LIFE_POINTS))

        field_state_sum = 0
        while not field_state_sum:
            self.field_state = self.np_random.integers(0, 2, size=self.NUM_FIELDS, dtype=np.int8)
            field_state_sum = sum(self.field_state)

        self.weather_type = int(self.np_random.integers(0, self.NUM_WEATHER_TYPES))



    def _get_transition_probs(self):
        """Precomputes the entire transition probability matrix (self.P) for all states and actions."""
        for days_left in range(1, self.NUM_DAYS_LEFT):
            for life_point in range(1, self.NUM_LIFE_POINTS):
                for field in range(1, self.NUM_FIELDS + 1):
                    for weather in range(self.NUM_WEATHER_TYPES):
                        prob_success = np.clip(field / self.NUM_FIELDS - weather*self.BAD_WEATHER_EFFECT, 0, 1)
                        prob_failure = np.clip(1 - prob_success, 0, 1)

                        enc_state = self.encode(days_left, life_point, field, weather)

                        for action in range(self.NUM_ACTIONS):
                            if action:
                                # forage but fail
                                new_days_left_failure = np.clip(days_left - 1, 0, self.NUM_DAYS_LEFT - 1)
                                new_life_point_failure = np.clip(life_point - 2, 0, self.NUM_LIFE_POINTS - 1)
                                new_field_failure = list(range(1, self.NUM_FIELDS + 1))
                                new_weather_failure = list(range(self.NUM_WEATHER_TYPES))
                                new_states = list(product([new_days_left_failure], [new_life_point_failure], new_field_failure, new_weather_failure))
                                for new_days_left, new_life_point, new_field, new_weather in new_states:
                                    new_enc_state = self.encode(new_days_left, new_life_point, new_field, new_weather)
                                    if not new_life_point:
                                        self.P[enc_state][action].append([prob_failure / len(new_states), new_enc_state, -1, True])
                                    elif not new_days_left:
                                        self.P[enc_state][action].append([prob_failure / len(new_states), new_enc_state, 0, True])
                                    else:
                                        self.P[enc_state][action].append([prob_failure / len(new_states), new_enc_state, 0, False])
                                # forage and found
                                new_days_left_success = np.clip(days_left - 1, 0, self.NUM_DAYS_LEFT - 1)
                                new_life_point_success = np.clip(life_point + 1, 0, self.NUM_LIFE_POINTS - 1)
                                new_field_success = list(range(1, self.NUM_FIELDS + 1))
                                new_weather_success = list(range(self.NUM_WEATHER_TYPES))
                                new_states = list(product([new_days_left_success], [new_life_point_success], new_field_success, new_weather_success))
                                for new_days_left, new_life_point, new_field, new_weather in new_states:
                                    new_enc_state = self.encode(new_days_left, new_life_point, new_field, new_weather)
                                    if not new_life_point:
                                        self.P[enc_state][action].append([prob_success / len(new_states), new_enc_state, -1, True])
                                    elif not new_days_left:
                                        self.P[enc_state][action].append([prob_success / len(new_states), new_enc_state, 0, True])
                                    else:
                                        self.P[enc_state][action].append([prob_success / len(new_states), new_enc_state, 0, False])
                            else:
                                # wait
                                new_days_left_wait = np.clip(days_left - 1, 0, self.NUM_DAYS_LEFT - 1)
                                new_life_point_wait = np.clip(life_point - 1, 0, self.NUM_LIFE_POINTS - 1)
                                new_field_wait = list(range(1, self.NUM_FIELDS + 1))
                                new_weather_wait = list(range(self.NUM_WEATHER_TYPES))
                                new_states = list(product([new_days_left_wait], [new_life_point_wait], new_field_wait, new_weather_wait))
                                for new_days_left, new_life_point, new_field, new_weather in new_states:
                                    new_enc_state = self.encode(new_days_left, new_life_point, new_field, new_weather)
                                    if not new_life_point:
                                        self.P[enc_state][action].append([1.0 / len(new_states), new_enc_state, -1, True])
                                    elif not new_days_left:
                                        self.P[enc_state][action].append([1.0 / len(new_states), new_enc_state, 0, True])
                                    else:
                                        self.P[enc_state][action].append([1.0 / len(new_states), new_enc_state, 0, False])

    def encode(self, days_left, life_point, field, weather):
        """Encodes discrete components into a single integer state index.

        Args:
            days_left (int): Remaining days.
            life_point (int): Remaining life points.
            field (int): Field state sum.
            weather (int): Current weather type.

        Returns:
            int: The encoded state index.
        """
        enc_state = days_left

        enc_state *= self.NUM_LIFE_POINTS
        enc_state += life_point

        enc_state *= (self.NUM_FIELDS + 1)
        enc_state += field

        enc_state *= self.NUM_WEATHER_TYPES
        enc_state += weather

        return enc_state

    def decode(self, enc_state):
        """Decodes an integer state index back into its components: [days_left, life_points, field, weather].

        Args:
            enc_state (int): The encoded state index.

        Returns:
            list: Decoded components [days_left, life_points, field, weather].
        """
        out = []
        out.append(enc_state % self.NUM_WEATHER_TYPES)
        enc_state = enc_state // self.NUM_WEATHER_TYPES

        out.append(enc_state % (self.NUM_FIELDS + 1))
        enc_state = enc_state // (self.NUM_FIELDS + 1)

        out.append(enc_state % self.NUM_LIFE_POINTS)
        enc_state = enc_state // self.NUM_LIFE_POINTS

        out.append(enc_state)

        return list(reversed(out))

    def _get_obs(self):
        """Constructs and returns the current observation dictionary.
        
        Returns:
            dict: The observation containing days_left, life_points, field_state, and weather_type.
        """
        return {
            "days_left": self.days_left,
            "life_points": self.life_points,
            "field_state": self.field_state,
            "weather_type": self.weather_type,
        }

    def step(self, action):
        """Takes a step in the environment given an action.
        
        Args:
            action (int): The action to take (0: Wait, 1: Forage).
            
        Returns:
            tuple: A tuple containing:
                - dict: The new observation.
                - float: The reward for the step.
                - bool: True if the episode has terminated.
                - bool: True if the episode has truncated.
                - dict: Additional information about the transition.
        """
        self._get_new_day(with_life_points=False)

        enc_state = self.encode(int(self.days_left), int(self.life_points), int(sum(self.field_state)), int(self.weather_type))
        P = self.P[enc_state][action]
        
        if action:
            chance = self.np_random.random()
            
            if chance >= P[0][0]*(self.NUM_INTERNAL_STATES):
                prob_transition, new_state, reward, self.is_dead = P[self.NUM_INTERNAL_STATES]
            else:
                prob_transition, new_state, reward, self.is_dead = P[0]
        else:
            chance = 0
            prob_transition, new_state, reward, self.is_dead = P[0]

        self.days_left, self.life_points, _, _ = self.decode(new_state)

        if self.days_left <= 0:
            self.is_dead = True

        return self._get_obs(), float(reward), self.is_dead, False, {"chance": chance, "prob_transition": prob_transition}

    def reset(self, seed=None, options=None):
        """Resets the environment to the initial state (day 5) and returns the initial observation."""
        super().reset(seed=seed)
        self._get_new_day(with_days_left=True)
        
        return self._get_obs(), {}

    def render(self):
        """Renders the current state to the terminal."""
        print(f"--Days left: {self.days_left}")
        print(f"--State of Field: {self.field_state}")
        print(f"--Current life: {self.life_points}")
        print(f"--Type of Weather: {self.WEATHER_DICT[self.weather_type]}")