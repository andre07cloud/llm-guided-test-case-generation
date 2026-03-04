import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import os
from sycogen.agents.abstract_agent import AbstractAgent

class QNetwork(nn.Module):
    """Neural network for approximating Q-values."""

    def __init__(self, state_size, action_size):
        super(QNetwork, self).__init__()
        # size = [24, 24]
        size = [24, 24]
        self.fc1 = nn.Linear(state_size, size[0])
        self.fc2 = nn.Linear(size[0], size[1])
        self.fc3 = nn.Linear(size[1], action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class DeepQAgent(AbstractAgent):
    """Deep Q-Learning implementation using PyTorch that predicts actions from observations
    and updates its model from observed transitions."""

    def __init__(
        self,
        state_size,
        action_size,
        learning_rate=0.001,
        gamma=0.95,
        epsilon=0.2,
        epsilon_decay=0.995,
        epsilon_min=0.01,
        memory_size=2000,
        batch_size=32,
        device=None,
    ):
        """
        Initialize the Deep Q-Learning model.

        Args:
            state_size: Size of the observation/state space
            action_size: Number of possible actions
            learning_rate: Learning rate for the neural network
            gamma: Discount factor for future rewards
            epsilon: Exploration rate
            epsilon_decay: Rate at which epsilon decays over time
            epsilon_min: Minimum value for epsilon
            memory_size: Size of the replay memory
            batch_size: Number of samples to use for learning
            device: Device to run the model on ('cpu' or 'cuda')
        """
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=memory_size)
        self.gamma = gamma  # discount rate
        self.epsilon = epsilon  # exploration rate
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.done = False
        self.name = "DQN"
        self.total_steps = 0
        self.exploration_steps = 1000  # Number of steps to explore before exploiting

        # Set device (CPU or GPU)
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Create main model (for taking actions)
        self.model = QNetwork(state_size, action_size).to(self.device)

        # Create target model (for stable Q-value targets)
        self.target_model = QNetwork(state_size, action_size).to(self.device)
        self.update_target_model()

        # Set optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # Loss function
        self.criterion = nn.MSELoss()

        # Step counter for periodic target network updates
        self.update_counter = 0
        self.target_update_frequency = 10  # Update target network every N steps

    def update_target_model(self):
        """Copy weights from main model to target model."""
        self.target_model.load_state_dict(self.model.state_dict())

    def remember(self, state, action, reward, next_state, done):
        """Store transition in memory for replay."""
        self.memory.append((state, action, reward, next_state, done))

    def predict(self, obs, ego_pose=None, adv_pose=None, first=False):
        """Predict an action from the current observation using epsilon-greedy policy."""
        # Preprocess observation

        # ego_state = obs[:4]
        ##adv_state = obs[4:]
        # ego_pose = ego_state[:2]
        # adv_pose = adv_state[:2]
        # distance_x = adv_pose[0] - ego_pose[0]
        # if distance_x > 0 and distance_x < 20:
        #    self.done = False
        # else:
        #    self.done = True
        # state = self._preprocess_observation(obs)
        state = np.array(obs, dtype=np.float32)
        if self.total_steps < self.exploration_steps:
            self.total_steps += 1
            return random.randrange(self.action_size)

        # With probability epsilon, take a random action (exploration)
        if first or np.random.rand() <= self.epsilon:
            self.total_steps += 1
            return random.randrange(self.action_size)

        # Otherwise, take the best action according to the model (exploitation)
        self.model.eval()  # Set to evaluation mode
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.model(state_tensor)
            action = torch.argmax(q_values).item()

        self.total_steps += 1
        return action

    def _preprocess_observation(self, obs):
        """Convert observation to a flat array for the neural network."""
        # Combine all parts of the observation into a single array
        obs = [float(x) for x in obs[0]] + [float(x) for x in obs[1]]

        return np.array(obs, dtype=np.float32)

    def update(self, obs, action, next_obs, reward, info, done, truncated):
        """Update the model based on observed transition."""
        # Preprocess observations
        # state = self._preprocess_observation(obs)
        # next_state = self._preprocess_observation(next_obs)
        state = np.array(obs, dtype=np.float32)
        next_state = np.array(next_obs, dtype=np.float32)

        # Store transition in replay memory
        self.remember(state, action, reward, next_state, done)

        # If we have enough samples, perform a training step
        if len(self.memory) >= self.batch_size:
            self._replay()
            self.update_counter += 1

        # Decay epsilon for less exploration over time
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        # Periodically update target network
        if self.update_counter % self.target_update_frequency == 0:
            self.update_target_model()

    def _replay(self):
        """Train the model using randomly sampled experiences from memory."""
        # Sample a minibatch from memory
        minibatch = random.sample(self.memory, self.batch_size)

        # Prepare batch data
        states = []
        targets = []

        self.model.train()  # Set to training mode

        for state, action, reward, next_state, done in minibatch:
            state_tensor = torch.FloatTensor(state).to(self.device)
            next_state_tensor = torch.FloatTensor(next_state).to(self.device)

            # Get current Q-values
            current_q = self.model(state_tensor.unsqueeze(0))

            # Create target Q-value
            target_q = current_q.clone().detach()

            if done:
                target_q[0][action] = reward
            else:
                # Double DQN implementation
                with torch.no_grad():
                    # Select action using the main network
                    next_action = torch.argmax(
                        self.model(next_state_tensor.unsqueeze(0))
                    ).item()
                    # Evaluate the action using the target network
                    max_next_q = self.target_model(next_state_tensor.unsqueeze(0))[0][
                        next_action
                    ]
                    target_q[0][action] = reward + self.gamma * max_next_q

            states.append(state_tensor)
            targets.append(target_q[0])

        # Convert lists to tensors
        states_batch = torch.stack(states)
        targets_batch = torch.stack(targets)

        # Zero the gradients
        self.optimizer.zero_grad()

        # Forward pass
        outputs = self.model(states_batch)

        # Calculate loss
        loss = self.criterion(outputs, targets_batch)

        # Backward pass and optimize
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def save(self, filepath):
        """Save model to file."""
        if not os.path.exists(os.path.dirname(filepath)):
            os.makedirs(os.path.dirname(filepath))
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "target_model_state_dict": self.target_model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
            },
            filepath,
        )

    def load(self, filepath):
        """Load model from file."""
        checkpoint = torch.load(filepath)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.target_model.load_state_dict(checkpoint["target_model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = checkpoint["epsilon"]

    def reset(self):
        """Reset the model to its initial state."""
        return
