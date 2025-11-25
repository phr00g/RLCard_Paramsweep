import numpy as np
import rlcard
import torch
from collections import deque
from rlcard.agents import RandomAgent
from rlcard.utils import set_seed
import random
import torch.nn as nn
import torch.optim as optim

class Qfunction_2(object):
    name = 'qf2'

    def __init__(self, obssize, actsize, lr):
        """
        Larger DQN architecture using RMSProp optimizer.
        """

        # Select device (same behavior as Qfunction_1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # DEFINE THE MODEL
        self.model = nn.Sequential(
            nn.Linear(obssize, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, actsize)
        ).to(self.device)     # <<< CRITICAL

        self.name = "qf2"

        # DEFINE THE OPTIMIZER
        self.optimizer = optim.RMSprop(
            self.model.parameters(), lr=lr, alpha=0.95, eps=0.01
        )

        self.obssize = obssize
        self.actsize = actsize

    # ----------------------------------------------------
    def _to_one_hot(self, y, num_classes):
        """
        convert an integer vector y into a one-hot representation
        """
        y = y.to(self.device)
        scatter_dim = len(y.size())
        y_tensor = y.view(*y.size(), -1)
        zeros = torch.zeros(*y.size(), num_classes,
                            dtype=torch.float32,
                            device=self.device)
        return zeros.scatter(scatter_dim, y_tensor, 1)

    # ----------------------------------------------------
    def compute_Qvalues(self, states, actions):
        """
        Q(s, a) for selected actions
        """
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)

        q_preds = self.model(states)
        action_onehot = self._to_one_hot(actions, self.actsize)

        q_selected = torch.sum(q_preds * action_onehot, dim=-1)
        return q_selected

    # ----------------------------------------------------
    def compute_maxQvalues(self, states):
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        Qvalues = self.model(states)
        return torch.max(Qvalues, dim=1)[0].detach().cpu().numpy()

    # ----------------------------------------------------
    def compute_argmaxQ(self, state):
        state = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        Qvalue = self.model(state)
        return int(torch.argmax(Qvalue).item())

    # ----------------------------------------------------
    def train(self, states, actions, targets):
        """
        Perform one training step on GPU/CPU depending on device detection.
        """
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)
        targets = torch.tensor(targets, dtype=torch.float32, device=self.device)

        q_preds_selected = self.compute_Qvalues(states, actions)

        # MSE loss (good for DQN TD targets)
        loss = torch.mean((q_preds_selected - targets) ** 2)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.detach().cpu().item()
