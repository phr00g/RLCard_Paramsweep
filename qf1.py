import numpy as np
import rlcard
import torch
from collections import deque
from rlcard.agents import RandomAgent
from rlcard.utils import set_seed
import random

import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class Qfunction_1(object):
    name = 'qf1'

    def __init__(self, obssize, actsize, lr):

        # Device selection (GPU if available, else CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # DEFINE THE MODEL
        self.model = nn.Sequential(
            nn.Linear(obssize, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, actsize),
        ).to(self.device)       # <<<<<< CRITICAL

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.obssize = obssize
        self.actsize = actsize


    # ----------------------------
    # one-hot encoding on DEVICE
    # ----------------------------
    def _to_one_hot(self, y, num_classes):
        y = y.to(self.device)
        scatter_dim = len(y.size())

        y_tensor = y.view(*y.size(), -1)
        zeros = torch.zeros(*y.size(), num_classes, dtype=torch.float32, device=self.device)
        return zeros.scatter(scatter_dim, y_tensor, 1)


    # ----------------------------
    # Compute Q(s, a)
    # ----------------------------
    def compute_Qvalues(self, states, actions):
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)

        q_preds = self.model(states)       # GPU forward pass
        action_onehot = self._to_one_hot(actions, self.actsize)

        q_selected = torch.sum(q_preds * action_onehot, dim=-1)
        return q_selected


    # ----------------------------
    # Compute max_a Q(s, a)
    # ----------------------------
    def compute_maxQvalues(self, states):
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        Qvalues = self.model(states)                     # still on GPU
        return torch.max(Qvalues, dim=1)[0].detach().cpu().numpy()


    # ----------------------------
    # Argmax Q(s, a)
    # ----------------------------
    def compute_argmaxQ(self, state):
        state = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        Qvalue = self.model(state)
        return int(torch.argmax(Qvalue).item())


    # ----------------------------
    # TRAIN STEP
    # ----------------------------
    def train(self, states, actions, targets):

        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)
        targets = torch.tensor(targets, dtype=torch.float32, device=self.device)

        q_preds_selected = self.compute_Qvalues(states, actions)
        loss = torch.mean((q_preds_selected - targets)**2)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.detach().cpu().item()
