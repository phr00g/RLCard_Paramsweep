# utility for model testing and parameter sweep
#global utilities, unchanging with model
import numpy as np
import rlcard
import torch
from collections import deque
from rlcard.agents import RandomAgent
from rlcard.utils import set_seed
import random
import pandas as pd
from qf1 import Qfunction_1
from qf2 import Qfunction_2
import uuid
import itertools




# Implement replay buffer
class ReplayBuffer(object):

    def __init__(self, maxlength):
        """
        maxlength: max number of tuples to store in the buffer
        if there are more tuples than maxlength, pop out the oldest tuples
        """
        self.buffer = deque()
        self.number = 0
        self.maxlength = maxlength

    def append(self, experience):
        """
        this function implements appending new experience tuple
        experience: a tuple of the form (s,a,r,s^prime)
        """
        self.buffer.append(experience)
        self.number += 1

    def pop(self):
        """
        pop out the oldest tuples if self.number > self.maxlength
        """
        while self.number > self.maxlength:
            self.buffer.popleft()
            self.number -= 1

    def sample(self, batchsize):
        """
        this function samples 'batchsize' experience tuples
        batchsize: size of the minibatch to be sampled
        return: a list of tuples of form (s,a,r,s^prime)
        """
        minibatch = random.sample(self.buffer,batchsize)
        return minibatch
    
def run_target_update(Qprincipal, Qtarget):
    for v,v_ in zip(Qprincipal.model.parameters(), Qtarget.model.parameters()):
        v_.data.copy_(v.data)

#init random values to overwrite later

def get_epsilon(ep,epsilon_start,epsilon_end,epsilon_decay_episodes):
    frac = min(ep / epsilon_decay_episodes, 1.0)
    return epsilon_start + frac * (epsilon_end - epsilon_start)
#---------------------------------------------------------------------------

#train and eval loop for povided dqn arch class and metaparams, ReplayBuffer class is global
def train_and_eval(Qfunc, lr, batchsize, maxlength, tau, episodes,
                   initialsize, epsilon_start, epsilon_end, gamma):

    # Unique run ID
    run_id = str(uuid.uuid4())

    np.bool8 = np.bool
    epsilon_decay_episodes = int(episodes / 2)

    set_seed(42)
    env = rlcard.make('leduc-holdem')

    # Get obs/action dimensions
    state, player_id = env.reset()
    obssize = len(state["obs"])
    actsize = env.num_actions

    # Create Q-networks
    Qprincipal = Qfunc(obssize, actsize, lr)
    Qtarget = Qfunc(obssize, actsize, lr)
    run_target_update(Qprincipal, Qtarget)

    # Set device from Qprincipal
    device = Qprincipal.device

    buffer = ReplayBuffer(maxlength)
    rrecord = []
    moving_averages = []
    totalstep = 0

    for episode in range(episodes):
        state, player_id = env.reset()
        rsum = 0

        while not env.is_over():
            if player_id == 0:
                obs = state["obs"]
                legal_actions = list(state["legal_actions"].keys())

                epsilon = get_epsilon(
                    episode, epsilon_start, epsilon_end, epsilon_decay_episodes
                )

                # Epsilon-greedy
                if np.random.rand() < epsilon:
                    action = np.random.choice(legal_actions)
                else:
                    # GPU forward pass
                    obs_tensor = torch.tensor(
                        obs, dtype=torch.float32, device=device
                    ).unsqueeze(0)

                    qvalues = (
                        Qprincipal.model(obs_tensor)
                        .detach()
                        .cpu()
                        .numpy()
                        .flatten()
                    )

                    mask = np.full_like(qvalues, -1e9, dtype=np.float32)
                    mask[legal_actions] = qvalues[legal_actions]
                    action = int(mask.argmax())

                next_state, next_player_id = env.step(action)

                if env.is_over():
                    payoffs = env.get_payoffs()
                    r = payoffs[0]
                    done_ = 1
                    newobs = np.zeros_like(obs)
                    rsum += r
                else:
                    r = 0.0
                    done_ = 0
                    player0_state = env.get_state(0)
                    newobs = player0_state["obs"]

                # Store transition
                buffer.append((obs, action, r, done_, newobs))
                while buffer.number > maxlength:
                    buffer.pop()

                state = next_state
                player_id = next_player_id

            else:
                # Opponent random policy
                legal_actions = list(state["legal_actions"].keys())
                action = np.random.choice(legal_actions)
                state, player_id = env.step(action)

            # Training
            if buffer.number >= max(batchsize, initialsize):
                minibatch = buffer.sample(batchsize)
                obs_b, act_b, rew_b, done_b, newobs_b = map(np.array, zip(*minibatch))

                maxQnext = Qtarget.compute_maxQvalues(newobs_b)
                targets = rew_b + gamma * (1 - done_b) * maxQnext

                loss = Qprincipal.train(obs_b, act_b, targets)

            if totalstep % tau == 0:
                run_target_update(Qprincipal, Qtarget)

            totalstep += 1

        rrecord.append(rsum)

        # Moving average
        if len(rrecord) >= 100:
            moving_averages.append(np.mean(rrecord[-100:]))

    return run_id, rrecord, moving_averages


#multi processing stuff

#worker function expects hyperparams as a dict
def worker(params):
    # force this process to use GPU 0
    torch.cuda.set_device(0)
    #torch.set_num_threads(1)
    #torch.set_num_interop_threads(1)

    # Run your training
    id, record, avgs = train_and_eval(
        Qfunc=params['model'],  # or Qfunction_2
        lr=params["lr"],
        batchsize=params["batchsize"],
        maxlength=params["maxlength"],
        tau=params["tau"],
        episodes=params["episodes"],
        initialsize=params["initialsize"],
        epsilon_start=params["epsilon_start"],
        epsilon_end=params["epsilon_end"],
        gamma=params["gamma"],
    )

    # Save artifacts (disk writes are fine here)
    np.save(f"moving_averages/{id}", avgs)
    np.save(f"raw_scores/{id}", record)

    # Return a row for the DataFrame, now in
    params_out = params.copy()
    params_out["id"] = id
    params_out["final_ma"] = avgs[-1]

    #change model parameter to name of model for saving
    params_out['model'] = params_out['model'].name #class definition object attribute (string)

    #save to independent csv in csvs folder
    df = pd.DataFrame([params_out])
    df.to_csv(f"/home/phroog/Documents/columbia/rl/proj/csvs/{id}.csv")

    return params_out
    #note this returns the hyperparams of the sweep, along with the id and final moving_average
    #this will be appended to a list and one-shot put into a dataframe



#sweep collection generator used in multiprocessing

def build_sweep():
    print("Building sweep, to modify target hyperparams, edit this function in utils.py")
    lrs = np.linspace(1e-4,1e-3,2)
    taus = np.linspace(500,2000,4, dtype=int)
    gammas = np.linspace(.9,.99,3)
    batch_sizes = [16,32,64,128]
    maxlengths = np.linspace(10000,50000,4, dtype=int)
    num_eps = [5000,15000]
    epsilon_ends = np.linspace(0.01,0.1,3)
    #models = [Qfunction_1,Qfunction_2]
    models = [Qfunction_1]

    initialsize = 2000
    epsilon_start = 1
    
    sweep = []
    for lr, tau, gamma, bs, ml, neps, eps_end, model in itertools.product(
        lrs, taus, gammas, batch_sizes, maxlengths, num_eps, epsilon_ends,models
    ):
        sweep.append({
            "lr": lr,
            "tau": tau,
            "gamma": gamma,
            "batchsize": bs,
            "maxlength": ml,
            "episodes": neps,
            "initialsize": initialsize,
            "epsilon_start": epsilon_start,
            "epsilon_end": eps_end,
            "model" : model #note here was pass the model class definition, but will be only string name when saved later
        })
    return sweep