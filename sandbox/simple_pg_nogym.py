import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical
from torch.optim import Adam
import numpy as np


# CHANGED (no gym): our own environment instead of gym.make(...). It only needs reset() and step().
class PointEnv:
    """A point on a 2D grid must walk to a random goal in 20 steps."""
    moves = np.array([(0, 1), (0, -1), (-1, 0), (1, 0)])  # action 0=up 1=down 2=left 3=right
    obs_dim = 4                                           # obs = [x, y, goal_x, goal_y]
    n_acts = 4
    max_steps = 20

    def reset(self):
        self.pos = np.zeros(2)
        self.goal = np.random.randint(-5, 6, size=2).astype(float)
        self.t = 0
        return np.concatenate([self.pos, self.goal]), {}       # (obs, info), same as gymnasium

    def step(self, act):
        self.pos = self.pos + self.moves[act]
        self.t += 1
        rew = -np.linalg.norm(self.goal - self.pos)            # closer to the goal = higher reward
        truncated = self.t >= self.max_steps                   # time limit
        return np.concatenate([self.pos, self.goal]), rew, False, truncated, {}  # obs, rew, terminated, truncated, info

def mlp(sizes, activation=nn.Tanh, output_activation=nn.Identity):
    # Build a feedforward neural network.
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)

def train(hidden_sizes=[32], lr=1e-2,
          epochs=50, batch_size=5000):  # CHANGED (no gym): no env_name / render

    # make environment, get obs / act dims
    env = PointEnv()  # CHANGED (no gym)
    obs_dim = env.obs_dim
    n_acts = env.n_acts

    # make core of policy network
    # a policy is a rule used by an agent to decide what actions to take
    # a policy network is a nn that functions as the policy
    logits_net = mlp(sizes=[obs_dim]+hidden_sizes+[n_acts])

    # make function to compute action distribution
    # action distribution is how likely the policy is to pick each possible action given current observation
    def get_policy(obs):
        logits = logits_net(obs)
        return Categorical(logits=logits)

    # make action selection function (outputs int actions, sampled from policy)
    def get_action(obs):
        return get_policy(obs).sample().item()

    # make loss function whose gradient, for the right data, is policy gradient
    # in policy gradients, loss function means nothing (only direction of gradient means anything), we only care about average return
    # the right data means: 
    # 1. on-policy: data is collected from current policy
    # 2. correct weights: correct action maps
    # 3. constant weights: R (total reward over whole episode) carries no gradient
    # the wrong data means:
    # 1. off-policy: average is over wrong distribution so gradient is biased; this is why we can't run policy gradient directly on UniTraj's logged trajectories
    # 2. mismatched weights: random actions get credited or blamed
    # 3. weights with gradients: extra unintended gradient terms (why we use torch.no_grad())
    # 4. too little data: training is noisy and unstable
    def compute_loss(obs, act, weights):
        logp = get_policy(obs).log_prob(act)
        return -(logp * weights).mean()

    # make optimizer
    optimizer = Adam(logits_net.parameters(), lr=lr)

    # for training policy
    def train_one_epoch():
        # make some empty lists for logging.
        batch_obs = []          # for observations
        batch_acts = []         # for actions
        batch_weights = []      # for R(tau) weighting in policy gradient
        batch_rets = []         # for measuring episode returns
        batch_lens = []         # for measuring episode lengths

        # reset episode-specific variables
        obs, _ = env.reset()    # first obs comes from starting distribution (gymnasium: returns obs, info)
        done = False            # signal from environment that episode is over
        ep_rews = []            # list for rewards accrued throughout ep

        # collect experience by acting in the environment with current policy
        while True:

            # save obs
            batch_obs.append(obs.copy())

            # act in the environment
            act = get_action(torch.as_tensor(obs, dtype=torch.float32))
            obs, rew, terminated, truncated, _ = env.step(act)  # gymnasium: 5 values
            done = terminated or truncated  # time limit reached

            # save action, reward
            batch_acts.append(act)
            ep_rews.append(rew)

            if done:
                # if episode is over, record info about episode
                ep_ret, ep_len = sum(ep_rews), len(ep_rews)
                batch_rets.append(ep_ret)
                batch_lens.append(ep_len)

                # the weight for each logprob(a|s) is R(tau)
                batch_weights += [ep_ret] * ep_len

                # reset episode-specific variables
                (obs, _), done, ep_rews = env.reset(), False, []

                # end experience loop if we have enough of it
                if len(batch_obs) > batch_size:
                    break

        # take a single policy gradient update step
        optimizer.zero_grad()
        batch_loss = compute_loss(obs=torch.as_tensor(np.array(batch_obs), dtype=torch.float32),
                                  act=torch.as_tensor(batch_acts, dtype=torch.int32),
                                  weights=torch.as_tensor(batch_weights, dtype=torch.float32)
                                  )
        batch_loss.backward()
        optimizer.step()
        return batch_loss, batch_rets, batch_lens

    # training loop
    for i in range(epochs):
        batch_loss, batch_rets, batch_lens = train_one_epoch()
        print('epoch: %3d \t loss: %.3f \t return: %.3f \t ep_len: %.3f'%
                (i, batch_loss, np.mean(batch_rets), np.mean(batch_lens)))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', type=float, default=1e-2)
    args = parser.parse_args()
    print('\nUsing simplest formulation of policy gradient.\n')
    train(lr=args.lr)  # CHANGED (no gym)