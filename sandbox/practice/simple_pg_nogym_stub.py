import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical
from torch.optim import Adam
import numpy as np


# our own environment instead of gym.make(...). It only needs reset() and step().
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
          epochs=50, batch_size=5000):

    # make environment, get obs / act dims
    env = PointEnv()
    obs_dim = env.obs_dim
    n_acts = env.n_acts

    # ===== 1. POLICY NETWORK =====
    # TODO: build logits_net with mlp(): obs_dim in -> hidden_sizes -> one logit per action out
    logits_net = None

    # TODO: get_policy(obs) -> action distribution (a Categorical over the n_acts actions)
    def get_policy(obs):
        pass

    # TODO: get_action(obs) -> one action as a plain int (env.step needs an int, not a distribution)
    def get_action(obs):
        pass

    # ===== 4. LOSS =====
    # TODO: compute_loss(obs, act, weights) -> scalar whose gradient is the policy gradient
    #   log-probability of the actions that were taken, weighted, averaged, negated
    #   (notes: the right data = on-policy, correct weights, weights carry no gradient)
    def compute_loss(obs, act, weights):
        pass

    # ===== 5. OPTIMIZER =====
    # TODO: optimizer over the policy network's parameters, learning rate lr
    optimizer = None

    # for training policy
    def train_one_epoch():
        # make some empty lists for logging.
        batch_obs = []          # for observations
        batch_acts = []         # for actions
        batch_weights = []      # for R(tau) weighting in policy gradient
        batch_rets = []         # for measuring episode returns
        batch_lens = []         # for measuring episode lengths

        # reset episode-specific variables
        obs, _ = env.reset()    # first obs comes from starting distribution
        done = False            # signal from environment that episode is over
        ep_rews = []            # list for rewards accrued throughout ep

        # ===== 2. COLLECT EXPERIENCE with the current policy =====
        while True:

            # save obs
            batch_obs.append(obs.copy())

            # TODO: pick an action from the policy (obs must be a float tensor)
            # TODO: step the env with it -> new obs, reward, terminated, truncated, info; set done
            act, rew = None, None

            # save action, reward
            batch_acts.append(act)
            ep_rews.append(rew)

            if done:
                # ===== 3. WEIGHTS =====
                # TODO: episode return R(tau) and length, append them to batch_rets / batch_lens
                # TODO: give every action of this episode the weight R(tau) in batch_weights

                # reset episode-specific variables
                (obs, _), done, ep_rews = env.reset(), False, []

                # end experience loop if we have enough of it
                if len(batch_obs) > batch_size:
                    break

        # ===== 6. UPDATE: one policy gradient step =====
        # TODO: zero the gradients
        # TODO: batch_loss = compute_loss(...) on the collected batch, as tensors
        #   (obs: float32 via np.array, act: int32, weights: float32)
        # TODO: backward, then optimizer step
        batch_loss = None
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
    train(lr=args.lr)
