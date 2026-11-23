"""MyRL: simple policy gradient on UniTraj data (PointEnv port), now as trajectory PREDICTION.
Solution version. The practice version lives in unitraj/models/myrl/myrl.py.

Rule: the observation may only contain the PAST (history, later the map); the reward may use the FUTURE.
  v1 (steering):   obs = [pos, goal]        goal = logged endpoint -> leaks the future
  v2 (prediction): obs = [pos, history]     goal is only used in reward()
  v3 (continuous): same obs; actions are a Gaussian (dx, dy) instead of 5 grid moves
  v4 (accel):      obs = [pos, vel, history]; the action is an ACCELERATION (ax, ay) in m/s^2,
                   vel = vel + a*dt, pos = pos + vel*dt  -> momentum makes the paths smooth
  v5 (map):        obs += the N lane points nearest to the car's CURRENT position, each (x, y, dir_x, dir_y),
                   relative to the car, recomputed every step (a sensor that moves with the car)

Same idea as practice/simple_pg_nogym.py, with UniTraj data:
  PointEnv.goal  -> the focal agent's logged final position (reward only)
  PointEnv.step  -> pos = pos + move (inside rollout)
  4 grid moves   -> 5 moves in metres (stay, forward, backward, left, right)
  one episode    -> B samples x K rollouts, all at once, as tensors
Lightning does zero_grad / backward / step; you only return the loss.
"""
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.distributions.categorical import Categorical
from torch.distributions.normal import Normal

from unitraj.models.base_model.base_model import BaseModel


def mlp(sizes, activation=nn.Tanh, output_activation=nn.Identity):
    # Build a feedforward neural network. (same as practice)
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)


class MyRL(BaseModel):

    def __init__(self, config):
        """config: configs/config.yaml merged with configs/method/myrl.yaml.
        future_len = frames to predict (60 = 6 s), num_modes = rollouts per sample (K)."""
        super().__init__(config)
        self.future_len = config['future_len']
        self.num_modes = config['num_modes']

        # ===== 0. ACTIONS =====
        # v4: each step the policy outputs an acceleration (ax, ay) in m/s^2, sampled from a Gaussian.
        # The car keeps a velocity; the acceleration changes it, the velocity moves the car.
        self.dt = 0.1  # seconds per frame (UniTraj data is 10 Hz)
        # v5: map sensor. Lane points are ~1 m apart; keep every 5th (~5 m apart) so N points see ~15 m around the car
        self.lane_stride = 5
        self.num_lane_pts = 32
        self.obs_scale = 10.0  # positions are tens of metres; divide obs by this so the tanh MLP isn't saturated

        # ===== 1. POLICY NETWORK =====
        obs_dim = 4 + 2 * config['past_len'] + 4 * self.num_lane_pts  # [x, y, vx, vy] + past xy + N x (x, y, dir_x, dir_y)
        hidden_dim = config['hidden_dim']
        self.mean_net = mlp(sizes=[obs_dim] + [hidden_dim] + [2])  # -> mean of (ax, ay)
        # spread of the Gaussian: one learned number per action dim, the same for every observation.
        # stored as log(std) so std = exp(log_std) is always positive; std 1 m/s^2 to start
        self.log_std = nn.Parameter(torch.zeros(2))

    def get_policy(self, obs):
        # obs (N, obs_dim) -> Normal over (ax, ay): mean from the network, std shared
        return Normal(self.mean_net(obs), self.log_std.exp())

    def rollout(self, inputs):
        """inputs: batch['input_dict'] (agent histories, map, ...), B samples.
        Returns
          traj     (B, K, T, 2)  K predicted futures of the focal agent, xy per frame
          log_prob (B, K)        log-probability of each rollout under the policy (sum over steps)"""
        # ===== 2a. HISTORY: what the agent did in the past (v1 used the goal here: removed, it is the future) =====
        obj = inputs['obj_trajs'][..., :2]                  # (B, A, past_len, 2) every agent's past xy
        B = obj.shape[0]                                    # batch size
        focal = inputs['track_index_to_predict'].long()     # (B,) which of the A agents is the focal agent
        hist = obj[torch.arange(B), focal]                  # (B, past_len, 2) the focal agent's past xy
        hist = hist.flatten(1)                              # (B, past_len * 2)

        # ===== 2b. COLLECT (practice: while loop + env.reset / env.step) =====
        # Every sample gets K rollouts: rows 0..K-1 = sample 0, K..2K-1 = sample 1, ...
        K = self.num_modes
        hist = hist.repeat_interleave(K, dim=0)             # (B*K, past_len * 2)
        pos = torch.zeros(B * K, 2, device=hist.device)     # (B*K, 2) start at the origin (PointEnv.reset)
        # v4: start at the agent's current velocity: features [-4:-2] of the LAST history frame, in m/s
        vel = inputs['obj_trajs'][torch.arange(B), focal, -1, -4:-2]  # (B, 2) e.g. [7.32, 0.01] = 7.3 m/s forward
        vel = vel.repeat_interleave(K, dim=0)               # (B*K, 2)

        # v5: lane points. map_polylines (B, 256 polylines, 20 points, 29 features):
        #   [0:2] x, y   [3:5] direction of the lane at that point (unit vector)   [9:29] one-hot type, 1-3 = lane centre
        mp = inputs['map_polylines'][:, :, ::self.lane_stride]                  # (B, 256, 4, 29) every 5th point
        mp_mask = inputs['map_polylines_mask'][:, :, ::self.lane_stride].bool()  # (B, 256, 4) False = padding
        lane_type = mp[..., 9:29].argmax(-1)                                    # (B, 256, 4) type number
        is_lane = mp_mask & (lane_type >= 1) & (lane_type <= 3)                 # (B, 256, 4)
        lane_xy = mp[..., 0:2].flatten(1, 2)                                    # (B, P, 2), P = 256*4 points
        lane_dir = mp[..., 3:5].flatten(1, 2)                                   # (B, P, 2)
        is_lane = is_lane.flatten(1, 2)                                         # (B, P)
        lane_xy = lane_xy.repeat_interleave(K, dim=0)                           # (B*K, P, 2)
        lane_dir = lane_dir.repeat_interleave(K, dim=0)
        is_lane = is_lane.repeat_interleave(K, dim=0)
        rows = torch.arange(B * K, device=pos.device)[:, None]                  # (B*K, 1) for paired indexing below

        traj, log_prob = [], 0.0
        for t in range(self.future_len):
            # v5: the N lane points nearest to where the car is NOW, relative to it
            rel = lane_xy - pos[:, None]                                         # (B*K, P, 2)
            dist = rel.norm(dim=-1).masked_fill(~is_lane, float('inf'))         # (B*K, P) padding is never nearest
            idx = dist.topk(self.num_lane_pts, dim=-1, largest=False).indices   # (B*K, N) point numbers, nearest first
            near = torch.cat([rel[rows, idx], lane_dir[rows, idx]], dim=-1)     # (B*K, N, 4)
            obs = torch.cat([pos, vel, hist, near.flatten(1)], dim=-1) / self.obs_scale  # (B*K, obs_dim)
            # dist = policy at obs; act = a sample from it          (practice: get_action, but keep it a tensor: no .item())
            dist = self.get_policy(obs)
            act = dist.sample()
            # log_prob = log_prob + log-prob of act                 (running sum over steps)
            log_prob = log_prob + dist.log_prob(act).sum(-1)  # (B*K, 2) -> (B*K,): dx and dy are independent, so add
            # pos = pos + the move for each act                     (PointEnv.step; act holds row numbers of self.moves)
            vel = vel + act * self.dt                         # v4: acceleration changes the velocity
            pos = pos + vel * self.dt                         # ... and the velocity moves the car
            # append pos to traj
            traj.append(pos)
        # traj list of T x (B*K, 2) -> (B, K, T, 2)  (hint: scratch.py Ex15 for joining a list; then split rows B*K into B, K)
        traj = torch.stack(traj, dim=1)
        traj = traj.view(B, K, self.future_len, 2)
        # log_prob (B*K,) -> (B, K)
        log_prob = log_prob.view(B, K)
        return traj, log_prob

    def reward(self, inputs, traj):
        """inputs: batch['input_dict'] (center_gt_trajs = logged future, other agents, map, ...)
        traj (B, K, T, 2) from rollout().
        Returns reward (B, K): one score per rollout."""
        # ===== 3. WEIGHTS (practice: PointEnv reward per step, summed = R(tau)) =====
        # The reward MAY use the future: it only judges rollouts during training, the policy never sees it.
        gt = inputs['center_gt_trajs'][..., :2] # ground truth, xy for each of the next 60 frames
        B = gt.shape[0]
        last = inputs['center_gt_final_valid_idx'].long()
        goal = gt[torch.arange(B), last]
        # distance from every rollout position to its sample's goal -> (B, K, T)
        #       (hint: goal (B, 2) needs size-1 dims added so it lines up with traj (B, K, T, 2), scratch.py Ex14)
        dist_to_goal = (traj - goal[:, None, None]).norm(dim=-1)
        # return R = -(sum over T) -> (B, K)
        R = -dist_to_goal.sum(dim=-1)
        return R

    def forward(self, batch):
        """batch: {'batch_size', 'input_dict', 'batch_sample_count'} from BaseDataset.collate_fn.
        Used by validation_step and predict. Returns (prediction, loss) in UniTraj format:
          predicted_trajectory  (B, K, T, 2)
          predicted_probability (B, K)"""
        traj, log_prob = self.rollout(batch['input_dict'])
        prediction = {'predicted_trajectory': traj,
                      'predicted_probability': torch.softmax(log_prob.detach(), -1)}
        return prediction, torch.zeros(())

    def training_step(self, batch, batch_idx):
        """One RL update: rollout -> reward -> advantage -> policy-gradient loss.
        Lightning then calls zero_grad(), loss.backward() and optimizer.step()."""
        inputs = batch['input_dict']
        traj, log_prob = self.rollout(inputs)
        with torch.no_grad():  # weights carry no gradient
            reward = self.reward(inputs, traj)
            advantage = reward - reward.mean(1, keepdim=True)  # better or worse than the sample's other rollouts
        # ===== 4. LOSS (practice: compute_loss) =====
        loss = -(advantage * log_prob).mean()
        # logging (practice: print loss / return). on_epoch=True: one point per epoch, averaged over its batches
        B = reward.shape[0]
        self.log('train/loss', loss, on_step=False, on_epoch=True, batch_size=B)
        self.log('train/return', reward.mean(), on_step=False, on_epoch=True, prog_bar=True, batch_size=B)  # average over B samples x K rollouts
        return loss

    def validation_step(self, batch, batch_idx):
        """Evaluate the current policy on a batch, without learning (no backward, no optimizer step).
        BaseModel.log_info logs val/minADE6, val/minFDE6, val/miss_rate, val/brier_fde;
        val/return is the same number as train/return, so the two can be compared."""
        prediction, loss = self.forward(batch)
        self.compute_official_evaluation(batch, prediction)
        self.log_info(batch, batch_idx, prediction, status='val')
        reward = self.reward(batch['input_dict'], prediction['predicted_trajectory'])
        self.log('val/return', reward.mean(), on_step=False, on_epoch=True, batch_size=reward.shape[0])
        return loss

    def configure_optimizers(self):
        # ===== 5. OPTIMIZER (practice: Adam) =====
        return optim.Adam(self.parameters(), lr=self.config['learning_rate'])
