"""MyRL: simple policy gradient on UniTraj data (PointEnv port), now as trajectory PREDICTION.
Solution: sandbox/practice/myrl_solution.py

Rule: the observation may only contain the PAST (history, later the map); the reward may use the FUTURE.
  v1 (steering):   obs = [pos, goal]        goal = logged endpoint -> leaks the future
  v2 (prediction): obs = [pos, history]     goal is only used in reward()
  v3 (continuous): same obs; actions are a Gaussian (dx, dy) instead of 5 grid moves
  v4 (accel):      obs = [pos, vel, history]; the action is an ACCELERATION (ax, ay) in m/s^2.
                   The car keeps a velocity: the action changes the velocity, the velocity moves the car.
                   Noise now bends the speed instead of the position -> smooth paths.
  v5 (map):        obs += the N lane points nearest to the car's CURRENT position, relative to it, each with
                   its lane direction. Recomputed every step: a sensor that moves with the car.
  v6 (ADE reward): reward = displacement error at every step vs the logged step, not distance to the endpoint.
  v7 (modes):      obs += one-hot of the rollout number k, so each of the K rollouts can learn its own plan;
                   winner-takes-all advantage: only each sample's best rollout is reinforced (matches minADE6).

Same idea as practice/simple_pg_nogym.py, with UniTraj data:
  PointEnv.goal  -> the focal agent's logged final position (reward only)
  PointEnv.step  -> pos = pos + move (inside rollout)
  4 grid moves   -> v2: 5 moves in metres; v3: any (dx, dy) in metres, from a Normal (exercise 4)
  one episode    -> B samples x K rollouts, all at once, as tensors
Lightning does zero_grad / backward / step; you only return the loss.
"""
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.distributions.categorical import Categorical
from torch.distributions.normal import Normal  # v3: Gaussian, same .sample() / .log_prob() as Categorical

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
        self.obs_scale = 10.0  # positions are tens of metres; divide obs by this so the tanh MLP isn't saturated
        self.dt = .1
        self.lane_stride = 5
        self.num_lane_pts = 32
        obs_dim = 2 + 2 * config['past_len'] + 2 + 4 * self.num_lane_pts + self.num_modes  # v7: + one-hot rollout number
        hidden_dim = config['hidden_dim']
        self.mean_net = mlp(sizes=[obs_dim]+[hidden_dim]+[2])
        self.log_std = nn.Parameter(torch.zeros(2))

    def get_policy(self, obs):
        mean = self.mean_net(obs)      # v2
        std = self.log_std.exp()
        return Normal(mean, std)

    def rollout(self, inputs):
        """inputs: batch['input_dict'] (agent histories, map, ...), B samples.
        Returns
          traj     (B, K, T, 2)  K predicted futures of the focal agent, xy per frame
          log_prob (B, K)        log-probability of each rollout under the policy (sum over steps)"""
        obj = inputs['obj_trajs'][..., :2]                  # (B, A, past_len, 2) every agent's past xy
        B = obj.shape[0]                                    # batch size
        focal = inputs['track_index_to_predict'].long()     # (B,) which of the A agents is the focal agent
        hist = obj[torch.arange(B), focal]
        hist = hist.flatten(-2)
        K = self.num_modes
        hist = hist.repeat_interleave(K, 0)
        pos = torch.zeros(B*K, 2, device = hist.device)
        vel = inputs['obj_trajs'][torch.arange(B), focal, -1, -4:-2]
        vel = vel.repeat_interleave(K, 0)

        mp = inputs['map_polylines'][:, :, ::self.lane_stride] # ex: [[[1,2,3,4]]] -> [:,:,::2] -> [[[1,3]]]
        mp_mask = inputs['map_polylines_mask'][:, :, ::self.lane_stride].bool()
        lane_type = mp[..., 9:29].argmax(dim=-1)
        is_lane = mp_mask & (lane_type >= 1) & (lane_type <= 3)
        lane_xy = mp[..., 0:2].flatten(1, 2)
        lane_dir = mp[..., 3:5].flatten(1, 2)
        is_lane = is_lane.flatten(1, 2)
        lane_xy = lane_xy.repeat_interleave(K, 0)
        lane_dir = lane_dir.repeat_interleave(K, 0)
        is_lane = is_lane.repeat_interleave(K, 0)
        rows = torch.arange(0, B*K, device=pos.device)[:, None]
        mode = torch.eye(K, device=pos.device).repeat(B, 1)  # v7: (B*K, K) one-hot rollout number k per row
        traj, log_prob = [], 0.0
        for t in range(self.future_len):
            rel = lane_xy - pos[:, None]
            dist = rel.norm(dim=-1).masked_fill(~is_lane, float('inf'))
            idx = dist.topk(self.num_lane_pts, dim=-1, largest=False).indices
            near = torch.cat([rel[rows, idx], lane_dir[rows, idx]], dim=-1)
            obs = torch.cat([pos, hist, vel, near.flatten(1)], dim=-1) / self.obs_scale
            obs = torch.cat([obs, mode], dim=-1)  # v7: after the scaling, so the one-hot stays 0/1
            dist = self.get_policy(obs)
            act = dist.sample()
            log_prob = log_prob + dist.log_prob(act).sum(dim=-1)
            vel = vel + act * self.dt
            pos = pos + vel * self.dt
            traj.append(pos)
        traj = torch.stack(traj, dim=1)
        traj = traj.view(B, K, self.future_len, 2)
        log_prob = log_prob.view(B, K)
        return traj, log_prob

    def reward(self, inputs, traj):
        """inputs: batch['input_dict'] (center_gt_trajs = logged future, other agents, map, ...)
        traj (B, K, T, 2) from rollout().
        Returns reward (B, K): one score per rollout."""
        gt = inputs['center_gt_trajs'][..., :2] # ground truth, xy for each of the next 60 frames
        B = gt.shape[0]
        err = (traj - gt[:, None]).norm(dim=-1)
        R = -err.sum(dim=-1)
        masks = inputs['center_gt_trajs_mask']
        R = -(err * masks[:, None]).sum(dim=-1) # mask.shape = (B, T), mask[:, None].shape = (B, 1, T)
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
            is_best = nn.functional.one_hot(reward.argmax(1), self.num_modes).to(advantage.dtype)  # v7: (B, K), 1 = sample's best rollout
            advantage = advantage * is_best  # v7: winner-takes-all, only the best rollout is reinforced
        loss = -(advantage * log_prob).mean()
        B = reward.shape[0]
        self.log('train/loss', loss, on_step=False, on_epoch=True, batch_size=B)
        self.log('train/return', reward.mean(), on_step=False, on_epoch=True, prog_bar=True, batch_size=B)  # average over B samples x K rollouts
        self.log('train/best_return', reward.max(1).values.mean(), on_step=False, on_epoch=True, batch_size=B)  # v7: what winner-takes-all optimizes
        std = self.log_std.exp()  # v7: the policy's noise; if it collapses toward 0 the K rollouts lose their spread
        self.log('train/std_x', std[0], on_step=False, on_epoch=True, batch_size=B)
        self.log('train/std_y', std[1], on_step=False, on_epoch=True, batch_size=B)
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
