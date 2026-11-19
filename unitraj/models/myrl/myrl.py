"""MyRL: simple policy gradient on UniTraj data (PointEnv port), now as trajectory PREDICTION.
Solution: sandbox/practice/myrl_solution.py

Rule: the observation may only contain the PAST (history, later the map); the reward may use the FUTURE.
  v1 (steering):   obs = [pos, goal]        goal = logged endpoint -> leaks the future
  v2 (prediction): obs = [pos, history]     goal is only used in reward()
  v3 (continuous): same obs; actions are a Gaussian (dx, dy) instead of 5 grid moves
  v4 (accel):      obs = [pos, vel, history]; the action is an ACCELERATION (ax, ay) in m/s^2.
                   The car keeps a velocity: the action changes the velocity, the velocity moves the car.
                   Noise now bends the speed instead of the position -> smooth paths.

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

        # ===== 0. ACTIONS (practice: PointEnv.moves) =====
        # 5 moves in metres per 0.1 s frame: stay, forward, backward, left, right
        # (focal-agent frame: the car starts at (0, 0) facing +x). 1.0 m/frame = 10 m/s.
        # register_buffer: a tensor that moves to the GPU with the model but is not trained
        # TODO (v3): delete self.moves: actions no longer come from a table
        self.obs_scale = 10.0  # positions are tens of metres; divide obs by this so the tanh MLP isn't saturated
        # TODO (v4): self.dt = the time between two frames, in seconds. The data is recorded at 10 frames per second.
        #            (needed to turn m/s^2 into m/s, and m/s into metres, per frame)
        self.dt = .1
        # ===== 1. POLICY NETWORK (practice: logits_net) =====
        # TODO (v2): obs_dim = pos (2 numbers) + the focal agent's history (config['past_len'] frames, xy each)
        # TODO (v4): the policy now also sees the car's CURRENT velocity (vx, vy). Without it, it can't know
        #            whether to speed up or slow down. Count those numbers in obs_dim too.
        obs_dim = 2 + 2 * config['past_len'] + 2
        hidden_dim = config['hidden_dim']
        # TODO (v3): replace logits_net with self.mean_net = mlp(...): same input, but the output is the MEAN of
        #            (dx, dy) in metres per frame -> 2 numbers (not one per move; num_actions is no longer used)
        self.mean_net = mlp(sizes=[obs_dim]+[hidden_dim]+[2])
        # TODO (v3): self.log_std = a TRAINABLE tensor of 2 numbers (one for dx, one for dy), starting at -0.7
        #            -0.7 = log(0.5): the policy starts out spreading its samples about 0.5 m around the mean.
        #            Stored as a log so std = exp(log_std) is always positive.
        #            hint: a plain tensor is a constant; wrapping it in nn.Parameter(...) makes the optimizer update it
        # TODO (v4): the action is now an acceleration, so the std is in m/s^2, not metres. Start it at 1 m/s^2
        #            (gentle braking is about -2 m/s^2). Which log_std gives std = 1?
        #            mean_net's output is now (ax, ay): same size, nothing to change there.
        self.log_std = nn.Parameter(torch.zeros(2))

    def get_policy(self, obs):
        # ===== 1. (practice: get_policy) =====
        # TODO (v3): obs (N, obs_dim) -> a Normal (Gaussian) over (dx, dy):
        #            mean = self.mean_net(obs), shape (N, 2); std = exp of self.log_std, shape (2,), shared by every row
        mean = self.mean_net(obs)      # v2
        std = self.log_std.exp()
        return Normal(mean, std)

    def rollout(self, inputs):
        """inputs: batch['input_dict'] (agent histories, map, ...), B samples.
        Returns
          traj     (B, K, T, 2)  K predicted futures of the focal agent, xy per frame
          log_prob (B, K)        log-probability of each rollout under the policy (sum over steps)"""
        # ===== 2a. HISTORY: what the agent did in the past (v1 used the goal here: removed, it is the future) =====
        obj = inputs['obj_trajs'][..., :2]                  # (B, A, past_len, 2) every agent's past xy
        B = obj.shape[0]                                    # batch size
        focal = inputs['track_index_to_predict'].long()     # (B,) which of the A agents is the focal agent
        # TODO (v2): hist (B, past_len, 2) = the focal agent's past xy, per sample  (same trick as v1's goal line)
        hist = obj[torch.arange(B), focal]
        # TODO (v2): hist -> (B, past_len * 2): one flat row of numbers per sample  (merge the last two dims)
        hist = hist.flatten(-2)
        # ===== 2b. COLLECT (practice: while loop + env.reset / env.step) =====
        # Every sample gets K rollouts: rows 0..K-1 = sample 0, K..2K-1 = sample 1, ...
        K = self.num_modes
        # TODO (v2): hist -> (B*K, past_len * 2), copies of the same sample next to each other  (as v1 did for goal)
        hist = hist.repeat_interleave(K, 0)
        # TODO (v2): pos (B*K, 2) = zeros, the start. v1 copied goal's shape; goal is gone, so give the shape
        #            directly and put it on hist's device
        pos = torch.zeros(B*K, 2, device = hist.device)
        # TODO (v4): vel (B, 2) = the focal agent's velocity at the LAST history frame ("now"), in m/s.
        #            Data: inputs['obj_trajs'] is (B, A, past_len, 39), like obj above but with all 39 features.
        #            Features [-4:-2] are (vx, vy). Frame -1 is the most recent one.
        #            e.g. sample 0: [7.32, 0.01] = 7.3 m/s forward (+x), barely sideways.
        #            You need to pick: per sample, its focal agent (same trick as hist), then the last frame, then those 2 features.
        #            (check: these values equal the logged future's first velocity, center_gt_trajs[:, 0, 2:4])
        vel = inputs['obj_trajs'][torch.arange(B), focal, -1, -4:-2]
        # TODO (v4): vel -> (B*K, 2), the same way hist and pos line up with the K rollouts
        vel = vel.repeat_interleave(K, 0)
        traj, log_prob = [], 0.0
        for t in range(self.future_len):
            # TODO (v2): obs (B*K, obs_dim) = [pos, hist] concatenated, divided by self.obs_scale
            # TODO (v4): add vel to the observation (it must match the obs_dim you counted)
            obs = torch.cat([pos, hist, vel], dim=-1) / self.obs_scale
            # TODO: dist = policy at obs; act = a sample from it          (practice: get_action, but keep it a tensor: no .item())
            dist = self.get_policy(obs)
            act = dist.sample()
            # TODO: log_prob = log_prob + log-prob of act                 (running sum over steps)
            # TODO (v3): with a Normal, act is (B*K, 2), e.g. [[0.91, -0.03], ...] = 0.91 m forward, 3 cm right,
            #            and dist.log_prob(act) is ALSO (B*K, 2): [log p(dx), log p(dy)], one per dimension.
            #            p(pair) = p(dx) * p(dy) (independent), so in logs: add the two columns -> (B*K,)
            log_prob = log_prob + dist.log_prob(act).sum(dim=-1)
            
            # TODO: pos = pos + the move for each act                     (PointEnv.step; act holds row numbers of self.moves)
            # TODO (v3): act is now the displacement itself, (B*K, 2), not a row number: no table lookup
            # TODO (v4): act is now an ACCELERATION (B*K, 2) in m/s^2, e.g. [[-1.5, 0.2], ...] = braking, drifting left.
            #            Replace the line below with two physics updates, one per frame of length self.dt:
            #              1. the acceleration changes the velocity   (m/s^2 x s = m/s)
            #              2. the velocity changes the position       (m/s x s = m)
            #            Order matters a little: update vel first, so this frame's action already moves the car.
            #            Use x = x + ..., not +=  (same aliasing problem as before: traj stores pos)
            #            Sanity check: act = 0 everywhere -> the car keeps its starting velocity, a straight line.
            vel = vel + act * self.dt
            pos = pos + vel * self.dt
            # TODO: append pos to traj
            traj.append(pos)
        # TODO: traj list of T x (B*K, 2) -> (B, K, T, 2)  (hint: scratch.py Ex15 for joining a list; then split rows B*K into B, K)
        traj = torch.stack(traj, dim=1)
        traj = traj.view(B, K, self.future_len, 2)
        # TODO: log_prob (B*K,) -> (B, K)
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
        # TODO: distance from every rollout position to its sample's goal -> (B, K, T)
        #       (hint: goal (B, 2) needs size-1 dims added so it lines up with traj (B, K, T, 2), scratch.py Ex14)
        dist_to_goal = (traj - goal[:, None, None]).norm(dim=-1)
        # TODO: return R = -(sum over T) -> (B, K)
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
