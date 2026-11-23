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
        # TODO (v5): two map-sensor settings
        #            self.lane_stride = 5: lane points in the data are ~1 m apart, and there are ~57 of them within
        #              10 m of the car (nuScenes lanes overlap a lot). Keeping every 5th point (~5 m apart) lets a
        #              few points cover more road ahead.
        #            self.num_lane_pts = 32: how many of the nearest (kept) points the policy sees, ~15 m around the car.
        self.lane_stride = 5
        self.num_lane_pts = 32
        # ===== 1. POLICY NETWORK (practice: logits_net) =====
        # TODO (v2): obs_dim = pos (2 numbers) + the focal agent's history (config['past_len'] frames, xy each)
        # TODO (v4): the policy now also sees the car's CURRENT velocity (vx, vy). Without it, it can't know
        #            whether to speed up or slow down. Count those numbers in obs_dim too.
        # TODO (v5): the policy also sees num_lane_pts points, 4 numbers each: (x, y) relative to the car + the lane's
        #            direction there (dir_x, dir_y). Add them to obs_dim (use the setting, not a hard-coded 32).
        obs_dim = 2 + 2 * config['past_len'] + 2 + 4 * self.num_lane_pts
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

        # ===== 2c. MAP (v5): prepare the lane points once; the loop picks the nearest ones every step =====
        # Data: inputs['map_polylines'] is (B, 256 polylines, 20 points, 29 features), already in the focal
        #   agent's frame (car at (0, 0) facing +x), like obj_trajs. One polyline = a ~20 m piece of a lane or line.
        #   features [0:2] = (x, y) of the point
        #            [3:5] = (dir_x, dir_y), the direction the lane runs at that point, a unit vector, e.g. [-0.94, 0.34]
        #            [9:29] = one-hot TYPE: 20 numbers, all 0 except a 1 at the type number.
        #                     Types 1-3 = lane centre lines (what we want); 6-13 = painted lines, 15-16 = road edges, ...
        #   inputs['map_polylines_mask'] is (B, 256, 20): True = real point, False = padding (zeros, not a place on the map)
        #   (sandbox/practice/inspect_inputs.py prints a polyline's points and type)
        # TODO (v5): mp (B, 256, 4, 29) = map_polylines with only every self.lane_stride-th point (along the POINT dim)
        #            mp_mask (B, 256, 4) = the same points of map_polylines_mask, as booleans (.bool())
        #            hint: a slice can take a step, like range(0, 20, 5); leave the other dims whole
        mp = inputs['map_polylines'][:, :, ::self.lane_stride] # ex: [[[1,2,3,4]]] -> [:,:,::2] -> [[[1,3]]]
        mp_mask = inputs['map_polylines_mask'][:, :, ::self.lane_stride].bool()
        # TODO (v5): lane_type (B, 256, 4) = the type NUMBER of each point, from its one-hot features
        #            e.g. one-hot [0, 0, 1, 0, ...] -> 2. hint: which position holds the biggest value?
        lane_type = mp[..., 9:29].argmax(dim=-1)
        # TODO (v5): is_lane (B, 256, 4) = True where the point is real AND its type is 1, 2 or 3
        #            hint: booleans combine with & (and); comparisons like (x >= 1) give booleans
        is_lane = mp_mask & (lane_type >= 1) & (lane_type <= 3)
        # TODO (v5): lane_xy (B, P, 2) and lane_dir (B, P, 2) = the (x, y) and (dir_x, dir_y) features,
        #            with the polyline and point dims merged into one list of P = 256*4 points  (is_lane too: (B, P))
        #            hint: flatten can merge a RANGE of dims, here dims 1 and 2
        lane_xy = mp[..., 0:2].flatten(1, 2)
        lane_dir = mp[..., 3:5].flatten(1, 2)
        is_lane = is_lane.flatten(1, 2)
        # TODO (v5): lane_xy, lane_dir, is_lane -> one copy per rollout, B*K rows, the same way as hist and vel
        lane_xy = lane_xy.repeat_interleave(K, 0)
        lane_dir = lane_dir.repeat_interleave(K, 0)
        is_lane = is_lane.repeat_interleave(K, 0)
        # TODO (v5): rows (B*K, 1) = the row numbers 0..B*K-1 as a column, on pos's device. Used in the loop to pick
        #            a DIFFERENT set of points for every row: the (B*K, 1) column pairs up with a (B*K, N) table of
        #            point numbers, the same paired-indexing idea as obj[torch.arange(B), focal], one dim wider.
        rows = torch.arange(0, B*K, device=pos.device)[:, None]
        traj, log_prob = [], 0.0
        for t in range(self.future_len):
            # TODO (v2): obs (B*K, obs_dim) = [pos, hist] concatenated, divided by self.obs_scale
            # TODO (v4): add vel to the observation (it must match the obs_dim you counted)
            # TODO (v5): the map sensor, every step, because pos changes:
            #   rel (B*K, P, 2) = every lane point's (x, y) MINUS the car's pos  (pos is (B*K, 2): give it a size-1 dim)
            #                     e.g. a point at (12, -3) seen from pos (10, 0) -> (2, -3): 2 m ahead, 3 m right
            #   dist (B*K, P)   = length of each rel vector; padding / non-lane points must never count as "nearest":
            #                     hint: replace their distance with infinity (masked_fill, float('inf')) using is_lane
            #   idx (B*K, N)    = the point NUMBERS (indices into P, not distances) of the N smallest distances
            #                     hint: topk finds the largest k; it has an option for the smallest
            #   near (B*K, N, 4) = rel and lane_dir at those points, side by side (use rows + idx to pick them)
            #   then add near to obs as one flat row per rollout (N*4 numbers), matching obs_dim
            rel = lane_xy - pos[:, None]
            dist = rel.norm(dim=-1).masked_fill(~is_lane, float('inf'))
            idx = dist.topk(self.num_lane_pts, dim=-1, largest=False).indices
            near = torch.cat([rel[rows, idx], lane_dir[rows, idx]], dim=-1)
            obs = torch.cat([pos, hist, vel, near.flatten(1)], dim=-1) / self.obs_scale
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
