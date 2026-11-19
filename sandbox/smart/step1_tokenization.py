"""
/Users/angelaliu/Downloads/UniTraj/unitraj/models/smart/smart_utils.py

Agent Motion:
Road:
"""
import contextlib
import io
import math
import os
import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import interp1d
from scipy.spatial.distance import euclidean

# ---- 1. t=0 state ----
def initial_state(pos, heading):
    """Start from the agent's true position and heading at frame 0.
    smart_utils.py:644-645
    """
    prev_heading = heading[:, 0]
    prev_pos = pos[:, 0]
    return prev_pos, prev_heading


# ---- 2. next token from the previous state ----
def next_token(agent_token_world, cur_pos, cur_heading, width, length):
    """Pick the token whose box lands closest to the agent's true box at this frame.
    smart_utils.py:670-672
    """
    cur_contour = cal_polygon_contour(cur_pos[:, 0], cur_pos[:, 1], cur_heading, width, length)
    # average corner-to-corner distance between prediction to where the agent actually ended up
    dist = np.sqrt(np.sum((cur_contour[:, None, ...] - agent_token_world) ** 2, axis=-1)).mean(axis=2)
    # index of token whose predicted box is closest to correct
    agent_token_index = np.argmin(dist, axis=-1)
    return agent_token_index, dist

# smart_utils.py:318-338: the 4 box corners (left-front, right-front, right-back, left-back)
def cal_polygon_contour(x, y, theta, width, length):
    left_front_x = x + 0.5 * length * np.cos(theta) - 0.5 * width * np.sin(theta)
    left_front_y = y + 0.5 * length * np.sin(theta) + 0.5 * width * np.cos(theta)
    left_front = np.column_stack((left_front_x, left_front_y))

    right_front_x = x + 0.5 * length * np.cos(theta) + 0.5 * width * np.sin(theta)
    right_front_y = y + 0.5 * length * np.sin(theta) - 0.5 * width * np.cos(theta)
    right_front = np.column_stack((right_front_x, right_front_y))

    right_back_x = x - 0.5 * length * np.cos(theta) + 0.5 * width * np.sin(theta)
    right_back_y = y - 0.5 * length * np.sin(theta) - 0.5 * width * np.cos(theta)
    right_back = np.column_stack((right_back_x, right_back_y))

    left_back_x = x - 0.5 * length * np.cos(theta) - 0.5 * width * np.sin(theta)
    left_back_y = y - 0.5 * length * np.sin(theta) + 0.5 * width * np.cos(theta)
    left_back = np.column_stack((left_back_x, left_back_y))

    polygon_contour = np.concatenate(
        (left_front[:, None, :], right_front[:, None, :], right_back[:, None, :], left_back[:, None, :]), axis=1)

    return polygon_contour # box outline


# ---- 3. noise token ----
def apply_noise(self, agent_token_index, prev_token_idx, dist):
    """Instead of the closest token, pick uniformly among the 5 closest (data augmentation).
    Skipped for the first token and when self.noise is False (the default).
    smart_utils.py:673-678
    """
    if prev_token_idx is not None and self.noise:
        same_idx = prev_token_idx == agent_token_index # dead code
        same_idx[:] = True # overrides previous line, all entries set to True
        topk_indices = np.argsort(dist, axis=-1)[:, :5] # 5 closest tokens per car
        sample_topk = np.random.choice(range(0, topk_indices.shape[1]), topk_indices.shape[0]) # pick a random rank for each car
        agent_token_index[same_idx] = topk_indices[np.arange(topk_indices.shape[0]), sample_topk][same_idx] # look up each token index, [same_idx] is redundant
    return agent_token_index


# ---- 4. repeat ----
def match_token(self, pos, valid_mask, heading, category, agent_category, extra_mask):
    """Same inputs and outputs as TokenProcessor.match_token in smart_utils.py, split into steps.
    smart_utils.py:620-720
    """
    agent_token_src = self.trajectory_token[category] # main token vocabulary for category (veh, ped, cyc)
    token_last = self.token_last[category] # token voculary for last frame of 5-frame window
    width, length = agent_size(self.shift, category) # get box size given category

    prev_pos, prev_heading = initial_state(pos, heading)  # t=0 state
    agent_num, num_step, feat_dim = pos.shape
    token_num, token_contour_dim, feat_dim = agent_token_src.shape
    agent_token_src = np.repeat(agent_token_src.reshape(1, token_num * token_contour_dim, feat_dim), agent_num, axis=0)
    token_last = np.repeat(token_last.reshape(1, token_num * token_contour_dim, feat_dim), extra_mask.sum(), axis=0)
    token_index_list = []
    token_contour_list = []
    prev_token_idx = None

    for i in range(self.shift, pos.shape[1], self.shift):  # repeat every 5 frames (0.5 s) until scenario ends
        # get current state for all agents
        cur_heading = heading[:, i]
        cur_pos = pos[:, i]
        # get next token from the previous state
        agent_token_world = place_tokens(agent_token_src, prev_heading, prev_pos,
                                         agent_num, token_num, token_contour_dim, feat_dim)
        agent_token_index, dist = next_token(agent_token_world, cur_pos, cur_heading, width, length)
        # apply noise to token
        agent_token_index = apply_noise(self, agent_token_index, prev_token_idx, dist)
        token_contour_select = agent_token_world[np.arange(agent_num), agent_token_index]
        # get heading and position where token ended
        diff_xy = token_contour_select[:, 0, :] - token_contour_select[:, 3, :]  # left-back -> left-front corner: the box's facing direction
        prev_heading = heading[:, i].copy()  # default: true heading
        prev_heading[valid_mask[:, i - self.shift]] = np.arctan2(diff_xy[:, 1], diff_xy[:, 0])[valid_mask[:, i - self.shift]]
        prev_pos = pos[:, i].copy()  # default: true position
        prev_pos[valid_mask[:, i - self.shift]] = token_contour_select.mean(axis=1)[valid_mask[:, i - self.shift]]
        prev_token_idx = agent_token_index  # lets apply_noise run from the 2nd step on
        # save the result
        token_index_list.append(agent_token_index[:, None])  # (agents, 1) token IDs for this step
        token_contour_list.append(token_contour_select[:, None, ...])  # (agents, 1, 4, 2) chosen boxes for this step

    token_index = np.concatenate(token_index_list, axis=1)
    token_contour = np.concatenate(token_contour_list, axis=1)

    # redoes matching for agents over the single frame 9 -> 10 available for evaluation
    if not self.training:
        # get state
        theta = heading[extra_mask, self.current_step - 1]
        prev_pos = pos[extra_mask, self.current_step - 1]
        cur_pos = pos[extra_mask, self.current_step]
        cur_heading = heading[extra_mask, self.current_step]
        # place the tokens
        agent_token_world = place_tokens(token_last, theta, prev_pos,
                                         extra_mask.sum(), token_num, token_contour_dim, feat_dim)
        # pick the closest token
        agent_token_index, dist = next_token(agent_token_world, cur_pos, cur_heading, width, length)
        token_contour_select = agent_token_world[np.arange(extra_mask.sum()), agent_token_index]
        # overwrite column 1
        token_index[extra_mask, 1] = agent_token_index
        token_contour[extra_mask, 1] = token_contour_select

    return token_index, token_contour.astype(np.float32)

def agent_size(shift, category):
    """Box size (m) used when comparing boxes. smart_utils.py:623-640"""
    if shift <= 2: # shift is always set to 5, dead branch
        if category == 'veh':
            width = 1.0
            length = 2.4
        elif category == 'cyc':
            width = 0.5
            length = 1.5
        else:
            width = 0.5
            length = 0.5
    else:
        if category == 'veh':
            width = 2.0
            length = 4.8
        elif category == 'cyc':
            width = 1.0
            length = 2.0
        else:
            width = 1.0
            length = 1.0
    return width, length

def place_tokens(agent_token_src, prev_heading, prev_pos, agent_num, token_num, token_contour_dim, feat_dim):
    """Move every token into the world, starting from each agent's previous state.

    agent_token_src: (agents, num_tokens * 4, 2) each token's box after 0.5 s, in a frame where
    the agent starts at (0, 0) facing +x. Returns (agents, num_tokens, 4, 2) world coordinates.
    smart_utils.py:655, 658-668
    """
    theta = prev_heading
    cos, sin = np.cos(theta), np.sin(theta)
    rot_mat = np.zeros((agent_num, 2, 2)) # builds the rotation matrix
    rot_mat[:, 0, 0] = cos
    rot_mat[:, 0, 1] = sin
    rot_mat[:, 1, 0] = -sin
    rot_mat[:, 1, 1] = cos
    agent_token_world = np.matmul(agent_token_src, rot_mat).reshape(agent_num,
                                                                    token_num,
                                                                    token_contour_dim,
                                                                    feat_dim)
    agent_token_world += prev_pos[:, None, None, :]
    return agent_token_world

def tokenize_agent(self, data):
    if data['agent']["velocity"].shape[1] == 90:
        print(data['scenario_id'], data['agent']["velocity"].shape)
    interplote_mask = (data['agent']['valid_mask'][:, self.current_step] == False) * (
            data['agent']['position'][:, self.current_step, 0] != 0)
    if data['agent']["velocity"].shape[-1] == 2:
        data['agent']["velocity"] = torch.cat([data['agent']["velocity"],
                                                torch.zeros(data['agent']["velocity"].shape[0],
                                                            data['agent']["velocity"].shape[1], 1)], dim=-1)
    vel = data['agent']["velocity"][interplote_mask, self.current_step]
    data['agent']['position'][interplote_mask, self.current_step - 1, :3] = data['agent']['position'][
                                                                            interplote_mask, self.current_step,
                                                                            :3] - vel * 0.1
    data['agent']['valid_mask'][interplote_mask, self.current_step - 1:self.current_step + 1] = True
    data['agent']['heading'][interplote_mask, self.current_step - 1] = data['agent']['heading'][
        interplote_mask, self.current_step]
    data['agent']["velocity"][interplote_mask, self.current_step - 1] = data['agent']["velocity"][
        interplote_mask, self.current_step]

    data['agent']['type'] = data['agent']['type'].astype(np.uint8)

    self.clean_heading(data)
    matching_extra_mask = (data['agent']['valid_mask'][:, self.current_step] == True) * (
            data['agent']['valid_mask'][:, self.current_step - 5] == False)

    interplote_mask_first = (data['agent']['valid_mask'][:, 0] == False) * (data['agent']['position'][:, 0, 0] != 0)
    data['agent']['valid_mask'][interplote_mask_first, 0] = True

    agent_pos = data['agent']['position'][:, :, :2]
    valid_mask = data['agent']['valid_mask']

    valid_mask_shift = sliding_window_view(valid_mask, window_shape=self.shift + 1, axis=1)[:, ::self.shift, :]
    token_valid_mask = valid_mask_shift[:, :, 0] * valid_mask_shift[:, :, -1]
    agent_type = data['agent']['type']
    agent_category = data['agent']['category']
    agent_heading = data['agent']['heading']
    vehicle_mask = agent_type == 0
    cyclist_mask = agent_type == 2
    ped_mask = agent_type == 1

    veh_pos = agent_pos[vehicle_mask, :, :]
    veh_valid_mask = valid_mask[vehicle_mask, :]
    cyc_pos = agent_pos[cyclist_mask, :, :]
    cyc_valid_mask = valid_mask[cyclist_mask, :]
    ped_pos = agent_pos[ped_mask, :, :]
    ped_valid_mask = valid_mask[ped_mask, :]

    veh_token_index, veh_token_contour = self.match_token(veh_pos, veh_valid_mask, agent_heading[vehicle_mask],
                                                            'veh', agent_category[vehicle_mask],
                                                            matching_extra_mask[vehicle_mask])
    ped_token_index, ped_token_contour = self.match_token(ped_pos, ped_valid_mask, agent_heading[ped_mask], 'ped',
                                                            agent_category[ped_mask], matching_extra_mask[ped_mask])
    cyc_token_index, cyc_token_contour = self.match_token(cyc_pos, cyc_valid_mask, agent_heading[cyclist_mask],
                                                            'cyc', agent_category[cyclist_mask],
                                                            matching_extra_mask[cyclist_mask])

    token_index = np.zeros((agent_pos.shape[0], veh_token_index.shape[1]), dtype=np.int64)
    token_index[vehicle_mask] = veh_token_index
    token_index[ped_mask] = ped_token_index
    token_index[cyclist_mask] = cyc_token_index

    token_contour = np.zeros((agent_pos.shape[0], veh_token_contour.shape[1],
                            veh_token_contour.shape[2], veh_token_contour.shape[3]), dtype=np.float32)
    token_contour[vehicle_mask] = veh_token_contour
    token_contour[ped_mask] = ped_token_contour
    token_contour[cyclist_mask] = cyc_token_contour

    trajectory_token_veh = self.trajectory_token['veh'].astype(np.float32).copy()
    trajectory_token_ped = self.trajectory_token['ped'].astype(np.float32).copy()
    trajectory_token_cyc = self.trajectory_token['cyc'].astype(np.float32).copy()

    agent_token_traj = np.zeros((agent_pos.shape[0], trajectory_token_veh.shape[0], 4, 2))
    agent_token_traj[vehicle_mask] = trajectory_token_veh
    agent_token_traj[ped_mask] = trajectory_token_ped
    agent_token_traj[cyclist_mask] = trajectory_token_cyc

    if not self.training:
        token_valid_mask[matching_extra_mask, 1] = True

    data['agent']['token_idx'] = token_index
    data['agent']['token_contour'] = token_contour
    token_pos = token_contour.mean(axis=2)
    data['agent']['token_pos'] = token_pos
    diff_xy = token_contour[:, :, 0, :] - token_contour[:, :, 3, :]
    data['agent']['token_heading'] = np.arctan2(diff_xy[:, :, 1], diff_xy[:, :, 0])
    data['agent']['agent_valid_mask'] = token_valid_mask

    zero_padding = np.zeros((data['agent']['num_nodes'], 1, 2))
    velocity_diff = (token_pos[:, 1:] - token_pos[:, :-1]) / (0.1 * self.shift)
    vel = np.concatenate([zero_padding, velocity_diff], axis=1)
    vel_valid_mask = np.concatenate([
        np.zeros((token_valid_mask.shape[0], 1), dtype=bool),
        (token_valid_mask[:, 1:] * np.roll(token_valid_mask, shift=1, axis=1)[:, 1:])
    ], axis=1)
    vel[~vel_valid_mask] = 0
    vel[data['agent']['valid_mask'][:, self.current_step], 1] = data['agent']['velocity'][
                                                                data['agent']['valid_mask'][:, self.current_step],
                                                                self.current_step, :2]

    data['agent']['token_velocity'] = vel

    return data

# ---- map tokenization ----
# pulled from unitraj/models/smart/smart_utils.py:56-59 (wrap_angle)
def wrap_angle(
    angle: torch.Tensor, min_val: float = -math.pi, max_val: float = math.pi
) -> torch.Tensor:
    return min_val + (angle + max_val) % (max_val - min_val)

# pulled from unitraj/models/smart/smart_utils.py:340-421 (interplating_polyline)
# turns one map line into a stack of 5 m pieces, each with 3 points
# polylines: x,y coordinates of map waypoints (reminder polylines are simply connected line segments that may or may not close)
def interplating_polyline(polylines, heading, distance=0.5, split_distace=5):
    # Calculate the cumulative distance along the path, up-sample the polyline to 0.5 meter
    dist_along_path_list = [[0]] # groups distances that are close and similar headings
    polylines_list = [[polylines[0]]] # groups points that are close and similar headings
    for i in range(1, polylines.shape[0]):
        euclidean_dist = euclidean(polylines[i, :2], polylines[i - 1, :2]) # dist btwn 2 points
        # how much line turns at this point
        heading_diff = min(abs(max(heading[i], heading[i - 1]) - min(heading[i], heading[i - 1])),
                           abs(max(heading[i], heading[i - 1]) - min(heading[i], heading[i - 1]) + math.pi))
        if heading_diff > math.pi / 4 and euclidean_dist > 3: # redundant
            dist_along_path_list.append([0])
            polylines_list.append([polylines[i]])
        elif heading_diff > math.pi / 8 and euclidean_dist > 3: # redundant
            dist_along_path_list.append([0])
            polylines_list.append([polylines[i]])
        elif heading_diff > 0.1 and euclidean_dist > 3:
            dist_along_path_list.append([0]) # start a new run
            polylines_list.append([polylines[i]])
        elif euclidean_dist > 10:
            dist_along_path_list.append([0]) # start a new run, probably a gap
            polylines_list.append([polylines[i]])
        else: # euclidean_dist <= 3 or euclidean_dist <= 10 and heading_diff <= 0.1: continue the current run
            dist_along_path_list[-1].append(dist_along_path_list[-1][-1] + euclidean_dist) # extend the current run
            polylines_list[-1].append(polylines[i])
    # plt.plot(polylines[:, 0], polylines[:, 1])
    # plt.savefig('tmp.jpg')
    new_x_list = [] # unused
    new_y_list = [] # unused
    multi_polylines_list = []
    for idx in range(len(dist_along_path_list)):
        if len(dist_along_path_list[idx]) < 2: # ignore single point runs
            continue
        dist_along_path = np.array(dist_along_path_list[idx])
        polylines_cur = np.array(polylines_list[idx])
        # Create interpolation functions for x and y coordinates
        fx = interp1d(dist_along_path, polylines_cur[:, 0])
        fy = interp1d(dist_along_path, polylines_cur[:, 1])
        # fyaw = interp1d(dist_along_path, heading)

        # Create an array of distances at which to interpolate, unused!
        new_dist_along_path = np.arange(0, dist_along_path[-1], distance)
        new_dist_along_path = np.concatenate([new_dist_along_path, dist_along_path[[-1]]])
        # Use the interpolation functions to generate new x and y coordinates
        new_x = fx(new_dist_along_path)
        new_y = fy(new_dist_along_path)
        # new_yaw = fyaw(new_dist_along_path)
        new_x_list.append(new_x)
        new_y_list.append(new_y)

        # Combine the new x and y coordinates into a single array
        # preparing for the cuts
        new_polylines = np.vstack((new_x, new_y)).T
        polyline_size = int(split_distace / distance)
        if new_polylines.shape[0] >= (polyline_size + 1):
            padding_size = (new_polylines.shape[0] - (polyline_size + 1)) % polyline_size
            final_index = (new_polylines.shape[0] - (polyline_size + 1)) // polyline_size + 1
        else:
            padding_size = new_polylines.shape[0]
            final_index = 0
        multi_polylines = None
        new_polylines = torch.from_numpy(new_polylines)
        new_heading = torch.atan2(new_polylines[1:, 1] - new_polylines[:-1, 1], # heading of each point
                                  new_polylines[1:, 0] - new_polylines[:-1, 0])
        new_heading = torch.cat([new_heading, new_heading[-1:]], -1)[..., None]
        new_polylines = torch.cat([new_polylines, new_heading], -1)
        # creates a cut
        if new_polylines.shape[0] >= (polyline_size + 1):
            multi_polylines = new_polylines.unfold(dimension=0, size=polyline_size + 1, step=polyline_size) # sliding windows
            multi_polylines = multi_polylines.transpose(1, 2)
            multi_polylines = multi_polylines[:, ::5, :]
        if padding_size >= 3:
            last_polyline = new_polylines[final_index * polyline_size:]
            last_polyline = last_polyline[torch.linspace(0, last_polyline.shape[0] - 1, steps=3).long()]
            if multi_polylines is not None:
                multi_polylines = torch.cat([multi_polylines, last_polyline.unsqueeze(0)], dim=0)
            else:
                multi_polylines = last_polyline.unsqueeze(0)
        if multi_polylines is None:
            continue
        multi_polylines_list.append(multi_polylines)
    # list -> Tensor
    if len(multi_polylines_list) > 0:
        multi_polylines_list = torch.cat(multi_polylines_list, dim=0)
    else:
        multi_polylines_list = None
    return multi_polylines_list

# pulled from unitraj/models/smart/smart_utils.py:723-788 (TokenProcessor.tokenize_map)
def tokenize_map(self, data):
    # initialize all variables
    data['map_polygon']['type'] = data['map_polygon']['type'].astype(np.uint8) # polygon type per polygon (types.py: smart_polygon_type)
    data['map_point']['type'] = data['map_point']['type'].astype(np.uint8) # point type per point (types.py: polyline_type)
    pt2pl = data[('map_point', 'to', 'map_polygon')]['edge_index'] # which polygon each point belongs to
    pt_type = data['map_point']['type'].astype(np.uint8)
    pt_side = np.zeros_like(pt_type) # unused
    pt_pos = data['map_point']['position'][:, :2] # (x,y) of each point
    data['map_point']['orientation'] = wrap_angle(data['map_point']['orientation']) # direction the polyline runs at that point
    pt_heading = data['map_point']['orientation']
    split_polyline_type = []
    split_polyline_pos = []
    split_polyline_theta = []
    split_polyline_side = []
    pl_idx_list = []
    split_polygon_type = []
    # data['map_point']['type'].unique()

    for i in sorted(np.unique(pt2pl[1])): # iterate over all polygons
        index = pt2pl[0, pt2pl[1] == i] # all point indices beloing to polygon i
        polygon_type = data['map_polygon']["type"][i]
        cur_side = pt_side[index]
        cur_type = pt_type[index]
        cur_pos = pt_pos[index]
        cur_heading = pt_heading[index]

        for side_val in np.unique(cur_side): # only runs once
            for type_val in np.unique(cur_type):
                if type_val == 13: # skip lane markings that are LINE_PASSING_DOUBLE_YELLOW, may be numbering mismatch
                    continue
                indices = np.where((cur_side == side_val) & (cur_type == type_val))[0] # positons of the points that belong to this group (0 1 ... n)
                if len(indices) <= 2: # skip short polylines
                    continue
                # split the polyline into 5 m pieces, each with 3 points
                split_polyline = interplating_polyline(cur_pos[indices], cur_heading[indices])
                if split_polyline is None:
                    continue
                # gives each new piece its lables and stores them
                new_cur_type = cur_type[indices][0]
                new_cur_side = cur_side[indices][0]
                map_polygon_type = polygon_type.repeat(split_polyline.shape[0])
                new_cur_type = new_cur_type.repeat(split_polyline.shape[0])
                new_cur_side = new_cur_side.repeat(split_polyline.shape[0])
                cur_pl_idx = np.array([i])
                new_cur_pl_idx = cur_pl_idx.repeat(split_polyline.shape[0])
                split_polyline_pos.append(split_polyline[..., :2])
                split_polyline_theta.append(split_polyline[..., 2])
                split_polyline_type.append(new_cur_type)
                split_polyline_side.append(new_cur_side)
                pl_idx_list.append(new_cur_pl_idx)
                split_polygon_type.append(map_polygon_type)
    # joins the pieces from every polygon into single arrays and stores them in data
    split_polyline_pos = np.concatenate(split_polyline_pos, axis=0)
    split_polyline_theta = np.concatenate(split_polyline_theta, axis=0)
    split_polyline_type = np.concatenate(split_polyline_type, axis=0)
    split_polyline_side = np.concatenate(split_polyline_side, axis=0)
    split_polygon_type = np.concatenate(split_polygon_type, axis=0)
    pl_idx_list = np.concatenate(pl_idx_list, axis=0)
    vec = split_polyline_pos[:, 1, :] - split_polyline_pos[:, 0, :] # unused
    # joins the pieces from every polygon into single arrays and stores them in data
    data['map_save'] = {}
    data['pt_token'] = {}
    data['map_save']['traj_pos'] = split_polyline_pos
    data['map_save']['traj_theta'] = split_polyline_theta[:, 0]  # torch.arctan2(vec[:, 1], vec[:, 0])
    data['map_save']['pl_idx_list'] = pl_idx_list
    data['pt_token']['type'] = split_polyline_type
    data['pt_token']['side'] = split_polyline_side
    data['pt_token']['pl_type'] = split_polygon_type
    data['pt_token']['num_nodes'] = split_polyline_pos.shape[0]
    return data

# pulled from unitraj/models/smart/smart.py:145-174 (SMART.init_map_token)
def init_map_token(self):
    """Load the map token vocabulary and precompute what match_token_map needs.

    Sets self.map_token with:
      traj_src:       (1024, 11, 2) token shapes, local frame starting at the origin
      sample_pt:      (1024, 3, 2) the first, middle and last points of each shape (for matching)
      traj_end_theta: (1024,) heading of each shape's final segment
    """
    self.argmin_sample_len = 3  # points per shape used for nearest-token matching
    map_token_traj = pickle.load(open(self.map_token_traj_path, "rb")) # loads the vocabulary
    self.map_token = {
        "traj_src": map_token_traj["traj_src"],
    }
    # heading of the last segment (point 10 -> point 11), unused
    traj_end_theta = np.arctan2(
        self.map_token["traj_src"][:, -1, 1] - self.map_token["traj_src"][:, -2, 1],
        self.map_token["traj_src"][:, -1, 0] - self.map_token["traj_src"][:, -2, 0],
    )
    indices = torch.linspace(
        0, self.map_token["traj_src"].shape[1] - 1, steps=self.argmin_sample_len
    ).long()  # [0, 5, 10]
    self.map_token["sample_pt"] = torch.from_numpy(
        self.map_token["traj_src"][:, indices]
    ).to(torch.float)
    self.map_token["traj_end_theta"] = torch.from_numpy(traj_end_theta).to( # unused
        torch.float
    )
    self.map_token["traj_src"] = torch.from_numpy(self.map_token["traj_src"]).to(
        torch.float
    )

# pulled from unitraj/models/smart/smart.py:696-812 (SMART.match_token_map)
def match_token_map(self, data):
    """Replace each map polyline piece with the id of the most similar map token.

    The dataset (smart_utils.interplating_polyline) has already cut every lane/boundary
    into ~5 m pieces, each stored as 3 points (start, middle, end). For each piece this:
      1. moves it into its own frame (start at the origin, start heading along +x),
      2. compares its 3 points with each token's sample_pt (also start/middle/end) and
         picks the nearest token (or, with self.noise, a random one of the 8 nearest),
      3. records each piece's position, heading, token id and parent polygon on
         data["pt_token"], plus traj_mask (how many pieces each polygon side has).
    """
    traj_pos = data["map_save"]["traj_pos"].to(torch.float)  # (pieces, 3, 2) start/middle/end points, world coordinates
    traj_theta = data["map_save"]["traj_theta"].to(torch.float)  # (pieces,) heading at each piece's first point
    pl_idx_list = data["map_save"]["pl_idx_list"]  # (pieces,) index of the map polygon each piece came from
    token_sample_pt = self.map_token["sample_pt"].to(traj_pos.device)  # (1024, 3, 2)
    token_src = self.map_token["traj_src"].to(traj_pos.device)  # (1024, 11, 2)
    max_traj_len = self.map_token["traj_src"].shape[1]  # 11 points per token shape (0.5 m apart)
    pl_num = traj_pos.shape[0]  # number of pieces

    pt_token_pos = traj_pos[:, 0, :].clone()  # a token's position = its piece's first point
    pt_token_orientation = traj_theta.clone()
    # world -> local: rotate by -theta (row vectors times this matrix)
    cos, sin = traj_theta.cos(), traj_theta.sin()
    rot_mat = traj_theta.new_zeros(pl_num, 2, 2)
    rot_mat[..., 0, 0] = cos
    rot_mat[..., 0, 1] = -sin
    rot_mat[..., 1, 0] = sin
    rot_mat[..., 1, 1] = cos
    traj_pos_local = torch.bmm(# basically stricter version of matrix multiplication
        (traj_pos - traj_pos[:, 0:1]), rot_mat.view(-1, 2, 2)
    )  # (pieces, 3, 2), each piece starts at (0, 0) facing +x
    # squared distance from every piece to every token, summed over the 3 matched points
    distance = torch.sum(
        (token_sample_pt[None] - traj_pos_local.unsqueeze(1)) ** 2, dim=(-2, -1)
    )  # (pieces, 1024)
    pt_token_id = torch.argmin(distance, dim=1)  # nearest token per piece

    if self.noise:
        # augmentation: pick uniformly among the 8 nearest tokens instead
        topk_indices = torch.argsort(
            torch.sum(
                (token_sample_pt[None] - traj_pos_local.unsqueeze(1)) ** 2,
                dim=(-2, -1),
            ),
            dim=1,
        )[:, :8]
        sample_topk = torch.randint(
            0,
            topk_indices.shape[-1],
            size=(topk_indices.shape[0], 1),
            device=topk_indices.device,
        )
        pt_token_id = torch.gather(topk_indices, 1, sample_topk).squeeze(-1)

    # local -> world: rotate by +theta, then translate to the piece's start.
    # token_src_world_select (the chosen tokens drawn in world coordinates) is never used.
    cos, sin = traj_theta.cos(), traj_theta.sin()
    rot_mat = traj_theta.new_zeros(pl_num, 2, 2)
    rot_mat[..., 0, 0] = cos
    rot_mat[..., 0, 1] = sin
    rot_mat[..., 1, 0] = -sin
    rot_mat[..., 1, 1] = cos
    token_src_world = (
        torch.bmm(
            token_src[None, ...].repeat(pl_num, 1, 1, 1).reshape(pl_num, -1, 2),
            rot_mat.view(-1, 2, 2),
        ).reshape(pl_num, token_src.shape[0], max_traj_len, 2)
        + traj_pos[:, None, [0], :]
    )
    token_src_world_select = token_src_world.view(-1, 1024, 11, 2)[
        torch.arange(pt_token_id.view(-1).shape[0]), pt_token_id.view(-1)
    ].view(pl_num, max_traj_len, 2)

    # edges from each piece (token) to the polygon it belongs to: row 0 = token, row 1 = polygon
    pl_idx_full = pl_idx_list.clone()
    token2pl = torch.stack(
        [torch.arange(len(pl_idx_list), device=traj_pos.device), pl_idx_full.long()]
    )
    # count pieces per polygon on each side (0 = left, 1 = right, 2 = center)
    count_nums = []
    for pl in pl_idx_full.unique():
        pt = token2pl[0, token2pl[1, :] == pl]
        left_side = (data["pt_token"]["side"][pt] == 0).sum()
        right_side = (data["pt_token"]["side"][pt] == 1).sum()
        center_side = (data["pt_token"]["side"][pt] == 2).sum()
        count_nums.append(torch.Tensor([left_side, right_side, center_side]))
    count_nums = torch.stack(count_nums, dim=0)  # (polygons, 3)
    num_polyline = int(count_nums.max().item())  # most pieces on any one polygon side
    # traj_mask[polygon, side, k] = True if that side has a k-th piece (pads to a rectangle)
    traj_mask = torch.zeros(
        (int(len(pl_idx_full.unique())), 3, num_polyline), dtype=bool
    )
    idx_matrix = torch.arange(traj_mask.size(2)).unsqueeze(0).unsqueeze(0)
    idx_matrix = idx_matrix.expand(traj_mask.size(0), traj_mask.size(1), -1)  #
    counts_num_expanded = count_nums.unsqueeze(-1)
    mask_update = idx_matrix < counts_num_expanded
    traj_mask[mask_update] = True

    # write the token-level map onto the batch for the map encoder
    data["pt_token"]["traj_mask"] = traj_mask
    data["pt_token"]["position"] = torch.cat(  # (x, y, z=0)
        [
            pt_token_pos,
            torch.zeros(
                (data["pt_token"]["num_nodes"], 1),
                device=traj_pos.device,
                dtype=torch.float,
            ),
        ],
        dim=-1,
    )
    data["pt_token"]["orientation"] = pt_token_orientation
    data["pt_token"]["height"] = data["pt_token"]["position"][:, -1]
    data[("pt_token", "to", "map_polygon")] = {}
    data[("pt_token", "to", "map_polygon")]["edge_index"] = token2pl
    data["pt_token"]["token_idx"] = pt_token_id
    return data

# pulled from unitraj/models/smart/smart.py:814-860 (SMART.sample_pt_pred)
def sample_pt_pred(self, data):
    """Choose which map tokens to hide and predict (masked map modeling).

    About a third of the positions along each polygon side (never the first) are
    hidden. Each hidden token's predecessor becomes a prediction point, so the model
    learns to predict the next map token along a lane. These masks only matter when
    train_map or map_pretrain is on.
    Sets on data["pt_token"] (flattened to valid pieces):
      pt_valid_mask:  tokens the model can see (hidden ones are False)
      pt_pred_mask:   tokens from which the next token is predicted
      pt_target_mask: the tokens being predicted (pt_pred_mask shifted by one)
    """
    traj_mask = data["pt_token"]["traj_mask"]  # (polygons, 3 sides, max pieces)
    # candidate positions 1..max-1 for every polygon side
    raw_pt_index = torch.arange(1, traj_mask.shape[2]).repeat(
        traj_mask.shape[0], traj_mask.shape[1], 1
    )
    masked_pt_index = raw_pt_index.view(-1)[
        torch.randperm(raw_pt_index.numel())[
            : traj_mask.shape[0]
            * traj_mask.shape[1]
            * ((traj_mask.shape[2] - 1) // 3)
        ].reshape(
            traj_mask.shape[0], traj_mask.shape[1], (traj_mask.shape[2] - 1) // 3
        )
    ]
    # (polygons, 3, (max-1)//3) randomly drawn positions to hide, sorted
    masked_pt_index = torch.sort(masked_pt_index, -1)[0]
    pt_valid_mask = traj_mask.clone()
    pt_valid_mask.scatter_(2, masked_pt_index, False)
    # prediction points: visible tokens directly before a hidden one, whose next slot is a real piece
    pt_pred_mask = traj_mask.clone()
    pt_pred_mask.scatter_(2, masked_pt_index, False)
    tmp_mask = pt_pred_mask.clone()
    tmp_mask[:, :, :] = True
    tmp_mask.scatter_(2, masked_pt_index - 1, False)
    pt_pred_mask.masked_fill_(tmp_mask, False)
    pt_pred_mask = pt_pred_mask * torch.roll(traj_mask, shifts=-1, dims=2)
    pt_target_mask = torch.roll(pt_pred_mask, shifts=1, dims=2)  # the token right after each prediction point

    # drop padding: keep one entry per real piece, in the same order as data["pt_token"]

    data["pt_token"]["pt_valid_mask"] = pt_valid_mask[traj_mask]
    data["pt_token"]["pt_pred_mask"] = pt_pred_mask[traj_mask]
    data["pt_token"]["pt_target_mask"] = pt_target_mask[traj_mask]

    return data


def load_data():
    """Build `data` the way the pipeline does right before tokenize_agent. Returns (TokenProcessor, data)."""
    import sys

    # run from unitraj/ (like train.py) so its imports and the config's relative paths resolve
    unitraj_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../unitraj")
    sys.path.insert(0, unitraj_dir)
    os.chdir(unitraj_dir)

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from scenarionet.common_utils import read_dataset_summary, read_scenario
    from unitraj.datasets.SMART_dataset import SMARTDataset
    with initialize_config_dir(config_dir=os.path.join(os.getcwd(), "configs"), version_base=None):
        cfg = compose("config", overrides=["method=SMART"])
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(cfg, cfg.method)
    dataset = SMARTDataset(cfg)  # only used for its preprocessing methods and token processor

    # build `data` the way the pipeline does right before tokenize_agent:
    # stop smart_convert at token_processor.preprocess and keep its input
    data_path = cfg.train_data_path[0]
    _, file_names, mapping = read_dataset_summary(data_path)
    scenario = read_scenario(data_path, mapping, file_names[0])
    captured = []
    dataset.token_processor.preprocess = lambda d: captured.append(d) or d
    dataset.postprocess(dataset.process(dataset.preprocess(scenario)))
    return dataset.token_processor, captured[0]


@contextlib.contextmanager
def quiet_stderr():
    """Silence stderr at the OS level. macOS prints the objc "Class AVF... implemented in both"
    lines itself while cv2/av load, so Python's warnings/redirects can't catch them.
    An exception raised inside still shows its traceback: it is printed after stderr is restored."""
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def main():
    """One cycle of match_token for vehicles: start state -> one token (frames 10 -> 15)."""
    # hide the "Cannot import ... cuda" and data-loading prints, keep main()'s own output
    with contextlib.redirect_stdout(io.StringIO()), quiet_stderr():
        processor, data = load_data()

    # run tokenize_agent once, recording the (cleaned) inputs it hands to match_token
    inputs = {}
    def record(pos, valid_mask, heading, category, agent_category, extra_mask):
        inputs[category] = (pos, valid_mask, heading)
        return match_token(processor, pos, valid_mask, heading, category, agent_category, extra_mask)
    processor.match_token = record
    full = tokenize_agent(processor, data)
    pos, valid_mask, heading = inputs['veh']
    self, category = processor, 'veh'

    # setup, from match_token
    agent_token_src = self.trajectory_token[category]
    width, length = agent_size(self.shift, category)
    agent_num, num_step, feat_dim = pos.shape
    token_num, token_contour_dim, feat_dim = agent_token_src.shape
    agent_token_src = np.repeat(agent_token_src.reshape(1, token_num * token_contour_dim, feat_dim), agent_num, axis=0)

    # this nuScenes sample has no vehicles before frame 11 (tokenize_agent backfills frame 10),
    # so frames 0 -> 5 would only match padding. Start at frame 10 instead: frame 5 is unobserved for
    # every vehicle, so match_token also restarts from the true state at frame 10, and this cycle
    # reproduces its 3rd token exactly.
    start = 10

    # 1. t=0 state (here: the true state at frame `start`)
    prev_pos, prev_heading = initial_state(pos[:, start:], heading[:, start:])

    # 2. next token from the previous state (0.5 s later)
    i = start + self.shift
    cur_heading = heading[:, i]
    cur_pos = pos[:, i]
    agent_token_world = place_tokens(agent_token_src, prev_heading, prev_pos,
                                     agent_num, token_num, token_contour_dim, feat_dim)
    agent_token_index, dist = next_token(agent_token_world, cur_pos, cur_heading, width, length)

    # 3. noise token (prev_token_idx is None on the first cycle, so this is a no-op)
    agent_token_index = apply_noise(self, agent_token_index, None, dist)

    prev_pos_start, prev_heading_start = prev_pos, prev_heading  # kept for printing

    # update state: where the next cycle would start
    token_contour_select = agent_token_world[np.arange(agent_num), agent_token_index]
    diff_xy = token_contour_select[:, 0, :] - token_contour_select[:, 3, :]
    prev_heading = heading[:, i].copy()
    prev_heading[valid_mask[:, i - self.shift]] = np.arctan2(diff_xy[:, 1], diff_xy[:, 0])[valid_mask[:, i - self.shift]]
    prev_pos = pos[:, i].copy()
    prev_pos[valid_mask[:, i - self.shift]] = token_contour_select.mean(axis=1)[valid_mask[:, i - self.shift]]

    a = np.flatnonzero(valid_mask[:, start] & valid_mask[:, i])[0]  # first vehicle seen at both frames
    print(f"vehicles: {agent_num}, candidate tokens: {token_num}, showing vehicle {a}")
    print(f"1. start state (t={start})  pos", prev_pos_start[a], "heading", prev_heading_start[a])
    print(f"2. true state (t={i})   pos", cur_pos[a], "heading", cur_heading[a])
    print("   chosen token       ", agent_token_index[a], "mean corner error (m)", dist[a, agent_token_index[a]])
    print("4. next cycle starts   pos", prev_pos[a], "heading", prev_heading[a])

    vehicle_mask = full['agent']['type'] == 0
    column = i // self.shift - 1  # token columns: frame 5 -> 0, 10 -> 1, 15 -> 2, 20 -> 3, ...
    print(f"same as tokenize_agent's token {column}:",
          np.array_equal(agent_token_index, full['agent']['token_idx'][vehicle_mask, column]))

    # ==================== MAP TOKENIZATION (added to main; everything above is agent tokenization) ====================
    # 1. cut each map polyline into ~5 m pieces (calls interplating_polyline)
    data = tokenize_map(processor, data)
    # match_token_map expects tensors; in the real pipeline collate_fn does this conversion
    for key in ['traj_pos', 'traj_theta', 'pl_idx_list']:
        data['map_save'][key] = torch.from_numpy(data['map_save'][key])
    data['pt_token']['side'] = torch.from_numpy(data['pt_token']['side'])

    # 2. load the map vocabulary. These are the parts of SMART.__init__ it needs (smart.py:92-97);
    # load_data already moved the working directory to unitraj/
    map_self = SimpleNamespace(noise=True, map_token_traj_path="models/smart/tokens/map_traj_token5.pkl")
    init_map_token(map_self) # loads map token vocabulary and gets it ready for matching

    # 3. assign each piece a map token, then choose which tokens to hide and predict
    data = match_token_map(map_self, data)
    data = sample_pt_pred(map_self, data)

    print("map vocabulary       ", tuple(map_self.map_token["traj_src"].shape), "(tokens, points, xy)")
    print("map pieces           ", tuple(data["map_save"]["traj_pos"].shape), "(pieces, start/middle/end, xy)")
    print("token ids            ", tuple(data["pt_token"]["token_idx"].shape), data["pt_token"]["token_idx"][:5].tolist())
    print("visible / to predict ", data["pt_token"]["pt_valid_mask"].sum().item(), "/", data["pt_token"]["pt_pred_mask"].sum().item())
    # ================================================ END MAP TOKENIZATION ================================================


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    main()
