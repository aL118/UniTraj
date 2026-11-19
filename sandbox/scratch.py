import torch
import numpy as np
import math
from scipy.interpolate import interp1d
from scipy.spatial.distance import euclidean

# Example 1
a = torch.tensor([[1,2],[3,4]])
print('Example 1')
print(a[:,0], '\n') # tensor([1, 3])

# Example 2
# two cars, length=4, width=2: car 0 at (0,0) heading east, car 1 at (10,5) heading north
x = np.array([0.0, 10.0]) # center x
y = np.array([0.0, 5.0]) # center y
theta = np.array([0.0, np.pi / 2])
width = np.array([2.0, 2.0])
length = np.array([4.0, 4.0])
left_front_x = x + 0.5 * length * np.cos(theta) - 0.5 * width * np.sin(theta) # x-coord of car front-left corner
left_front_y = y + 0.5 * length * np.sin(theta) + 0.5 * width * np.cos(theta) # y-coord of car front-left corner
left_front = np.column_stack((left_front_x, left_front_y))
print('Example 2')
print(left_front_x, left_front_y) # [2. 9.] [1. 7.]
print(left_front, '\n') # [[2. 1.] [9. 7.]]

# Example 3: apply_noise
# two cars, three candidate tokens; pick randomly among each car's 2 closest tokens (instead of 5)
np.random.seed(0)
dist = np.array([[0.3, 0.1, 0.9],   # car 0: closest token 1, then 0
                 [0.2, 0.8, 0.5]])  # car 1: closest token 0, then 2
agent_token_index = np.argmin(dist, axis=-1) # closest token per car
prev_token_idx = np.array([1, 0]) # tokens chosen at the previous step
same_idx = prev_token_idx == agent_token_index
same_idx[:] = True # overwritten: every car gets noise
topk_indices = np.argsort(dist, axis=-1)[:, :2] # 2 closest tokens per car
sample_topk = np.random.choice(range(0, topk_indices.shape[1]), topk_indices.shape[0]) # rank (0 or 1) per car
agent_token_index[same_idx] = topk_indices[np.arange(topk_indices.shape[0]), sample_topk][same_idx]
print('Example 3')
print(same_idx) # [ True  True]
print('topk_indices', topk_indices) # [[1 0] [0 2]]
print('sample_topk', sample_topk) # [0 1]: car 0 keeps its closest, car 1 takes its 2nd closest
print('agent_token_index', agent_token_index, '\n') # [1 2]

# Example 4: token vocabulary
# each token = where a car starting at (0,0) facing +x ends up after 0.5 s
vocab = np.array([[1.0, 0.0],   # token 0: 1 m forward
                  [3.0, 0.0]])  # token 1: 3 m forward
true_pos = np.array([2.8, 0.0]) # where the car actually is after 0.5 s
dist = np.sqrt(np.sum((vocab - true_pos) ** 2, axis=-1))
print('Example 4')
print(dist) # [1.8 0.2]
print(np.argmin(dist), '\n') # 1: the car's motion is labeled as token 1

# Example 5: copy the vocabulary once per agent
# 2 tokens, 2 corners each, (x, y)
agent_token_src = np.array([[[1, 1], [2, 2]],   # token 0
                            [[3, 3], [4, 4]]])  # token 1
flat = agent_token_src.reshape(1, 2 * 2, 2) # all corners in one list
extra_mask = np.array([True, False]) # only agent 0 needs extra matching
print('Example 5')
print(flat) # [[[1 1] [2 2] [3 3] [4 4]]]
print(np.repeat(flat, 2, axis=0), np.repeat(flat, 2, axis=0).shape) # (2, 4, 2): one copy per agent
print(np.repeat(flat, extra_mask.sum(), axis=0), np.repeat(flat, extra_mask.sum(), axis=0).shape, '\n') # (1, 4, 2): one copy per extra-matching agent

# Example 6: place_tokens (1 agent, 2 tokens, 1 corner each)
src = np.array([[[1.0, 0.0], [3.0, 0.0]]]) # (agents, tokens * corners, xy): 1 m and 3 m forward
theta = np.pi / 2 # agent facing north
rot_mat = np.array([[[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]]) # (agents, 2, 2)
world = np.matmul(src, rot_mat).reshape(1, 2, 1, 2)
print('Example 6')
print(world.reshape(2, 2).round(2), '\n') # [[0. 1.] [0. 3.]]: tokens now point north


def wrap_angle(
    angle: torch.Tensor, min_val: float = -math.pi, max_val: float = math.pi
) -> torch.Tensor:
    return min_val + (angle + max_val) % (max_val - min_val)

# Example 7: wrap_angle (keeps an angle in [-pi, pi))
angle = np.array([np.pi / 2, 3 * np.pi / 2]) # 90 deg is in range, 270 deg is not
wrapped = wrap_angle(angle)
print('Example 7')
print(-math.pi, angle + math.pi, math.pi + math.pi, (angle + math.pi) % (math.pi + math.pi))
print(wrapped.round(2), '\n') # [ 1.57 -1.57]: 90 deg unchanged, 270 deg becomes -90 deg (same direction)

# Example 8: euclidean_dist and heading_diff (interplating_polyline)
polylines = np.array([[0.0, 0.0], [3.0, 4.0]])
heading = np.array([-np.pi / 2, np.pi / 2]) # 0 deg, then 90 deg: a right-angle turn
i = 1
euclidean_dist = euclidean(polylines[i, :2], polylines[i - 1, :2])
heading_diff = min(abs(max(heading[i], heading[i - 1]) - min(heading[i], heading[i - 1])),
                    abs(max(heading[i], heading[i - 1]) - min(heading[i], heading[i - 1]) + math.pi))
print('Example 8')
print(euclidean_dist) # 5.0: segment length, sqrt(3^2 + 4^2)
print(round(heading_diff, 2), '\n') # 3.14

# Example 9: interp1d (distance along the line -> x, y)
polylines_cur = np.array([[0.0, 0.0],   # point 0
                          [2.0, 0.0],   # point 1: 2 m along +x
                          [3.0, 1.0]])  # point 2: turns up, sqrt(2) = 1.41 m further
dist_along_path = np.array([0.0, 2.0, 2.0 + np.sqrt(2)]) # distance of each point along the line
fx = interp1d(dist_along_path, polylines_cur[:, 0])
fy = interp1d(dist_along_path, polylines_cur[:, 1])
new_dist = np.array([1.0, 2.0 + np.sqrt(2) / 2]) # 1st segment middle, 2nd segment middle
print('Example 9')
print(fx(new_dist), fy(new_dist).round(2), '\n') # [1.  2.5] [0.  0.5]: (1, 0) on segment 0-1, (2.5, 0.5) on segment 1-2

# Example 10: unfold + transpose (cut into overlapping windows)
pts = torch.tensor([[0., 0.], [1., 10.], [2., 20.], [3., 30.], [4., 40.]]) # 5 points (x, y)
windows = pts.unfold(0, 3, 2) # windows of 3 points, start every 2 -> points 0-2 and 2-4
print('Example 10')
print(pts.shape) # (5, 2)
print(windows.shape) # (2, 2, 3): unfold puts the window on the LAST dim -> [window, xy, point]
print(windows) # [[[ 0.,  1.,  2.], [ 0., 10., 20.]], [[ 2.,  3.,  4.], [20., 30., 40.]]]
print(windows.transpose(1, 2)) # [[[ 0.,  0.], [ 1., 10.], [ 2., 20.]], [[ 2., 20.], [ 3., 30.], [ 4., 40.]]]
print(windows.transpose(1, 2)[:, ::5, :], '\n') # [[[ 0.,  0.]], [[ 2., 20.]]] <- first entry of each window

# Example 11: linspace + unsqueeze (leftover -> 3 points)
last = torch.tensor([[ 0.,  0.], [ 1., 10.], [ 2., 20.], [ 3., 30.]]) # 4 leftover points
idx = torch.linspace(0, last.shape[0] - 1, steps=3).long() # [0, 1.5, 3] -> [0, 1, 3]
print('Example 11')
print(last, last.shape[0])
print(idx) # [0, 1, 3]
print(last[idx]) # (3, 2): [[0, 0], [1, 10], [3, 30]]  start, ~middle, end
print(last[idx].unsqueeze(0).shape) # (1, 3, 2): add window dim so it can cat with Example 10's windows
print(last[idx].unsqueeze(0)) # [[[ 0.,  0.], [ 1., 10.], [ 3., 30.]]] <- wraps data in another pair of brackets, adding a new dimension

# Example 12: torch.bmm (move each piece into its own frame: start at (0, 0), facing +x)
traj_pos = torch.tensor([[[1., 1.], [2., 1.]],   # piece 0: heading 0 deg (points along +x)
                         [[5., 5.], [5., 6.]]])  # piece 1: heading 90 deg (points along +y)
traj_theta = torch.tensor([0., math.pi / 2])
cos, sin = traj_theta.cos(), traj_theta.sin()
rot_mat = torch.stack([torch.stack([cos, -sin], -1),
                       torch.stack([sin, cos], -1)], -2) # (2, 2, 2): one 2x2 matrix per piece
shifted = traj_pos - traj_pos[:, 0:1] # subtract each piece's first point
traj_pos_local = torch.bmm(shifted, rot_mat) # piece i: (2 points x 2) @ (2 x 2)
print('Example 12')
print(shifted) # [[[0, 0], [1, 0]], [[0, 0], [0, 1]]]
print(traj_pos_local.round()) # [[[0, 0], [1, 0]], [[0, 0], [1, 0]]]: both now point along +x

# Example 13: argmin, argsort, gather
distance = torch.tensor([[3., 1., 4.],   # piece 0: distance to tokens 0, 1, 2
                         [5., 9., 2.]])  # piece 1
print('Example 13')
print(torch.argmin(distance, dim=1)) # [1, 2]: index of the smallest value in each row
order = torch.argsort(distance, dim=1) # indices from smallest to largest in each row
print(order) # [[1, 0, 2], [2, 0, 1]]
print(torch.gather(distance, 1, order)) # [[1, 3, 4], [2, 5, 9]]: pick values at those indices, row by row, equivalent to sort

# Example 14: squeeze / unsqueeze (n = which dim)
x = torch.zeros(1, 3, 1)
y = torch.zeros(3, 2)
print('Example 14')
print('x:', x.shape) # (1, 3, 1)
print('x.squeeze(0):', x.squeeze(0).shape) # (3, 1): dim 0 had size 1, removed
print('x.squeeze(1):', x.squeeze(1).shape) # (1, 3, 1): dim 1 has size 3, unchanged
print('x.squeeze(2):', x.squeeze(2).shape) # (1, 3): dim 2 had size 1, removed
print('x.squeeze():', x.squeeze().shape) # (3,): all size-1 dims removed
print('x.squeeze(-1):', x.squeeze(-1).shape) # same as x.squeeze(2)
print('y:', y.shape) # (3, 2)
print('y.unsqueeze(0):', y.unsqueeze(0).shape) # (1, 3, 2): new dim at the front
print('y.unsqueeze(1):', y.unsqueeze(1).shape) # (3, 1, 2): new dim in the middle
print('y.unsqueeze(2):', y.unsqueeze(2).shape) # (3, 2, 1): new dim at the end

# Example 15: arange, expand, stack
print('Example 15')
a = torch.arange(3)
print('arange(3):', a) # [0, 1, 2]: 0 up to (not including) 3
print('arange(1, 3):', torch.arange(1, 3)) # [1, 2]: start at 1

row = a.unsqueeze(0) # (1, 3)
print('row:', row) # [[0, 1, 2]]
print('expand(2, -1):', row.expand(2, -1)) # [[0, 1, 2], [0, 1, 2]]: size-1 dim repeated to 2, -1 = keep size

ids = torch.tensor([5, 7, 5])
# a = torch.tensor([0, 1, 2])
print('stack dim=0:', torch.stack([a, ids], dim=0)) # [[0, 1, 2], [5, 7, 5]]: (2, 3), new dim at front
print('stack dim=1:', torch.stack([a, ids], dim=1)) # [[0, 5], [1, 7], [2, 5]]: (3, 2), pairs side by side

# Example 16: scatter_ and masked_fill_ (trailing _ = changes the tensor in place)
print('Example 16')
mask = torch.tensor([[True, True, True],
                     [True, True, True]])
idx = torch.tensor([[0], [2]]) # row 0 -> position 0, row 1 -> position 2
mask.scatter_(1, idx, False) # write False at those positions
print('scatter_:', mask) # [[False, True, True], [True, True, False]]

ids = torch.tensor([[4, 5, 6],
                    [7, 8, 9]])
ids.masked_fill_(~mask, -1) # write -1 wherever the condition is True (here: where mask is False)
print('masked_fill_:', ids) # [[-1, 5, 6], [7, 8, -1]]

# Example 17: roll (shift values along a dim, the ones pushed off the end wrap around)
print('Example 17')
r = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])
print('roll(1, dims=1):', r.roll(1, dims=1)) # [[3, 1, 2], [6, 4, 5]]: shift right by 1, last wraps to front
print('roll(-1, dims=1):', r.roll(-1, dims=1)) # [[2, 3, 1], [5, 6, 4]]: shift left by 1, first wraps to end
print('roll(1, dims=0):', r.roll(1, dims=0)) # [[4, 5, 6], [1, 2, 3]]: shift rows down by 1

# Example 18: repeat_interleave vs repeat
print('Example 18')
steps = torch.arange(2)
print('steps:', steps) # [0, 1]
print('repeat_interleave(3):', steps.repeat_interleave(3)) # [0, 0, 0, 1, 1, 1]: each element 3 times in a row
print('repeat(3):', steps.repeat(3)) # [0, 1, 0, 1, 0, 1]: the whole tensor 3 times
print('repeat_interleave([1, 2]):', steps.repeat_interleave(torch.tensor([1, 2]))) # [0, 1, 1]: element i repeated counts[i] times
print('[1, 2, 3].repeat_interleave([1, 2, 3]):', torch.tensor([1, 2, 3]).repeat_interleave(torch.tensor([1, 2, 3])))

# Example 19: build_interaction_edge (agent <-> agent graph, 3 agents, 2 steps), same names as smart_decoder.py
from torch_cluster import radius_graph
from torch_geometric.utils import subgraph
print('Example 19')
# already flattened step by step (what forward / build_interaction_edge make from pos_a, head_a, mask):
#            slot:  0 A0      1 B0     2 C0       3 A1      4 B1     5 C1
pos_s = torch.tensor([[0., 0.], [3., 4.], [100., 0.], [0., 0.], [3., 4.], [100., 0.]]) # B (3, 4) is 5 m from A (0, 0), C is far
head_s = torch.tensor([0., math.pi / 2, 0., 0., math.pi / 2, 0.]) # A, C face east, B faces north
head_vector_s = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [1., 0.], [0., 1.], [1., 0.]]) # (cos, sin) of head_s
mask_s = torch.tensor([True, True, True, True, False, True]) # B is invalid at step 1
batch_s = torch.tensor([0, 0, 0, 1, 1, 1]) # group = step

edge_index_a2a = radius_graph(x=pos_s, r=10, batch=batch_s, loop=False) # pairs within 10 m, same group only
print('radius_graph:', edge_index_a2a.tolist()) # [[1, 0, 4, 3], [0, 1, 3, 4]]
# 1 -> 0: B at step 0 sends info to A at step 0
# 0 -> 1: A at step 0 sends info to B at step 0
# 4 -> 3: B at step 1 sends info to A at step 1 (but B is invalid at step 1, so this edge will be removed at subgraph)
# 3 -> 4: A at step 1 sends info to B at step 1 (but B is invalid at step 1, so this edge will be removed at subgraph)
# C is 100 m away so it's not connected to anyone
edge_index_a2a = subgraph(subset=mask_s, edge_index=edge_index_a2a)[0]
print('after subgraph:', edge_index_a2a.tolist()) # only A0<->B0 left (B1 is invalid)

rel_pos_a2a = pos_s[edge_index_a2a[0]] - pos_s[edge_index_a2a[1]] # row 0 = neighbour, row 1 = receiving agent
rel_head_a2a = wrap_angle(head_s[edge_index_a2a[0]] - head_s[edge_index_a2a[1]]) # how much more the neighbour is turned than the receiver: B->A +1.57 (90 deg left), A->B -1.57
ctr_vector = head_vector_s[edge_index_a2a[1]] # angle_between_2d_vectors(ctr_vector, nbr_vector)
nbr_vector = rel_pos_a2a[:, :2] # arrow from the receiver to the neighbour: B->A (3, 4), A->B (-3, -4)
angle = torch.atan2(ctr_vector[:, 0] * nbr_vector[:, 1] - ctr_vector[:, 1] * nbr_vector[:, 0],
                    (ctr_vector * nbr_vector).sum(dim=-1)) # atan2(cross, dot): signed angle from the receiver's facing to the neighbour, + = left
r_a2a = torch.stack([torch.norm(rel_pos_a2a[:, :2], p=2, dim=-1), angle, rel_head_a2a], dim=-1) # combines dstance, angle to neighbour, and relative angle
for (s, d), r in zip(edge_index_a2a.t().tolist(), r_a2a.tolist()):
    print(f'{s}->{d} r_a2a [dist, direction, rel heading]:', [round(v, 2) for v in r])
# 1->0 [5.0, 0.93, 1.57]: B is 5 m away, 53 deg to A's left, and faces 90 deg left of A
# 0->1 [5.0, 2.5, -1.57]: A is 5 m away, behind-left of B, and faces 90 deg right of B
