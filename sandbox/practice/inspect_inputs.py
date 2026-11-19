# Look at what is inside batch['input_dict'] for ONE sample, with real values.
# Run from anywhere:  python sandbox/practice/inspect_inputs.py
# Change b to look at another sample (0..60).
import contextlib
import io
import os
import sys

import torch

UNITRAJ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "unitraj")
os.chdir(UNITRAJ)
sys.path.insert(0, UNITRAJ)
import hydra
from omegaconf import OmegaConf

with contextlib.redirect_stdout(io.StringIO()):  # hide loading prints
    from datasets import build_dataset
    with hydra.initialize_config_dir(version_base=None, config_dir=os.path.join(UNITRAJ, "configs")):
        cfg = hydra.compose("config", overrides=["method=myrl"])
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(cfg, cfg.method)
    dataset = build_dataset(cfg)
inputs = dataset.collate_fn([dataset[i] for i in range(4)])["input_dict"]  # a batch of B=4 samples
torch.set_printoptions(precision=2, sci_mode=False)

b = 0  # which sample to look at

# ---------------- which agent is the focal one ----------------
focal = inputs["track_index_to_predict"]
print("track_index_to_predict  ", focal)                          # one INDEX per sample: which of the 15 agents
print("focal agent of sample b ", int(focal[b]))

# ---------------- obj_trajs: every agent's PAST ----------------
obj = inputs["obj_trajs"]                                         # (B, agents, past frames, features)
print("obj_trajs shape         ", tuple(obj.shape))
print("focal xy, first 3 frames", obj[b, focal[b], :3, :2])       # oldest frames (2.1 s ago)
print("focal xy, last 3 frames ", obj[b, focal[b], -3:, :2])      # most recent: the last one is (0, 0), "now"
print("focal valid frames      ", inputs["obj_trajs_mask"][b, focal[b]].int())  # 1 = recorded, 0 = padding (zeros)
print("velocity, last frame    ", obj[b, focal[b], -1, -4:-2])    # vx, vy in m/s (features [-4:-2])
print("agent 1 xy, last frame  ", obj[b, 1, -1, :2])              # another agent, relative to the focal one
print("agents with any history ", inputs["obj_trajs_mask"][b].any(-1).int())  # padding rows are all 0

# ---------------- center_gt_trajs: the focal agent's FUTURE (reward only) ----------------
gt = inputs["center_gt_trajs"]                                    # (B, future frames, [x, y, vx, vy])
last = int(inputs["center_gt_final_valid_idx"][b])
print("gt shape                ", tuple(gt.shape))
print("gt xy, first 3 frames   ", gt[b, :3, :2])                  # 0.1 s, 0.2 s, 0.3 s from now
print("last valid future frame ", last)
print("goal (gt at last)       ", gt[b, last, :2])

# ---------------- map_polylines: the road ----------------
mp = inputs["map_polylines"]                                      # (B, polylines, points, features)
mp_mask = inputs["map_polylines_mask"]
print("map shape               ", tuple(mp.shape))
print("polyline 0, 3 points xy ", mp[b, 0, :3, :2])
print("polyline 0 type         ", int(mp[b, 0, 0, 9:29].argmax()))  # one-hot types: 1-3 lanes, 6-13 lines, 15-16 road edges
print("valid polylines         ", int(mp_mask[b].any(-1).sum()), "of", mp.shape[1])
