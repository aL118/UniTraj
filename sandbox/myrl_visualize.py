"""Plot MyRL rollouts from the most recent MyRL checkpoint.

    python myrl_visualize.py                      # newest checkpoint that fits the current myrl.py, 6 samples
    python myrl_visualize.py --samples 9 --seed 1
    python myrl_visualize.py --ckpt unitraj_ckpt/test/epoch=28-val/brier_fde=7.74-v1.ckpt --version v1
    python myrl_visualize.py --val                # only the validation scene of train.py --val (folder 7)

--version picks the model code: current = unitraj/models/myrl/myrl.py (default),
v1 .. v7 = sandbox/practice/myrl_solution_v1.py .. _v7.py, for checkpoints trained with older versions.

Each panel is one sample, in the focal agent's frame (it is at (0, 0) facing +x):
grey map, light grey other agents' history, black dotted focal history,
green dashed logged future (goal = its last point), blue the K sampled rollouts (best one thicker).
"""
import argparse
import contextlib
import glob
import io
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
UNITRAJ = os.path.join(HERE, "..", "unitraj")


def load(ckpt_path, version="current", val=False):
    """Config, validation dataset and MyRL model with the checkpoint's weights.
    ckpt_path None = the newest checkpoint under unitraj/unitraj_ckpt that fits the CURRENT myrl.py
    (SMART checkpoints and older MyRL versions, e.g. v1 with 4 inputs, are skipped)."""
    os.chdir(UNITRAJ)  # configs/ and data paths are relative to unitraj/
    sys.path.insert(0, UNITRAJ)
    import hydra
    from omegaconf import OmegaConf
    with contextlib.redirect_stdout(io.StringIO()):  # hide "Cannot import ... cuda" and data-loading prints
        from models import build_model
        from datasets import build_dataset
        with hydra.initialize(version_base=None, config_path="../unitraj/configs"):  # relative to this file
            # val: only folder 7 (scene-0916), the validation set of train.py --val; default: all 61 samples
            overrides = ["method=myrl"] + (["val_data_path=[data_samples/nuscenes/nuscenes_7]"] if val else [])
            cfg = hydra.compose("config", overrides=overrides)
        OmegaConf.set_struct(cfg, False)
        cfg = OmegaConf.merge(cfg, cfg.method)
        dataset = build_dataset(cfg, val=True)
        # the dataset's scene order changes from run to run; sort it so --seed always picks the same scenes
        dataset.data_loaded_keys = sorted(dataset.data_loaded_keys)
        if version == "current":
            model = build_model(cfg)
        else:  # older MyRL version: same config, model class from its solution file
            import importlib.util
            path = os.path.join(HERE, "practice", f"myrl_solution_{version}.py")
            spec = importlib.util.spec_from_file_location(f"myrl_solution_{version}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model = module.MyRL(cfg)
    if ckpt_path:
        candidates = [ckpt_path]
    else:
        candidates = sorted(glob.glob(os.path.join(UNITRAJ, "unitraj_ckpt", "**", "*.ckpt"), recursive=True),
                            key=os.path.getmtime, reverse=True)
    for path in candidates:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        try:
            model.load_state_dict(ckpt["state_dict"])
        except RuntimeError as e:  # layer names or shapes differ from the current myrl.py
            if ckpt_path:
                sys.exit(f"{os.path.relpath(path, UNITRAJ)} does not fit the current myrl.py "
                         f"(it was trained with a different version):\n{str(e).splitlines()[1].strip()}")
            continue
        model.eval()
        return cfg, dataset, model, ckpt.get("epoch"), path
    sys.exit("No checkpoint under unitraj/unitraj_ckpt fits the current myrl.py; run train.py method=myrl first.")


def metrics(inputs, traj):
    """minADE / minFDE over the K rollouts, per sample, same definition as BaseModel.log_info."""
    gt = inputs["center_gt_trajs"][..., :2]                     # (B, T, 2)
    mask = inputs["center_gt_trajs_mask"].float()               # (B, T)
    last = inputs["center_gt_final_valid_idx"].long()           # (B,)
    err = (traj - gt[:, None]).norm(dim=-1)                     # (B, K, T)
    ade = (err * mask[:, None]).sum(-1) / mask.sum(-1)[:, None]  # (B, K)
    fde = err[torch.arange(len(last)), :, last]                 # (B, K)
    return ade.min(1).values, fde.min(1).values, fde.argmin(1)


def plot(inputs, traj, out_path, ckpt_path, epoch, version):
    B = traj.shape[0]
    min_ade, min_fde, best = metrics(inputs, traj)
    cols = min(3, B)
    rows = (B + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows), squeeze=False)

    for b in range(B):
        ax = axes[b // cols][b % cols]
        ax.set_aspect("equal")

        # map: each polyline's valid points
        for pl, m in zip(inputs["map_polylines"][b].numpy(), inputs["map_polylines_mask"][b].numpy()):
            if m.any():
                ax.plot(pl[m, 0], pl[m, 1], color="0.85", linewidth=0.8, zorder=1)

        # other agents' history
        focal = int(inputs["track_index_to_predict"][b])
        obj = inputs["obj_trajs"][b, ..., :2].numpy()            # (A, past_len, 2)
        obj_mask = inputs["obj_trajs_mask"][b].numpy().astype(bool)
        for a in range(obj.shape[0]):
            if a != focal and obj_mask[a].any():
                ax.plot(obj[a, obj_mask[a], 0], obj[a, obj_mask[a], 1], color="0.6", linewidth=1, zorder=2)

        # focal agent: history, logged future, goal
        hist = obj[focal, obj_mask[focal]]
        ax.plot(hist[:, 0], hist[:, 1], color="black", linestyle=":", marker=".", markersize=3, linewidth=1.5, zorder=4)
        gt_mask = inputs["center_gt_trajs_mask"][b].numpy().astype(bool)
        gt = inputs["center_gt_trajs"][b, :, :2].numpy()[gt_mask]
        ax.plot(gt[:, 0], gt[:, 1], color="tab:green", linestyle="--", linewidth=1.5, zorder=4)
        ax.scatter(gt[-1, 0], gt[-1, 1], marker="*", s=150, color="tab:green", edgecolor="black", linewidth=0.5, zorder=6)

        # K rollouts, best one (smallest final error) thicker
        for k, path in enumerate(traj[b].numpy()):
            is_best = k == int(best[b])
            ax.plot(path[:, 0], path[:, 1], color="tab:blue", alpha=0.9 if is_best else 0.35,
                    linewidth=2.2 if is_best else 1, zorder=5 if is_best else 3)
        ax.scatter(0, 0, color="black", s=25, zorder=7)

        # zoom to the focal agent's history, logged future and rollouts
        pts = np.concatenate([hist, gt, traj[b].reshape(-1, 2).numpy()])
        margin = 10
        ax.set_xlim(pts[:, 0].min() - margin, pts[:, 0].max() + margin)
        ax.set_ylim(pts[:, 1].min() - margin, pts[:, 1].max() + margin)
        ax.set_title(f"sample {b}   minADE {min_ade[b]:.1f} m   minFDE {min_fde[b]:.1f} m", fontsize=9)

    for b in range(B, rows * cols):
        axes[b // cols][b % cols].axis("off")

    handles = [Line2D([], [], color="black", linestyle=":", marker=".", label="history"),
               Line2D([], [], color="tab:green", linestyle="--", label="logged future"),
               Line2D([], [], color="tab:green", marker="*", linestyle="", markersize=10, label="goal"),
               Line2D([], [], color="tab:blue", alpha=0.35, label=f"rollouts (K={traj.shape[1]})"),
               Line2D([], [], color="tab:blue", linewidth=2.2, label="best rollout"),
               Line2D([], [], color="0.6", label="other agents")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9)
    fig.suptitle(f"MyRL {version}, epoch {epoch}: {os.path.relpath(ckpt_path, UNITRAJ)}", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out_path, dpi=130)
    return min_ade, min_fde


def main():
    parser = argparse.ArgumentParser(description="Plot MyRL rollouts from a checkpoint.")
    parser.add_argument("--ckpt", default=None, help="checkpoint, relative to unitraj/ or absolute (default: newest MyRL one)")
    parser.add_argument("--samples", type=int, default=6, help="how many samples (panels) to plot")
    parser.add_argument("--seed", type=int, default=0, help="seed for picking samples and sampling rollouts")
    parser.add_argument("--version", default="current", choices=["current", "v1", "v2", "v3", "v4", "v5", "v6", "v7"],
                        help="model code the checkpoint was trained with (see top of file)")
    parser.add_argument("--val", action="store_true",
                        help="only plot the validation scene of train.py --val (default: all 61 samples)")
    parser.add_argument("--out", default=os.path.join(HERE, "myrl_rollout.png"))
    args = parser.parse_args()
    args.out = os.path.abspath(args.out)  # resolve before load() changes the working directory
    ckpt_path = os.path.join(UNITRAJ, args.ckpt) if args.ckpt and not os.path.isabs(args.ckpt) else args.ckpt

    cfg, dataset, model, epoch, ckpt_path = load(ckpt_path, args.version, args.val)
    torch.manual_seed(args.seed)
    idx = torch.randperm(len(dataset))[:args.samples].tolist()
    inputs = dataset.collate_fn([dataset[i] for i in idx])["input_dict"]
    with torch.no_grad():
        traj, _ = model.rollout(inputs)                         # (B, K, T, 2)

    min_ade, min_fde = plot(inputs, traj, args.out, ckpt_path, epoch, args.version)
    print("checkpoint   ", os.path.relpath(ckpt_path, UNITRAJ), f"(epoch {epoch})")
    print("samples      ", idx)
    print("rollouts     ", tuple(traj.shape), "(samples, K, future frames, xy)")
    print("minADE/minFDE", round(min_ade.mean().item(), 2), "/", round(min_fde.mean().item(), 2), "m")
    print("saved        ", args.out)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
