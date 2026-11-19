import argparse
import contextlib
import io
import os
import warnings

import matplotlib
matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt
import torch
from matplotlib.lines import Line2D

from step1_tokenization import quiet_stderr
from step2_roadnet import load_batch  # also puts unitraj on sys.path

# hide the "Cannot import ... cuda" print and the macOS objc lines while these load
with contextlib.redirect_stdout(io.StringIO()), quiet_stderr():
    from unitraj.models.smart.smart import SMART

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = "unitraj_ckpt/test/epoch=0-val_minFDE=19.06.ckpt"  # relative to unitraj/ (load_batch moves there)
TYPE_COLORS = {0: "tab:blue", 1: "tab:green", 2: "tab:orange"}  # data["agent"]["type"]: vehicle, pedestrian, cyclist
TYPE_NAMES = {0: "vehicle", 1: "pedestrian", 2: "cyclist"}


def rollout(model, data, num_samples):
    """Same preparation as SMART.validation_step, then num_samples autoregressive rollouts.
    Each rollout samples tokens (multinomial over the top 100), so the futures differ."""
    data = model.match_token_map(data) # tokenize the map
    data = model.sample_pt_pred(data) # adds the masks (not needed)
    data["agent"]["av_index"] += data["agent"]["ptr"][:-1] # converts the av index from per scene to batch wide (not needed)
    preds = [model.inference(data) for _ in range(num_samples)] # generates the future autoregressively num_sample times (how many possible futures, no sense of order)
    return data, preds


def plot(data, preds, num_hist, out_path):
    agent = data["agent"]
    valid = agent["valid_mask"]  # (agents, all frames)
    pos = agent["position"][..., :2]  # (agents, all frames, 2)
    shown = valid[:, num_hist - 1]  # the agents validation_step scores: seen at the last history frame
    fut_valid = valid[:, num_hist:]
    av = int(agent["av_index"][0])

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_aspect("equal")

    # map: each ~5 m piece as its start/middle/end points
    for piece in data["map_save"]["traj_pos"].numpy():
        ax.plot(piece[:, 0], piece[:, 1], color="0.82", linewidth=0.8, zorder=1)

    for a in torch.nonzero(shown).flatten().tolist():
        color = "red" if a == av else TYPE_COLORS.get(int(agent["type"][a]), "tab:gray")
        hist = pos[a, :num_hist][valid[a, :num_hist]].numpy()
        ax.plot(hist[:, 0], hist[:, 1], color="black", linestyle=":", marker=".", markersize=4, linewidth=2, zorder=3)  # dotted + a dot per frame
        gt = pos[a, num_hist:][fut_valid[a]].numpy()
        ax.plot(gt[:, 0], gt[:, 1], color=color, linestyle="--", linewidth=1.2, zorder=3)
        for pred in preds:
            traj = pred["pred_traj"][a].numpy()
            ax.plot(traj[:, 0], traj[:, 1], color=color, linewidth=1.5, alpha=0.8 if len(preds) == 1 else 0.4, zorder=4)
        x, y = pos[a, num_hist - 1].tolist()
        ax.scatter(x, y, color=color, s=40 if a == av else 15, edgecolor="black", linewidth=0.5, zorder=5)

    # the AV is not rolled out when it is unseen at the last history frame; still draw its ground truth
    if not shown[av]:
        gt = pos[av][valid[av]].numpy()
        ax.plot(gt[:, 0], gt[:, 1], color="red", linestyle="--", linewidth=1.2, zorder=3)
        ax.scatter(gt[0, 0], gt[0, 1], color="red", s=40, edgecolor="black", linewidth=0.5, zorder=5)

    # zoom to the shown agents' history and ground-truth future
    pts = pos[shown][valid[shown]]
    margin = 15
    ax.set_xlim(pts[:, 0].min().item() - margin, pts[:, 0].max().item() + margin)
    ax.set_ylim(pts[:, 1].min().item() - margin, pts[:, 1].max().item() + margin)

    handles = [Line2D([], [], color="black", linestyle=":", marker=".", markersize=4, linewidth=2, label="history (one dot per 0.1 s frame)"),
               Line2D([], [], color="0.4", linestyle="--", label="ground-truth future"),
               Line2D([], [], color="0.4", label=f"predicted future ({len(preds)} sample{'s' if len(preds) > 1 else ''})"),
               Line2D([], [], color="red", marker="o", linestyle="", label="AV")]
    handles += [Line2D([], [], color=c, marker="o", linestyle="", label=TYPE_NAMES[t]) for t, c in TYPE_COLORS.items()]
    ax.legend(handles=handles, loc="upper right", fontsize=8)
    ax.set_title(f"SMART rollout, scenario {data['scenario_id'][0][0] if isinstance(data['scenario_id'][0], (list, tuple)) else data['scenario_id'][0]}")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description="Plot every agent's history, ground truth and SMART rollout.")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT, help="SMART checkpoint, relative to unitraj/ or absolute")
    parser.add_argument("--samples", type=int, default=1, help="number of rollouts to overlay per agent")
    parser.add_argument("--out", default=os.path.join(HERE, "smart_rollout.png"))
    args = parser.parse_args()
    args.out = os.path.abspath(args.out)  # resolve before load_batch changes the working directory

    torch.manual_seed(0)
    with contextlib.redirect_stdout(io.StringIO()), quiet_stderr():
        cfg, data = load_batch()  # moves the working directory to unitraj/
        model = SMART(cfg)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"]) # load previous checkpoint
    model.eval()

    with torch.no_grad():
        data, preds = rollout(model, data, args.samples)

    num_hist = cfg.Model.num_historical_steps
    plot(data, preds, num_hist, args.out)

    # same score as validation_step (val_minADE / val_minFDE), for the first rollout
    shown = data["agent"]["valid_mask"][:, num_hist - 1]
    fut_valid = data["agent"]["valid_mask"][:, num_hist:]
    err = (preds[0]["pred_traj"] - preds[0]["gt"]).norm(dim=-1)[shown]
    m = fut_valid[shown]
    last = m.float().cumsum(-1).argmax(-1)  # each agent's last valid future frame
    print("checkpoint      ", args.ckpt)
    print("agents plotted  ", int(shown.sum()), "of", shown.numel())
    print("pred_traj       ", tuple(preds[0]["pred_traj"].shape), "(agents, future frames, xy)")
    print("ADE / FDE (m)   ", round((err[m].mean()).item(), 2), "/",
          round(err[torch.arange(len(last)), last][m.any(-1)].mean().item(), 2))
    print("saved           ", args.out)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
