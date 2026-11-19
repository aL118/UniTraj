import contextlib
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.data import HeteroData
from unitraj.models.smart.metrics import minADE
from unitraj.models.smart.metrics import minFDE
from unitraj.models.smart.metrics import TokenCls
from unitraj.models.smart.modules import SMARTDecoder
from torch.optim.lr_scheduler import LambdaLR
import math
import numpy as np
import pickle
from collections import defaultdict
import os
import psutil
import random
import wandb

def cal_polygon_contour(x, y, theta, width, length):
    """Return the 4 corners of a box centered at (x, y) with heading theta.

    Corners are ordered left-front, right-front, right-back, left-back.
    Unused in this file (smart_decoder.py and smart_utils.py have their own copies).
    """
    left_front_x = x + 0.5 * length * math.cos(theta) - 0.5 * width * math.sin(theta)
    left_front_y = y + 0.5 * length * math.sin(theta) + 0.5 * width * math.cos(theta)
    left_front = (left_front_x, left_front_y)

    right_front_x = x + 0.5 * length * math.cos(theta) + 0.5 * width * math.sin(theta)
    right_front_y = y + 0.5 * length * math.sin(theta) - 0.5 * width * math.cos(theta)
    right_front = (right_front_x, right_front_y)

    right_back_x = x - 0.5 * length * math.cos(theta) + 0.5 * width * math.sin(theta)
    right_back_y = y - 0.5 * length * math.sin(theta) - 0.5 * width * math.cos(theta)
    right_back = (right_back_x, right_back_y)

    left_back_x = x - 0.5 * length * math.cos(theta) - 0.5 * width * math.sin(theta)
    left_back_y = y - 0.5 * length * math.sin(theta) + 0.5 * width * math.cos(theta)
    left_back = (left_back_x, left_back_y)
    polygon_contour = [left_front, right_front, right_back, left_back]

    return polygon_contour


def joint_scene_from_states(states, object_ids) -> "sim_agents_submission_pb2.JointScene":
    """Pack rolled-out agent states into a Waymo Sim Agents submission proto.

    states: (num_agents, num_steps, 4) tensor of x, y, z, heading.
    object_ids: Waymo object id of each agent.
    Unused in training/validation; only for building Waymo submissions.
    """
    # imported here because waymo_open_dataset has no macOS wheels
    from waymo_open_dataset.protos import sim_agents_submission_pb2

    states = states.numpy()
    simulated_trajectories = []
    for i_object in range(len(object_ids)):
        simulated_trajectories.append(
            sim_agents_submission_pb2.SimulatedTrajectory(
                center_x=states[i_object, :, 0],
                center_y=states[i_object, :, 1],
                center_z=states[i_object, :, 2],
                heading=states[i_object, :, 3],
                object_id=object_ids[i_object].item(),
            )
        )
    return sim_agents_submission_pb2.JointScene(
        simulated_trajectories=simulated_trajectories
    )


class SMART(pl.LightningModule):

    def __init__(self, config) -> None:
        super(SMART, self).__init__()
        self.save_hyperparameters() # saves hyperparameters to self.hparams so future load_from_checkpoint can rebuild without config
        self.model_config = config.Model # the `Model:` section of configs/method/SMART.yaml (stored but not read elsewhere)
        self.warmup_steps = config.Model.warmup_steps # steps of linear LR warmup in configure_optimizers (0 = no warmup)
        self.lr = config.Model.lr # peak learning rate for AdamW in configure_optimizers
        self.total_steps = config.Model.total_steps # length of the cosine LR decay; LambdaLR steps once per epoch by default, so this is effectively epochs
        self.dataset = config.Model.dataset # source dataset name ("waymo"); passed to SMARTDecoder, unused in this class
        self.input_dim = config.Model.input_dim # coordinate dims of inputs (2 = x, y)
        self.hidden_dim = config.Model.hidden_dim # width of every embedding/attention layer
        self.output_dim = config.Model.output_dim # unused (left over from QCNet-style config)
        self.output_head = config.Model.output_head # unused (left over from QCNet-style config)
        self.num_historical_steps = config.Model.num_historical_steps # observed history frames (11 = 1.1 s at 10 Hz); validation rolls out from frame index num_historical_steps - 1
        self.num_future_steps = config.Model.decoder.num_future_steps # frames to predict (80 = 8 s); unused in this class
        self.num_freq_bands = config.Model.num_freq_bands # frequencies in the Fourier embedding of relative positions
        self.vis_map = False # unused (visualization flag)
        self.noise = True # in match_token_map, assign each map piece a random one of its 8 nearest map tokens instead of the nearest (augmentation)
        module_dir = os.path.dirname(os.path.dirname(__file__)) # .../unitraj/models
        self.map_token_traj_path = os.path.join( # map token vocabulary: 1024 polyline shapes, 11 (x, y) points each
            module_dir, "smart/tokens/map_traj_token5.pkl"
        )
        self.init_map_token() # loads the map vocabulary into self.map_token (traj_src, sample_pt, traj_end_theta)
        self.token_path = os.path.join( # motion token vocabulary: 2048 tokens per agent type (veh/ped/cyc), each a 0.5 s chunk
            module_dir, "smart/tokens/cluster_frame_5_2048.pkl"
        )
        token_data = self.get_trajectory_token() # loads the motion vocabulary; also sets self.trajectory_token / _traj / _all
        self.encoder = SMARTDecoder( # the network: map encoder + autoregressive agent decoder (modules/smart_decoder.py)
            dataset=config.Model.dataset, # source dataset name
            input_dim=config.Model.input_dim, # coordinate dims (x, y)
            hidden_dim=config.Model.hidden_dim, # embedding width
            num_historical_steps=config.Model.num_historical_steps, # history frames given before rollout
            num_freq_bands=config.Model.num_freq_bands, # Fourier embedding frequencies
            num_heads=config.Model.num_heads, # attention heads per layer
            head_dim=config.Model.head_dim, # width of each attention head
            dropout=config.Model.dropout, # dropout rate in attention/MLP layers
            num_map_layers=config.Model.decoder.num_map_layers, # attention layers in the map encoder
            num_agent_layers=config.Model.decoder.num_agent_layers, # layers of (temporal, map->agent, agent<->agent) attention
            pl2pl_radius=config.Model.decoder.pl2pl_radius, # map tokens attend to other map tokens within this many meters
            pl2a_radius=config.Model.decoder.pl2a_radius, # agents attend to map tokens within this many meters
            a2a_radius=config.Model.decoder.a2a_radius, # agents attend to other agents within this many meters
            time_span=config.Model.decoder.time_span, # how far back (in frames) an agent's temporal attention reaches
            map_token={"traj_src": self.map_token["traj_src"]}, # map vocabulary shapes, embedded by the map encoder
            token_data=token_data, # motion vocabulary, embedded by the agent decoder
            token_size=config.Model.decoder.token_size, # motion vocabulary size (2048) = classifier output size
        )
        self.eval_timestep = 80 # number of future frames scored by minADE/minFDE (80 = 8 s)
        self.minADE = minADE(max_guesses=1, eval_timestep=self.eval_timestep) # metric: average displacement error of the single rollout
        self.minFDE = minFDE(max_guesses=1, eval_timestep=self.eval_timestep) # metric: final displacement error at eval_timestep
        self.TokenCls = TokenCls(max_guesses=1) # metric: next-token classification accuracy (val_cls_acc)

        self.test_predictions = dict() # unused
        self.cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1) # training loss: predicted vs. true next motion token
        self.map_cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1) # loss for predicting masked map tokens (only if train_map or map_pretrain)
        self.inference_token = True # validation_step: True = autoregressive rollout via self.inference, scored with minADE/minFDE
        self.rollout_num = 1 # unused (number of sampled rollouts)
        self.map_pretrain = config.Model.map_pretrain # True = train only the map token loss (pretraining stage)
        self.train_map = config.Model.train_map # True = add the map token loss to the motion token loss

    def get_trajectory_token(self):
        """Load the motion token vocabulary (2048 tokens each for 'veh', 'ped', 'cyc').

        Each token is one 0.5 s (5-frame) movement in the agent's local frame.
        """
        token_data = pickle.load(open(self.token_path, "rb"))
        self.trajectory_token = token_data["token"]  # (2048, 4, 2): box corners at the end of the chunk
        self.trajectory_token_traj = token_data["traj"]  # (2048, 6, 3): x, y, heading at each of the chunk's 6 frames (start + 5)
        self.trajectory_token_all = token_data["token_all"]  # (2048, 6, 4, 2): box corners at each of the 6 frames
        return token_data

    def init_map_token(self):
        """Load the map token vocabulary and precompute what match_token_map needs.

        Sets self.map_token with:
          traj_src:       (1024, 11, 2) token shapes, local frame starting at the origin
          sample_pt:      (1024, 3, 2) the first, middle and last points of each shape (for matching)
          traj_end_theta: (1024,) heading of each shape's final segment
        """
        self.argmin_sample_len = 3  # points per shape used for nearest-token matching
        map_token_traj = pickle.load(open(self.map_token_traj_path, "rb"))
        self.map_token = {
            "traj_src": map_token_traj["traj_src"],
        }
        # heading of the last segment (point 10 -> point 11)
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
        self.map_token["traj_end_theta"] = torch.from_numpy(traj_end_theta).to(
            torch.float
        )
        self.map_token["traj_src"] = torch.from_numpy(self.map_token["traj_src"]).to(
            torch.float
        )

    def forward(self, data: HeteroData):
        """Teacher-forced pass: score the next motion token at every step of the ground truth."""
        res = self.encoder(data)
        return res

    def inference(self, data: HeteroData):
        """Autoregressive rollout: from the history, sample tokens one at a time to generate the future."""
        res = self.encoder.inference(data)
        return res

    def maybe_autocast(self, dtype=torch.float16):
        """Mixed-precision context on GPU, no-op on CPU. Unused."""
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    def training_step(self, data, batch_idx):
        """One training step: tokenize the map, run the teacher-forced pass, return the loss.

        The loss is cross-entropy on next-token prediction. Which tokens depends on the config:
          default (map_pretrain=False, train_map=False): motion tokens only
          train_map=True:                                motion tokens + masked map tokens
          map_pretrain=True:                             masked map tokens only
        """
        data = self.match_token_map(data)  # map polyline pieces -> map token ids
        data = self.sample_pt_pred(data)  # choose which map tokens to hide and predict
        if isinstance(data, Batch):
            # ptr[i] = index of scene i's first agent in the batch; turns per-scene AV indices into batch indices
            data["agent"]["av_index"] += data["agent"]["ptr"][:-1]
        pred = self(data)
        if not self.map_pretrain:
            if self.train_map:
                # motion token loss + map token loss
                next_token_prob = pred["next_token_prob"]
                next_token_idx_gt = pred["next_token_idx_gt"]
                next_token_eval_mask = pred["next_token_eval_mask"]
                cls_loss = self.cls_loss(
                    next_token_prob[next_token_eval_mask],
                    next_token_idx_gt[next_token_eval_mask],
                )
                map_next_token_prob = pred["map_next_token_prob"]
                map_next_token_idx_gt = pred["map_next_token_idx_gt"]
                map_next_token_eval_mask = pred["map_next_token_eval_mask"]
                map_cls_loss = self.map_cls_loss(
                    map_next_token_prob[map_next_token_eval_mask],
                    map_next_token_idx_gt[map_next_token_eval_mask],
                )
                loss = cls_loss + map_cls_loss
                self.log(
                    "train_loss",
                    loss,
                    prog_bar=True,
                    on_step=True,
                    on_epoch=True,
                    batch_size=1,
                )
                self.log(
                    "cls_loss",
                    cls_loss,
                    prog_bar=True,
                    on_step=True,
                    on_epoch=True,
                    batch_size=1,
                )
                self.log(
                    "map_cls_loss",
                    map_cls_loss,
                    prog_bar=True,
                    on_step=True,
                    on_epoch=True,
                    batch_size=1,
                )
            else:
                # default: motion token loss only
                next_token_prob = pred["next_token_prob"]  # (agents, steps, 2048) logits
                next_token_idx_gt = pred["next_token_idx_gt"]  # (agents, steps) true next token id
                next_token_eval_mask = pred["next_token_eval_mask"]  # (agents, steps) steps where prev/current/next are all valid
                cls_loss = self.cls_loss(
                    next_token_prob[next_token_eval_mask],
                    next_token_idx_gt[next_token_eval_mask],
                )
                loss = cls_loss
                self.log(
                    "train_loss",
                    loss,
                    prog_bar=True,
                    on_step=True,
                    on_epoch=True,
                    batch_size=1,
                )
                self.log(
                    "cls_loss",
                    cls_loss,
                    prog_bar=True,
                    on_step=True,
                    on_epoch=True,
                    batch_size=1,
                )
        else:
            # map pretraining: map token loss only
            map_next_token_prob = pred["map_next_token_prob"]
            map_next_token_idx_gt = pred["map_next_token_idx_gt"]
            map_next_token_eval_mask = pred["map_next_token_eval_mask"]
            map_cls_loss = self.map_cls_loss(
                map_next_token_prob[map_next_token_eval_mask],
                map_next_token_idx_gt[map_next_token_eval_mask],
            )
            loss = map_cls_loss
            self.log(
                "map_cls_loss",
                map_cls_loss,
                prog_bar=True,
                on_step=True,
                on_epoch=True,
                batch_size=1,
            )
        return loss

    def check_memory(self):
        """Print GPU and system memory use (debug helper, unused)."""
        memory_allocated = torch.cuda.memory_allocated() / 1024**2
        memory_reserved = torch.cuda.memory_reserved() / 1024**2
        memory_usage = psutil.virtual_memory().used / 1024**2

        print(
            f"CUDA Memory Allocated: {memory_allocated:.2f} MB, {memory_allocated / 1024:.2f} GB"
        )
        print(
            f"CUDA Memory Reserved: {memory_reserved:.2f} MB, {memory_reserved / 1024:.2f} GB"
        )
        print(
            f"System Memory Usage: {memory_usage:.2f} MB, {memory_usage / 1024:.2f} GB"
        )

    def validation_step(self, data, batch_idx):
        """Evaluate one batch in two ways.

        1. Teacher-forced (same pass as training): next-token loss and accuracy
           (val_cls_loss, val_cls_acc, plus map versions if the map is trained).
        2. Autoregressive rollout (self.inference): generate the future from the
           history only, then score the trajectory with val_minADE / val_minFDE.
        """
        # if data['scenario_id'][0][0] != 'ff822d94e1b029e':
        #     return
        # else:
        #     self.save_data(data)
        # if not hasattr(self, "wandb_images"):
        #     self.wandb_images = []
        # --- 1. teacher-forced token metrics (same preparation as training_step) ---
        data = self.match_token_map(data)
        data = self.sample_pt_pred(data)
        if isinstance(data, Batch):
            data["agent"]["av_index"] += data["agent"]["ptr"][:-1]
        pred = self(data)
        if not self.map_pretrain:
            if self.train_map:
                next_token_idx = pred["next_token_idx"]
                next_token_idx_gt = pred["next_token_idx_gt"]
                next_token_eval_mask = pred["next_token_eval_mask"]
                next_token_prob = pred["next_token_prob"]
                cls_loss = self.cls_loss(
                    next_token_prob[next_token_eval_mask],
                    next_token_idx_gt[next_token_eval_mask],
                )
                map_next_token_prob = pred["map_next_token_prob"]
                map_next_token_idx_gt = pred["map_next_token_idx_gt"]
                map_next_token_eval_mask = pred["map_next_token_eval_mask"]
                map_cls_loss = self.map_cls_loss(
                    map_next_token_prob[map_next_token_eval_mask],
                    map_next_token_idx_gt[map_next_token_eval_mask],
                )
                # loss = cls_loss + map_cls_loss
                loss = cls_loss + map_cls_loss
                self.TokenCls.update(
                    pred=next_token_idx[next_token_eval_mask],
                    target=next_token_idx_gt[next_token_eval_mask],
                    valid_mask=next_token_eval_mask[next_token_eval_mask],
                )
                self.log(
                    "val_cls_acc",
                    self.TokenCls,
                    prog_bar=True,
                    on_step=False,
                    on_epoch=True,
                    batch_size=1,
                    sync_dist=True,
                )
                self.log(
                    "val_cls_loss",
                    cls_loss,
                    prog_bar=True,
                    on_step=False,
                    on_epoch=True,
                    batch_size=1,
                    sync_dist=True,
                )
                self.log(
                    "val_map_cls_loss",
                    map_cls_loss,
                    prog_bar=True,
                    on_step=False,
                    on_epoch=True,
                    batch_size=1,
                    sync_dist=True,
                )
            else:
                # default: motion tokens only
                next_token_idx = pred["next_token_idx"]  # (agents, steps, 10) top-10 predicted token ids, most likely first
                next_token_idx_gt = pred["next_token_idx_gt"]
                next_token_eval_mask = pred["next_token_eval_mask"]
                next_token_prob = pred["next_token_prob"]
                cls_loss = self.cls_loss(
                    next_token_prob[next_token_eval_mask],
                    next_token_idx_gt[next_token_eval_mask],
                )
                loss = cls_loss
                # top-1 accuracy (max_guesses=1): hit if the most likely predicted token is the true one
                self.TokenCls.update(
                    pred=next_token_idx[next_token_eval_mask],
                    target=next_token_idx_gt[next_token_eval_mask],
                    valid_mask=next_token_eval_mask[next_token_eval_mask],
                )
                self.log(
                    "val_cls_acc",
                    self.TokenCls,
                    prog_bar=True,
                    on_step=False,
                    on_epoch=True,
                    batch_size=1,
                    sync_dist=True,
                )
                self.log(
                    "val_cls_loss",
                    cls_loss,
                    prog_bar=True,
                    on_step=False,
                    on_epoch=True,
                    batch_size=1,
                    sync_dist=True,
                )
        else:
            map_next_token_prob = pred["map_next_token_prob"]
            map_next_token_idx = pred["map_next_token_idx"]
            map_next_token_idx_gt = pred["map_next_token_idx_gt"]
            map_next_token_eval_mask = pred["map_next_token_eval_mask"].to(
                map_next_token_prob.device
            )
            map_cls_loss = self.map_cls_loss(
                map_next_token_prob[map_next_token_eval_mask],
                map_next_token_idx_gt[map_next_token_eval_mask],
            )
            self.TokenCls.update(
                pred=map_next_token_idx[map_next_token_eval_mask],
                target=map_next_token_idx_gt[map_next_token_eval_mask],
                valid_mask=map_next_token_eval_mask[map_next_token_eval_mask],
            )
            self.log(
                "val_map_cls_acc",
                self.TokenCls,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                batch_size=1,
                sync_dist=True,
            )
            self.log(
                "val_map_cls_loss",
                map_cls_loss,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                batch_size=1,
                sync_dist=True,
            )

        # --- 2. autoregressive rollout, scored against the ground-truth future ---
        # only agents that are observed at the last history frame are scored
        eval_mask = data["agent"]["valid_mask"][
            :, self.num_historical_steps - 1
        ]  # * (data['agent']['category'] == 3)
        if self.inference_token:
            pred = self.inference(data)
            pos_a = pred["pos_a"]  # rolled-out positions at 0.5 s token resolution (unused below)
            gt = pred["gt"]  # (agents, future_frames, 2) ground-truth future positions
            # if len(self.wandb_images) < 10:
            #     self.log_info(data, pred)
            # debug leftover: dumps this one scenario to a hard-coded /home/zxq/... path (would fail on other machines)
            if data["scenario_id"][0][0] == "cc9589317338f404":
                self.save_scene(data)
            # if data['scenario_id'][0][0] == 'ff822d94e1b029e':
            # self.save_data(data)
            # self.save_data_pred(data, pred)
            valid_mask = data["agent"]["valid_mask"][:, self.num_historical_steps :]  # which future frames have ground truth
            pred_traj = pred["pred_traj"]  # (agents, future_frames, 2) rollout at every 0.1 s frame (5 frames per sampled token)
            # next_token_idx = pred['next_token_idx'][..., None]
            # next_token_idx_gt = pred['next_token_idx_gt'][:, 2:]
            # next_token_eval_mask = pred['next_token_eval_mask'][:, 2:]
            # next_token_eval_mask[:, 1:] = False
            # self.TokenCls.update(pred=next_token_idx[next_token_eval_mask], target=next_token_idx_gt[next_token_eval_mask],
            #                      valid_mask=next_token_eval_mask[next_token_eval_mask])
            # self.log('val_inference_cls_acc', self.TokenCls, prog_bar=True, on_step=False, on_epoch=True, batch_size=1, sync_dist=True)
            eval_mask = data["agent"]["valid_mask"][:, self.num_historical_steps - 1]

            self.minADE.update(
                pred=pred_traj[eval_mask],
                target=gt[eval_mask],
                valid_mask=valid_mask[eval_mask],
            )
            self.minFDE.update(
                pred=pred_traj[eval_mask],
                target=gt[eval_mask],
                valid_mask=valid_mask[eval_mask],
            )
            print("ade: ", self.minADE.compute(), "fde: ", self.minFDE.compute())  # running averages so far this epoch

            self.log(
                "val_minADE",
                self.minADE,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                batch_size=1,
            )
            self.log(
                "val_minFDE",
                self.minFDE,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                batch_size=1,
            )

    def on_validation_epoch_end(self):
        """Upload GT-vs-prediction plots to wandb, if any were collected (the code that collects them is commented out)."""
        if hasattr(self, "wandb_images") and self.wandb_images:
            wandb_imgs = [
                wandb.Image(fig, caption=f"Scenario {scenario_id} - GT vs. Pred")
                for scenario_id, fig in self.wandb_images
            ]

            wandb.log({"Visulization GT vs. Pred": wandb_imgs})

            self.wandb_images = []

    def save_data_pred(
        self,
        data,
        pred,
        data_filename="data.pkl",
        pred_filename="pred.pkl",
        save_dir="/home/zxq/ws/SMART/waymax_submission/0313_pre",
    ):
        """Pickle a batch and its predictions for offline inspection (debug helper; only referenced in comments)."""
        save_dir = os.path.join(save_dir, f"{data['scenario_id'][0][0]}")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        data_path = os.path.join(save_dir, data_filename)
        with open(data_path, "wb") as f:
            pickle.dump(data, f)
        print(f"Data saved to {data_path}")

        pred_path = os.path.join(save_dir, pred_filename)
        with open(pred_path, "wb") as f:
            pickle.dump(pred, f)
        print(f"Data saved to {pred_path}")

    def save_scene(
        self,
        data,
        data_filename="scene_rep.pkl",
        save_dir="/home/zxq/ws/UniTraj/unitraj/models/smart/scene_rep_compare/unitraj",
    ):
        """Pickle a batch's scene to save_dir/<scenario_id>/ (debug helper, called once in validation_step)."""
        save_dir = os.path.join(save_dir, f"{data['scenario_id'][0][0]}")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        data_path = os.path.join(save_dir, data_filename)
        with open(data_path, "wb") as f:
            pickle.dump(data, f)

        print(f"Data saved to {data_path}")

    def save_data(
        self,
        data,
        pred,
        data_filename="data.pkl",
        pred_filename="pred.pkl",
        save_dir="/home/zxq/ws/SMART/waymax_submission/unitraj",
    ):
        """Pickle a batch (debug helper; `pred` is ignored; only referenced in comments)."""
        # def save_data(self, data, data_filename="scene_rep_new.pkl", save_dir="/home/zxq/ws/UniTraj/unitraj/models/smart/scene_rep_compare/unitraj"):
        save_dir = os.path.join(save_dir, f"{data['scenario_id'][0][0]}")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        data_path = os.path.join(save_dir, data_filename)
        with open(data_path, "wb") as f:
            pickle.dump(data, f)

        print(f"Data saved to {data_path}")

    # def save_traj(self, pred, target, pred_filename="pred.pkl", target_filename="target.pkl", save_dir="/home/zxq/ws/UniTraj/waymax_sub/test"):
    def save_traj(
        self,
        pred,
        target,
        pred_filename="pred.pkl",
        target_filename="target.pkl",
        save_dir="/home/zxq/ws/SMART/presentation/debug",
    ):
        """Pickle predicted and target trajectories (debug helper, unused)."""
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        pred_path = os.path.join(save_dir, pred_filename)
        target_path = os.path.join(save_dir, target_filename)
        with open(pred_path, "wb") as f:
            pickle.dump(pred, f)

        with open(target_path, "wb") as f:
            pickle.dump(target, f)
        print(f"Pred saved to {pred_path}")
        print(f"Target saved to {target_path}")

    def on_validation_start(self):
        """Reset per-validation buffers (Lightning hook). None of these are read anywhere."""
        self.gt = []
        self.pred = []
        self.scenario_rollouts = []
        self.batch_metric = defaultdict(list)

    def configure_optimizers(self):
        """AdamW with linear warmup, then cosine decay to 0 over total_steps.

        Lightning steps this scheduler once per epoch (the default), so current_step
        counts epochs. Past total_steps the cosine rises again, since nothing clamps it.
        """
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)

        def lr_lambda(current_step):
            # returns a multiplier on self.lr
            if current_step + 1 < self.warmup_steps:
                return float(current_step + 1) / float(max(1, self.warmup_steps))
            return max(
                0.0,
                0.5
                * (
                    1.0
                    + math.cos(
                        math.pi
                        * (current_step - self.warmup_steps)
                        / float(max(1, self.total_steps - self.warmup_steps))
                    )
                ),
            )

        lr_scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return [optimizer], [lr_scheduler]

    def load_params_from_file(self, filename, logger, to_cpu=False):
        """Load weights from a checkpoint, skipping keys that are missing or have a different shape.

        Returns (iteration, epoch) stored in the checkpoint. Unused by train.py,
        which resumes through Lightning's ckpt_path instead.
        """
        if not os.path.isfile(filename):
            raise FileNotFoundError

        logger.info(
            "==> Loading parameters from checkpoint %s to %s"
            % (filename, "CPU" if to_cpu else "GPU")
        )
        loc_type = torch.device("cpu") if to_cpu else None
        checkpoint = torch.load(filename, map_location=loc_type)
        model_state_disk = checkpoint["state_dict"]

        version = checkpoint.get("version", None)
        if version is not None:
            logger.info("==> Checkpoint trained from version: %s" % version)

        logger.info(f"The number of disk ckpt keys: {len(model_state_disk)}")
        model_state = self.state_dict()
        model_state_disk_filter = {}
        for key, val in model_state_disk.items():
            if (
                key in model_state
                and model_state_disk[key].shape == model_state[key].shape
            ):
                model_state_disk_filter[key] = val
            else:
                if key not in model_state:
                    print(
                        f"Ignore key in disk (not found in model): {key}, shape={val.shape}"
                    )
                else:
                    print(
                        f"Ignore key in disk (shape does not match): {key}, load_shape={val.shape}, model_shape={model_state[key].shape}"
                    )

        model_state_disk = model_state_disk_filter

        missing_keys, unexpected_keys = self.load_state_dict(
            model_state_disk, strict=False
        )

        logger.info(f"Missing keys: {missing_keys}")
        logger.info(f"The number of missing keys: {len(missing_keys)}")
        logger.info(f"The number of unexpected keys: {len(unexpected_keys)}")
        logger.info("==> Done (total keys %d)" % (len(model_state)))

        epoch = checkpoint.get("epoch", -1)
        it = checkpoint.get("it", 0.0)

        return it, epoch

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
        traj_pos_local = torch.bmm(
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
