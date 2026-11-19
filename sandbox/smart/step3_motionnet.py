import contextlib
import io
import pickle
import warnings
from types import SimpleNamespace
from typing import Dict, Mapping, Optional

import psutil
import torch
import torch.nn as nn
from torch_cluster import radius, radius_graph
from torch_geometric.data import Batch, HeteroData
from torch_geometric.utils import dense_to_sparse, subgraph

from step1_tokenization import init_map_token, match_token_map, quiet_stderr, sample_pt_pred
from step2_roadnet import SMARTMapDecoder, load_batch  # also puts unitraj on sys.path

# hide the "Cannot import ... cuda" print and the macOS objc lines while these load
with contextlib.redirect_stdout(io.StringIO()), quiet_stderr():
    from unitraj.models.smart.layers import MLPLayer
    from unitraj.models.smart.layers.attention_layer import AttentionLayer
    from unitraj.models.smart.layers.fourier_embedding import FourierEmbedding, MLPEmbedding
    from unitraj.models.smart.smart_utils import angle_between_2d_vectors, weight_init, wrap_angle

# ---- MotionNet ----
# pulled from unitraj/models/smart/modules/smart_decoder.py:276-839 (SMARTAgentDecoder, __init__ through forward;
# inference (840-1104, the autoregressive rollout) and save_data_debug are not included)
class SMARTAgentDecoder(nn.Module):

    def __init__(
        self,
        dataset: str,
        input_dim: int,
        hidden_dim: int,
        num_historical_steps: int,
        time_span: Optional[int],
        pl2a_radius: float,
        a2a_radius: float,
        num_freq_bands: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dropout: float,
        token_data: Dict,
        token_size=512,
    ) -> None:
        super(SMARTAgentDecoder, self).__init__()
        self.dataset = dataset
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_historical_steps = num_historical_steps
        self.time_span = time_span if time_span is not None else num_historical_steps
        self.pl2a_radius = pl2a_radius
        self.a2a_radius = a2a_radius
        self.num_freq_bands = num_freq_bands
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = dropout

        input_dim_x_a = 2
        input_dim_r_t = 4
        input_dim_r_pt2a = 3
        input_dim_r_a2a = 3
        input_dim_token = 8

        self.type_a_emb = nn.Embedding(4, hidden_dim)
        self.shape_emb = MLPLayer(3, hidden_dim, hidden_dim)

        self.x_a_emb = FourierEmbedding(
            input_dim=input_dim_x_a,
            hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands,
        )
        self.r_t_emb = FourierEmbedding(
            input_dim=input_dim_r_t,
            hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands,
        )
        self.r_pt2a_emb = FourierEmbedding(
            input_dim=input_dim_r_pt2a,
            hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands,
        )
        self.r_a2a_emb = FourierEmbedding(
            input_dim=input_dim_r_a2a,
            hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands,
        )
        self.token_emb_veh = MLPEmbedding(
            input_dim=input_dim_token, hidden_dim=hidden_dim
        )
        self.token_emb_ped = MLPEmbedding(
            input_dim=input_dim_token, hidden_dim=hidden_dim
        )
        self.token_emb_cyc = MLPEmbedding(
            input_dim=input_dim_token, hidden_dim=hidden_dim
        )
        self.fusion_emb = MLPEmbedding(
            input_dim=self.hidden_dim * 2, hidden_dim=self.hidden_dim
        )

        self.t_attn_layers = nn.ModuleList(
            [
                AttentionLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    dropout=dropout,
                    bipartite=False,
                    has_pos_emb=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.pt2a_attn_layers = nn.ModuleList(
            [
                AttentionLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    dropout=dropout,
                    bipartite=True,
                    has_pos_emb=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.a2a_attn_layers = nn.ModuleList(
            [
                AttentionLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    dropout=dropout,
                    bipartite=False,
                    has_pos_emb=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.token_size = token_size
        self.token_predict_head = MLPLayer(
            input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=self.token_size
        )
        self.trajectory_token = token_data["token"]
        self.trajectory_token_traj = token_data["traj"]
        self.trajectory_token_all = token_data["token_all"]
        self.apply(weight_init)
        self.shift = 5
        self.beam_size = 100
        self.hist_mask = True

    def transform_rel(self, token_traj, prev_pos, prev_heading=None):
        if prev_heading is None:
            diff_xy = prev_pos[:, :, -1, :] - prev_pos[:, :, -2, :]
            prev_heading = torch.arctan2(diff_xy[:, :, 1], diff_xy[:, :, 0])

        num_agent, num_step, traj_num, traj_dim = token_traj.shape
        cos, sin = prev_heading.cos(), prev_heading.sin()
        rot_mat = torch.zeros((num_agent, num_step, 2, 2), device=prev_heading.device)
        rot_mat[:, :, 0, 0] = cos
        rot_mat[:, :, 0, 1] = -sin
        rot_mat[:, :, 1, 0] = sin
        rot_mat[:, :, 1, 1] = cos
        agent_diff_rel = torch.bmm(
            token_traj.view(-1, traj_num, 2), rot_mat.view(-1, 2, 2)
        ).view(num_agent, num_step, traj_num, traj_dim)
        agent_pred_rel = agent_diff_rel + prev_pos[:, :, -1:, :]
        return agent_pred_rel

    def agent_token_embedding(
        self,
        data,
        agent_category,
        agent_token_index,
        pos_a,
        head_vector_a,
        inference=False,
    ):
        num_agent, num_step, traj_dim = pos_a.shape
        motion_vector_a = torch.cat(
            [
                pos_a.new_zeros(data["agent"]["num_nodes"], 1, self.input_dim),
                pos_a[:, 1:] - pos_a[:, :-1],
            ],
            dim=1,
        )

        agent_type = data["agent"]["type"]
        veh_mask = agent_type == 0  # * agent_category==3
        cyc_mask = agent_type == 2  # * agent_category==3
        ped_mask = agent_type == 1  # * agent_category==3
        trajectory_token_veh = (
            torch.from_numpy(self.trajectory_token["veh"])
            .clone()
            .to(pos_a.device)
            .to(torch.float)
        )
        self.agent_token_emb_veh = self.token_emb_veh(
            trajectory_token_veh.view(trajectory_token_veh.shape[0], -1)
        )
        trajectory_token_ped = (
            torch.from_numpy(self.trajectory_token["ped"])
            .clone()
            .to(pos_a.device)
            .to(torch.float)
        )
        self.agent_token_emb_ped = self.token_emb_ped(
            trajectory_token_ped.view(trajectory_token_ped.shape[0], -1)
        )
        trajectory_token_cyc = (
            torch.from_numpy(self.trajectory_token["cyc"])
            .clone()
            .to(pos_a.device)
            .to(torch.float)
        )
        self.agent_token_emb_cyc = self.token_emb_cyc(
            trajectory_token_cyc.view(trajectory_token_cyc.shape[0], -1)
        )

        if inference:
            agent_token_traj_all = torch.zeros(
                (num_agent, self.token_size, self.shift + 1, 4, 2), device=pos_a.device
            )
            trajectory_token_all_veh = (
                torch.from_numpy(self.trajectory_token_all["veh"])
                .clone()
                .to(pos_a.device)
                .to(torch.float)
            )
            trajectory_token_all_ped = (
                torch.from_numpy(self.trajectory_token_all["ped"])
                .clone()
                .to(pos_a.device)
                .to(torch.float)
            )
            trajectory_token_all_cyc = (
                torch.from_numpy(self.trajectory_token_all["cyc"])
                .clone()
                .to(pos_a.device)
                .to(torch.float)
            )
            agent_token_traj_all[veh_mask] = torch.cat(
                [
                    trajectory_token_all_veh[:, : self.shift],
                    trajectory_token_veh[:, None, ...],
                ],
                dim=1,
            )
            agent_token_traj_all[ped_mask] = torch.cat(
                [
                    trajectory_token_all_ped[:, : self.shift],
                    trajectory_token_ped[:, None, ...],
                ],
                dim=1,
            )
            agent_token_traj_all[cyc_mask] = torch.cat(
                [
                    trajectory_token_all_cyc[:, : self.shift],
                    trajectory_token_cyc[:, None, ...],
                ],
                dim=1,
            )

        agent_token_emb = torch.zeros(
            (num_agent, num_step, self.hidden_dim), device=pos_a.device
        )
        agent_token_emb[veh_mask] = self.agent_token_emb_veh[
            agent_token_index[veh_mask]
        ]
        agent_token_emb[ped_mask] = self.agent_token_emb_ped[
            agent_token_index[ped_mask]
        ]
        agent_token_emb[cyc_mask] = self.agent_token_emb_cyc[
            agent_token_index[cyc_mask]
        ]

        agent_token_traj = torch.zeros(
            (num_agent, num_step, self.token_size, 4, 2), device=pos_a.device
        )
        agent_token_traj[veh_mask] = trajectory_token_veh
        agent_token_traj[ped_mask] = trajectory_token_ped
        agent_token_traj[cyc_mask] = trajectory_token_cyc

        vel = data["agent"]["token_velocity"]

        categorical_embs = [
            self.type_a_emb(data["agent"]["type"].long()).repeat_interleave(
                repeats=num_step, dim=0
            ),
            self.shape_emb(
                data["agent"]["shape"][:, self.num_historical_steps - 1, :]
            ).repeat_interleave(repeats=num_step, dim=0),
        ]
        feature_a = torch.stack(
            [
                torch.norm(motion_vector_a[:, :, :2], p=2, dim=-1),
                angle_between_2d_vectors(
                    ctr_vector=head_vector_a, nbr_vector=motion_vector_a[:, :, :2]
                ),
            ],
            dim=-1,
        )

        x_a = self.x_a_emb(
            continuous_inputs=feature_a.view(-1, feature_a.size(-1)),
            categorical_embs=categorical_embs,
        )
        x_a = x_a.view(-1, num_step, self.hidden_dim)

        feat_a = torch.cat((agent_token_emb, x_a), dim=-1)
        feat_a = self.fusion_emb(feat_a)

        if inference:
            return (
                feat_a,
                agent_token_traj,
                agent_token_traj_all,
                agent_token_emb,
                categorical_embs,
            )
        else:
            return feat_a, agent_token_traj

    # def agent_predict_next(self, data, agent_category, feat_a):
    #     num_agent, num_step, traj_dim = data['agent']['token_pos'].shape
    #     agent_type = data['agent']['type']
    #     veh_mask = (agent_type == 0)  # * agent_category==3
    #     cyc_mask = (agent_type == 2)  # * agent_category==3
    #     ped_mask = (agent_type == 1)  # * agent_category==3
    #     token_res = torch.zeros((num_agent, num_step, self.token_size), device=agent_category.device)
    #     token_res[veh_mask] = self.token_predict_head(feat_a[veh_mask])
    #     token_res[cyc_mask] = self.token_predict_cyc_head(feat_a[cyc_mask])
    #     token_res[ped_mask] = self.token_predict_walker_head(feat_a[ped_mask])
    #     return token_res

    # def agent_predict_next_inf(self, data, agent_category, feat_a):
    #     num_agent, traj_dim = feat_a.shape
    #     agent_type = data['agent']['type']

    #     veh_mask = (agent_type == 0)  # * agent_category==3
    #     cyc_mask = (agent_type == 2)  # * agent_category==3
    #     ped_mask = (agent_type == 1)  # * agent_category==3

    #     token_res = torch.zeros((num_agent, self.token_size), device=agent_category.device)
    #     token_res[veh_mask] = self.token_predict_head(feat_a[veh_mask])
    #     token_res[cyc_mask] = self.token_predict_cyc_head(feat_a[cyc_mask])
    #     token_res[ped_mask] = self.token_predict_walker_head(feat_a[ped_mask])

    #     return token_res

    def build_temporal_edge(
        self, pos_a, head_a, head_vector_a, num_agent, mask, inference_mask=None
    ):
        """
        Connects the same agent at different moments, stores the agent's own past
        """
        pos_t = pos_a.reshape(-1, self.input_dim)
        head_t = head_a.reshape(-1)
        head_vector_t = head_vector_a.reshape(-1, 2)
        hist_mask = mask.clone()

        if self.hist_mask and self.training:
            hist_mask[
                torch.arange(mask.shape[0]).unsqueeze(1),
                torch.randint(0, mask.shape[1], (num_agent, 10)),
            ] = False
            mask_t = hist_mask.unsqueeze(2) & hist_mask.unsqueeze(1)
        elif inference_mask is not None:
            mask_t = hist_mask.unsqueeze(2) & inference_mask.unsqueeze(1)
        else:
            mask_t = hist_mask.unsqueeze(2) & hist_mask.unsqueeze(1)

        edge_index_t = dense_to_sparse(mask_t)[0]
        edge_index_t = edge_index_t[:, edge_index_t[1] > edge_index_t[0]]
        edge_index_t = edge_index_t[
            :, edge_index_t[1] - edge_index_t[0] <= self.time_span / self.shift
        ]
        rel_pos_t = pos_t[edge_index_t[0]] - pos_t[edge_index_t[1]]
        rel_head_t = wrap_angle(head_t[edge_index_t[0]] - head_t[edge_index_t[1]])
        r_t = torch.stack(
            [
                torch.norm(rel_pos_t[:, :2], p=2, dim=-1),
                angle_between_2d_vectors(
                    ctr_vector=head_vector_t[edge_index_t[1]],
                    nbr_vector=rel_pos_t[:, :2],
                ),
                rel_head_t,
                edge_index_t[0] - edge_index_t[1],
            ],
            dim=-1,
        )
        r_t = self.r_t_emb(continuous_inputs=r_t, categorical_embs=None)
        return edge_index_t, r_t

    def build_interaction_edge(self, pos_a, head_a, head_vector_a, batch_s, mask_s):
        """
        Connects agents within a2a_radius of reach other at the same step and same scene
        """
        pos_s = pos_a.transpose(0, 1).reshape(-1, self.input_dim)
        head_s = head_a.transpose(0, 1).reshape(-1)
        head_vector_s = head_vector_a.transpose(0, 1).reshape(-1, 2)
        edge_index_a2a = radius_graph(
            x=pos_s[:, :2],
            r=self.a2a_radius,
            batch=batch_s,
            loop=False,
            max_num_neighbors=300,
        )
        edge_index_a2a = subgraph(subset=mask_s, edge_index=edge_index_a2a)[0] # who attends to whom
        rel_pos_a2a = pos_s[edge_index_a2a[0]] - pos_s[edge_index_a2a[1]]
        rel_head_a2a = wrap_angle(head_s[edge_index_a2a[0]] - head_s[edge_index_a2a[1]])
        r_a2a = torch.stack(
            [
                torch.norm(rel_pos_a2a[:, :2], p=2, dim=-1),
                angle_between_2d_vectors(
                    ctr_vector=head_vector_s[edge_index_a2a[1]],
                    nbr_vector=rel_pos_a2a[:, :2],
                ),
                rel_head_a2a,
            ],
            dim=-1,
        )
        r_a2a = self.r_a2a_emb(continuous_inputs=r_a2a, categorical_embs=None) # fourier embedding of relative distance, direction and heading
        return edge_index_a2a, r_a2a

    def build_map2agent_edge(
        self,
        data,
        num_step,
        agent_category,
        pos_a,
        head_a,
        head_vector_a,
        mask,
        batch_s,
        batch_pl,
    ):
        """
        Connects each agent to the map pieces near it at every step. Used to let agents read RoadNet map features.
        """
        mask_pl2a = mask.clone()
        mask_pl2a = mask_pl2a.transpose(0, 1).reshape(-1)
        pos_s = pos_a.transpose(0, 1).reshape(-1, self.input_dim)
        head_s = head_a.transpose(0, 1).reshape(-1)
        head_vector_s = head_vector_a.transpose(0, 1).reshape(-1, 2)
        pos_pl = data["pt_token"]["position"][:, : self.input_dim].contiguous()
        orient_pl = data["pt_token"]["orientation"].contiguous()
        pos_pl = pos_pl.repeat(num_step, 1)
        orient_pl = orient_pl.repeat(num_step)
        edge_index_pl2a = radius(
            x=pos_s[:, :2],
            y=pos_pl[:, :2],
            r=self.pl2a_radius,
            batch_x=batch_s,
            batch_y=batch_pl,
            max_num_neighbors=300,
        )
        edge_index_pl2a = edge_index_pl2a[:, mask_pl2a[edge_index_pl2a[1]]]
        rel_pos_pl2a = pos_pl[edge_index_pl2a[0]] - pos_s[edge_index_pl2a[1]]
        rel_orient_pl2a = wrap_angle(
            orient_pl[edge_index_pl2a[0]] - head_s[edge_index_pl2a[1]]
        )
        r_pl2a = torch.stack(
            [
                torch.norm(rel_pos_pl2a[:, :2], p=2, dim=-1),
                angle_between_2d_vectors(
                    ctr_vector=head_vector_s[edge_index_pl2a[1]],
                    nbr_vector=rel_pos_pl2a[:, :2],
                ),
                rel_orient_pl2a,
            ],
            dim=-1,
        )
        r_pl2a = self.r_pt2a_emb(continuous_inputs=r_pl2a, categorical_embs=None)
        return edge_index_pl2a, r_pl2a

    def check_memory(self):
        num_gpus = torch.cuda.device_count()

        for i in range(num_gpus):
            memory_allocated = torch.cuda.memory_allocated(i) / 1024**2  # 单位MB
            memory_reserved = torch.cuda.memory_reserved(i) / 1024**2  # 单位MB
            memory_usage = psutil.virtual_memory().used / 1024**2  # 系统内存

            print(f"GPU {i}:")
            print(
                f"  CUDA Memory Allocated: {memory_allocated:.2f} MB, {memory_allocated / 1024:.2f} GB"
            )
            print(
                f"  CUDA Memory Reserved: {memory_reserved:.2f} MB, {memory_reserved / 1024:.2f} GB"
            )
            print(
                f"  System Memory Usage: {memory_usage:.2f} MB, {memory_usage / 1024:.2f} GB"
            )

    def forward(
        self, data: HeteroData, map_enc: Mapping[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        pos_a = data["agent"]["token_pos"]
        head_a = data["agent"]["token_heading"]
        head_vector_a = torch.stack([head_a.cos(), head_a.sin()], dim=-1)
        num_agent, num_step, traj_dim = pos_a.shape
        agent_category = data["agent"]["category"]
        agent_token_index = data["agent"]["token_idx"]
        feat_a, agent_token_traj = self.agent_token_embedding(
            data, agent_category, agent_token_index, pos_a, head_vector_a
        )

        agent_valid_mask = data["agent"]["agent_valid_mask"].clone()
        # eval_mask = data['agent']['valid_mask'][:, self.num_historical_steps - 1]
        # agent_valid_mask[~eval_mask] = False
        mask = agent_valid_mask
        edge_index_t, r_t = self.build_temporal_edge(
            pos_a, head_a, head_vector_a, num_agent, mask
        )

        if isinstance(data, Batch): # Batch is a subclass of HeteroData, several scenes merged into a graph
            batch_s = torch.cat(
                [data["agent"]["batch"] + data.num_graphs * t for t in range(num_step)],
                dim=0,
            )
            batch_pl = torch.cat(
                [
                    data["pt_token"]["batch"] + data.num_graphs * t
                    for t in range(num_step)
                ],
                dim=0,
            )
        else:
            batch_s = torch.arange(num_step, device=pos_a.device).repeat_interleave(
                data["agent"]["num_nodes"]
            )
            batch_pl = torch.arange(num_step, device=pos_a.device).repeat_interleave(
                data["pt_token"]["num_nodes"]
            )

        mask_s = mask.transpose(0, 1).reshape(-1) # whether each agent is valid at each step
        edge_index_a2a, r_a2a = self.build_interaction_edge(
            pos_a, head_a, head_vector_a, batch_s, mask_s
        )
        mask[agent_category != 3] = False
        edge_index_pl2a, r_pl2a = self.build_map2agent_edge(
            data,
            num_step,
            agent_category,
            pos_a,
            head_a,
            head_vector_a,
            mask,
            batch_s,
            batch_pl,
        )

        # MotionNet main body: 6 layers each running three attentions in fixed order
        # why 6? stacking layers lets info travel further
        for i in range(self.num_layers):
            feat_a = feat_a.reshape(-1, self.hidden_dim) # flatten agent by agent
            feat_a = self.t_attn_layers[i](feat_a, r_t, edge_index_t) # each agent's step reads its own earlier steps
            feat_a = ( # switch to step by step
                feat_a.reshape(-1, num_step, self.hidden_dim)
                .transpose(0, 1)
                .reshape(-1, self.hidden_dim)
            )
            feat_a = self.pt2a_attn_layers[i]( # map -> agent attention: each agent at each step knows the road around it
                (
                    map_enc["x_pt"]
                    .repeat_interleave(repeats=num_step, dim=0)
                    .reshape(-1, num_step, self.hidden_dim)
                    .transpose(0, 1)
                    .reshape(-1, self.hidden_dim),
                    feat_a,
                ),
                r_pl2a,
                edge_index_pl2a,
            )
            feat_a = self.a2a_attn_layers[i](feat_a, r_a2a, edge_index_a2a) # each agent reads the nearby agents at the same moment
            feat_a = feat_a.reshape(num_step, -1, self.hidden_dim).transpose(0, 1)

        # package the results
        num_agent, num_step, hidden_dim, traj_num, traj_dim = agent_token_traj.shape
        next_token_prob = self.token_predict_head(feat_a) # actual prediction
        next_token_prob_softmax = torch.softmax(next_token_prob, dim=-1)
        _, next_token_idx = torch.topk(next_token_prob_softmax, k=10, dim=-1)

        next_token_index_gt = agent_token_index.roll(shifts=-1, dims=1) # next-token prediction
        next_token_eval_mask = mask.clone()
        next_token_eval_mask = ( # decides which steps count in the loss: if current, next, and previous is valid
            next_token_eval_mask
            * next_token_eval_mask.roll(shifts=-1, dims=1)
            * next_token_eval_mask.roll(shifts=1, dims=1)
        )
        next_token_eval_mask[:, -1] = False

        return {
            "x_a": feat_a, # final agent features
            "next_token_idx": next_token_idx,
            "next_token_prob": next_token_prob,
            "next_token_idx_gt": next_token_index_gt,
            "next_token_eval_mask": next_token_eval_mask,
        }



def main():
    """One training step of SMART: map tokens -> RoadNet -> MotionNet -> next-motion-token loss.
    The weights are untrained, so only shapes (and that gradients flow) are meaningful."""
    torch.manual_seed(0)
    with contextlib.redirect_stdout(io.StringIO()), quiet_stderr():
        cfg, data = load_batch()  # agent tokens (token_idx, token_pos, ...) were already made by the dataset pipeline (step 1)

    # ==================== MAP TOKENIZATION (same as step 2) ====================
    map_self = SimpleNamespace(noise=True, map_token_traj_path="models/smart/tokens/map_traj_token5.pkl")
    init_map_token(map_self)
    data = match_token_map(map_self, data)
    data = sample_pt_pred(map_self, data)
    # ==================== END MAP TOKENIZATION ====================

    # ==================== BUILD THE TWO NETWORKS (same arguments as SMART.__init__ -> SMARTDecoder.__init__) ====================
    token_data = pickle.load(open("models/smart/tokens/cluster_frame_5_2048.pkl", "rb"))  # motion vocabulary (SMART.get_trajectory_token)
    road_net = SMARTMapDecoder(
        dataset=cfg.Model.dataset,
        input_dim=cfg.Model.input_dim,
        hidden_dim=cfg.Model.hidden_dim,
        num_historical_steps=cfg.Model.num_historical_steps,
        pl2pl_radius=cfg.Model.decoder.pl2pl_radius,
        num_freq_bands=cfg.Model.num_freq_bands,
        num_layers=cfg.Model.decoder.num_map_layers,
        num_heads=cfg.Model.num_heads,
        head_dim=cfg.Model.head_dim,
        dropout=cfg.Model.dropout,
        map_token={"traj_src": map_self.map_token["traj_src"]},
    )
    motion_net = SMARTAgentDecoder(
        dataset=cfg.Model.dataset,
        input_dim=cfg.Model.input_dim,
        hidden_dim=cfg.Model.hidden_dim,
        num_historical_steps=cfg.Model.num_historical_steps,
        time_span=cfg.Model.decoder.time_span,
        pl2a_radius=cfg.Model.decoder.pl2a_radius,
        a2a_radius=cfg.Model.decoder.a2a_radius,
        num_freq_bands=cfg.Model.num_freq_bands,
        num_layers=cfg.Model.decoder.num_agent_layers,
        num_heads=cfg.Model.num_heads,
        head_dim=cfg.Model.head_dim,
        dropout=cfg.Model.dropout,
        token_size=cfg.Model.decoder.token_size,
        token_data=token_data,
    )
    # train doesn't actually train, it sets the mode flag
    road_net.train()
    motion_net.train()  # training mode: dropout on, and build_temporal_edge randomly hides 10 history steps per agent
    # ==================== END BUILD ====================

    # ==================== FORWARD (SMARTDecoder.forward, smart_decoder.py:80-83) ====================
    map_enc = road_net(data)  # x_pt: one feature per map token
    agent_enc = motion_net(data, map_enc)  # agents attend over time, to the map, and to each other
    pred = {**map_enc, **agent_enc} # next token prediction from 1 iteration
    # ==================== END FORWARD ====================

    # ==================== LOSS (SMART.training_step default branch, smart.py) ====================
    cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
    mask = pred["next_token_eval_mask"]  # steps where the previous, current and next token are all valid
    loss = cls_loss(pred["next_token_prob"][mask], pred["next_token_idx_gt"][mask])
    loss.backward()  # one loss trains both networks: RoadNet only learns through MotionNet here
    # ==================== END LOSS ====================

    print("agent tokens         ", tuple(data["agent"]["token_idx"].shape), "(agents, token steps)")
    print("x_pt (from RoadNet)  ", tuple(pred["x_pt"].shape), "(map tokens, hidden_dim)")
    print("x_a                  ", tuple(pred["x_a"].shape), "(agents, token steps, hidden_dim)")
    print("next-token logits    ", tuple(pred["next_token_prob"].shape), "(agents, token steps, vocabulary)")
    print("steps in the loss    ", mask.sum().item())
    print("loss                 ", round(loss.item(), 3))
    print("RoadNet got gradients", road_net.token_emb.mlp[0].weight.grad is not None)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
