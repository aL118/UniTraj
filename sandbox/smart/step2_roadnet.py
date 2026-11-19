import contextlib
import io
import os
import sys
import warnings
from types import SimpleNamespace
from typing import Dict

import torch
import torch.nn as nn
from torch_cluster import radius_graph
from torch_geometric.data import Batch, HeteroData
from torch_geometric.utils import subgraph

from step1_tokenization import init_map_token, match_token_map, quiet_stderr, sample_pt_pred, tokenize_map

# like train.py: unitraj's imports resolve from inside unitraj/
UNITRAJ_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../unitraj")
sys.path.insert(0, UNITRAJ_DIR)

# hide the "Cannot import ... cuda" print and the macOS objc lines while these load
with contextlib.redirect_stdout(io.StringIO()), quiet_stderr():
    from unitraj.models.smart.layers import MLPLayer
    from unitraj.models.smart.layers.attention_layer import AttentionLayer
    from unitraj.models.smart.layers.fourier_embedding import FourierEmbedding, MLPEmbedding
    from unitraj.models.smart.smart_utils import angle_between_2d_vectors, weight_init, wrap_angle

# ---- RoadNet ----
# pulled from unitraj/models/smart/modules/smart_decoder.py:95-252 (SMARTMapDecoder)
class SMARTMapDecoder(nn.Module):

    def __init__(
        self,
        dataset: str,
        input_dim: int,
        hidden_dim: int,
        num_historical_steps: int,
        pl2pl_radius: float,
        num_freq_bands: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dropout: float,
        map_token,
    ) -> None:
        super(SMARTMapDecoder, self).__init__()
        self.dataset = dataset
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_historical_steps = num_historical_steps
        self.pl2pl_radius = pl2pl_radius
        self.num_freq_bands = num_freq_bands
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = dropout

        if input_dim == 2:
            input_dim_r_pt2pt = 3
        elif input_dim == 3:
            input_dim_r_pt2pt = 4
        else:
            raise ValueError("{} is not a valid dimension".format(input_dim))

        # Embedding is a learnable lookup table with N rows where each rows is vector of length hidden_dim
        # embeds category lables (line type, polygon type, light state) of each map piece
        self.type_pt_emb = nn.Embedding(20, hidden_dim)
        # self.side_pt_emb = nn.Embedding(4, hidden_dim)
        self.polygon_type_emb = nn.Embedding(4, hidden_dim)
        self.light_pl_emb = nn.Embedding(4, hidden_dim)

        # encodes how each pair of nearby map pieces is positioned relative to each other
        self.r_pt2pt_emb = FourierEmbedding(
            input_dim=input_dim_r_pt2pt,
            hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands,
        )

        # RoadNet's main body: 3 stacked graph-attention layers in which each map piece updates its features
        # using its neighboards 3 hops away
        self.pt2pt_layers = nn.ModuleList(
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
        self.token_size = 1024
        # outputs the classification over token vocabulary
        # token_emb turns token shapes into features at the input
        self.token_predict_head = MLPLayer(
            input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=self.token_size
        )
        input_dim_token = 22
        # maps each vocabulary shape's 22 numbers into hidden_dim
        # token_predict_head turns features back into token scores at the output
        self.token_emb = MLPEmbedding(input_dim=input_dim_token, hidden_dim=hidden_dim)
        self.map_token = map_token
        self.apply(weight_init)
        self.mask_pt = False

    def maybe_autocast(self, dtype=torch.float32):
        return torch.cuda.amp.autocast(dtype=dtype)

    def forward(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        pt_valid_mask = data["pt_token"]["pt_valid_mask"]
        pt_pred_mask = data["pt_token"]["pt_pred_mask"]
        pt_target_mask = data["pt_token"]["pt_target_mask"]
        mask_s = pt_valid_mask

        pos_pt = data["pt_token"]["position"][:, : self.input_dim].contiguous() # keeps tensor values in one block of memory
        orient_pt = data["pt_token"]["orientation"].contiguous()
        orient_vector_pt = torch.stack([orient_pt.cos(), orient_pt.sin()], dim=-1)
        token_sample_pt = self.map_token["traj_src"].to(pos_pt.device).to(torch.float)
        # decoder embeds every vocabulary shape with a learned MLP
        pt_token_emb_src = self.token_emb(
            token_sample_pt.view(token_sample_pt.shape[0], -1)
        )
        # gives each map piece the embedding of the matched token
        pt_token_emb = pt_token_emb_src[data["pt_token"]["token_idx"]]

        if self.input_dim == 2:
            x_pt = pt_token_emb
        elif self.input_dim == 3:
            x_pt = pt_token_emb
        else:
            raise ValueError("{} is not a valid dimension".format(self.input_dim))

        token2pl = data[("pt_token", "to", "map_polygon")]["edge_index"]
        token_light_type = data["map_polygon"]["light_type"][token2pl[1]]
        # x_pt_categorical_embs = [self.polygon_type_emb(data['pt_token']['pl_type'].long())]
        x_pt_categorical_embs = [
            self.type_pt_emb(data["pt_token"]["type"].long()),
            self.polygon_type_emb(data["pt_token"]["pl_type"].long()),
            self.light_pl_emb(token_light_type.long()),
        ]
        x_pt = x_pt + torch.stack(x_pt_categorical_embs).sum(dim=0)
        edge_index_pt2pt = radius_graph(
            x=pos_pt[:, :2],
            r=self.pl2pl_radius,
            batch=data["pt_token"]["batch"] if isinstance(data, Batch) else None,
            loop=False,
            max_num_neighbors=100,
        )
        if self.mask_pt:
            edge_index_pt2pt = subgraph(subset=mask_s, edge_index=edge_index_pt2pt)[0]
        rel_pos_pt2pt = pos_pt[edge_index_pt2pt[0]] - pos_pt[edge_index_pt2pt[1]]
        rel_orient_pt2pt = wrap_angle(
            orient_pt[edge_index_pt2pt[0]] - orient_pt[edge_index_pt2pt[1]]
        )
        if self.input_dim == 2:
            r_pt2pt = torch.stack(
                [
                    torch.norm(rel_pos_pt2pt[:, :2], p=2, dim=-1),
                    angle_between_2d_vectors(
                        ctr_vector=orient_vector_pt[edge_index_pt2pt[1]],
                        nbr_vector=rel_pos_pt2pt[:, :2],
                    ),
                    rel_orient_pt2pt,
                ],
                dim=-1,
            )
        elif self.input_dim == 3:
            r_pt2pt = torch.stack(
                [
                    torch.norm(rel_pos_pt2pt[:, :2], p=2, dim=-1),
                    angle_between_2d_vectors(
                        ctr_vector=orient_vector_pt[edge_index_pt2pt[1]],
                        nbr_vector=rel_pos_pt2pt[:, :2],
                    ),
                    rel_pos_pt2pt[:, -1],
                    rel_orient_pt2pt,
                ],
                dim=-1,
            )
        else:
            raise ValueError("{} is not a valid dimension".format(self.input_dim))
        r_pt2pt = self.r_pt2pt_emb(continuous_inputs=r_pt2pt, categorical_embs=None)
        for i in range(self.num_layers):
            x_pt = self.pt2pt_layers[i](x_pt, r_pt2pt, edge_index_pt2pt)

        next_token_prob = self.token_predict_head(x_pt[pt_pred_mask])
        next_token_prob_softmax = torch.softmax(next_token_prob, dim=-1)
        _, next_token_idx = torch.topk(next_token_prob_softmax, k=10, dim=-1)
        next_token_index_gt = data["pt_token"]["token_idx"][pt_target_mask]

        # forward produces x_pt, the map features and the main result, and next map token prediction, only applicable if map training on
        return {
            "x_pt": x_pt,
            "map_next_token_idx": next_token_idx,
            "map_next_token_prob": next_token_prob,
            "map_next_token_idx_gt": next_token_index_gt,
            "map_next_token_eval_mask": pt_pred_mask[pt_pred_mask],
        }

def load_batch():
    """Build a batch the way the pipeline does, with this file's tokenize_map in place of the original.
    Returns (cfg, batch)."""
    os.chdir(UNITRAJ_DIR)  # the config's relative paths resolve from here

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from scenarionet.common_utils import read_dataset_summary, read_scenario
    from unitraj.datasets.common_utils import merge_tuple_key
    from unitraj.datasets.SMART_dataset import SMARTDataset
    with initialize_config_dir(config_dir=os.path.join(os.getcwd(), "configs"), version_base=None):
        cfg = compose("config", overrides=["method=SMART"])
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(cfg, cfg.method)
    dataset = SMARTDataset(cfg)  # only used for its preprocessing methods and token processor
    dataset.token_processor.tokenize_map = lambda d: tokenize_map(dataset.token_processor, d)

    data_path = cfg.train_data_path[0]
    _, file_names, mapping = read_dataset_summary(data_path)
    scenario = read_scenario(data_path, mapping, file_names[0])
    output = dataset.postprocess(dataset.process(dataset.preprocess(scenario)))

    # what the dataset's h5 cache does between postprocess and collate_fn (SMART_dataset.py:93-100), without the file
    record = output[0].to_dict()
    record.update(record.pop("_global_store", {}))
    record = {merge_tuple_key(key): value for key, value in record.items()}
    return cfg, dataset.collate_fn([record])


def main():
    """Map pieces -> map tokens -> RoadNet features. The weights are untrained, so only shapes are meaningful."""
    torch.manual_seed(0)
    with contextlib.redirect_stdout(io.StringIO()), quiet_stderr():
        cfg, data = load_batch()

    # the parts of SMART.__init__ these functions need (smart.py:92-97)
    # identical to step1, turn map pieces into map tokens
    self = SimpleNamespace(noise=True, map_token_traj_path="models/smart/tokens/map_traj_token5.pkl")
    init_map_token(self)

    # map tokenization (same order as SMART.training_step, smart.py)
    data = match_token_map(self, data)
    data = sample_pt_pred(self, data)
    print("map vocabulary       ", tuple(self.map_token["traj_src"].shape), "(tokens, points, xy)")
    print("map pieces           ", tuple(data["map_save"]["traj_pos"].shape), "(pieces, start/middle/end, xy)")
    print("token ids            ", tuple(data["pt_token"]["token_idx"].shape), data["pt_token"]["token_idx"][:5].tolist())
    print("visible / to predict ", data["pt_token"]["pt_valid_mask"].sum().item(), "/", data["pt_token"]["pt_pred_mask"].sum().item())

    # RoadNet (same arguments as SMARTDecoder.__init__, smart_decoder.py)
    road_net = SMARTMapDecoder(
        dataset=cfg.Model.dataset,
        input_dim=cfg.Model.input_dim,
        hidden_dim=cfg.Model.hidden_dim,
        num_historical_steps=cfg.Model.num_historical_steps,
        pl2pl_radius=cfg.Model.decoder.pl2pl_radius,
        num_freq_bands=cfg.Model.num_freq_bands,
        num_layers=cfg.Model.decoder.num_map_layers, # 3
        num_heads=cfg.Model.num_heads,
        head_dim=cfg.Model.head_dim,
        dropout=cfg.Model.dropout,
        map_token={"traj_src": self.map_token["traj_src"]},
    )
    with torch.no_grad():
        out = road_net(data)
    print("x_pt                 ", tuple(out["x_pt"].shape), "(pieces, hidden_dim)")
    print("next-map-token logits", tuple(out["map_next_token_prob"].shape), "(predict points, vocabulary)")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
