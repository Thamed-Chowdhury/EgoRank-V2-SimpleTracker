"""
Text-conditioned variant of LVMRankedAttn (Approach 2: residual conditioning).

Identical to LVMRankedAttn (transformer-encoder confidence head over the K=10
cluster tokens) plus a single new layer `text_proj` that projects a frozen
Gemini sentence embedding to encoding_size and residual-adds it to the
per-sample aggregated encoding BEFORE trajectory generation and the attention
head. Effect: both the trajectory MLP (op_traj) and the attention confidence
head see the instruction signal.

`text_proj.weight`/`bias` are zero-initialised so at fine-tune start the model
is bit-for-bit identical to the LVMRankedAttn checkpoint it warm-starts from
(greedy_mlps1 / simpletrack_ropes1). All existing weights load 1:1 via
--just-weights; text_proj is the only new (zero) parameter, so the model can
only improve from the baseline as gradients flow into text_proj.

Pass a zero text_embedding for windows without a doScenes annotation -> the
residual is zero -> behaves exactly like LVMRankedAttn for those windows.
"""
from models.decoders.decoder import PredictionDecoder
import torch
import torch.nn as nn
from typing import Dict, Union

from models.decoders.lvm_ranked_richctx import cluster_traj_with_lbls, _pool_by_cluster


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class LVMRankedAttnText(PredictionDecoder):

    def __init__(self, args):
        super().__init__()
        self.agg_type = args['agg_type']
        self.num_samples = args['num_samples']
        self.op_len = args['op_len']
        self.lv_dim = args['lv_dim']
        self.encoding_size = args['encoding_size']
        self.num_clusters = args['num_clusters']
        self.target_agent_enc_size = args.get('target_agent_enc_size', 32)
        self.lane_ctx_size = self.encoding_size - self.target_agent_enc_size
        self.text_dim = args['text_dim']

        # Trajectory MLP -- identical layer names to lvm_ranked_attn.
        self.hidden = nn.Linear(args['encoding_size'] + args['lv_dim'], args['hidden_size'])
        self.op_traj = nn.Linear(args['hidden_size'], args['op_len'] * 2)
        self.leaky_relu = nn.LeakyReLU()

        # ---- Attention-based confidence head (identical to LVMRankedAttn) ----
        d_model = args.get('d_model', 128)
        nhead = args.get('nhead', 4)
        num_layers = args.get('num_layers', 2)
        dim_ff = args.get('dim_feedforward', 256)
        dropout = args.get('dropout', 0.1)

        conf_in_dim = (self.op_len * 2
                       + self.target_agent_enc_size
                       + self.lane_ctx_size
                       + self.lane_ctx_size
                       + 1)

        self.token_proj = nn.Linear(conf_in_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.conf_op = nn.Linear(d_model, 1)
        self.log_softmax = nn.LogSoftmax(dim=1)

        # ---- NEW: text -> encoding_size residual (zero-init) ----
        self.text_proj = nn.Linear(self.text_dim, self.encoding_size)
        nn.init.zeros_(self.text_proj.weight)
        nn.init.zeros_(self.text_proj.bias)

    def forward(self, inputs: Union[Dict, torch.Tensor]) -> Dict:
        if isinstance(inputs, torch.Tensor):
            agg_encoding = inputs
            text_emb = None
        else:
            agg_encoding = inputs['agg_encoding']
            text_emb = inputs.get('text_embedding', None)

        if self.agg_type == 'combined':
            agg_encoding = agg_encoding.unsqueeze(1).repeat(1, self.num_samples, 1)
        else:
            if len(agg_encoding.shape) != 3 or agg_encoding.shape[1] != self.num_samples:
                raise Exception(f'Expected {self.num_samples} encodings, '
                                f'got shape {tuple(agg_encoding.shape)}')

        # Text-conditioned residual (zero-init -> no-op at fine-tune start).
        if text_emb is not None:
            t = self.text_proj(text_emb).unsqueeze(1)                # (B, 1, enc)
            agg_encoding = agg_encoding + t

        agg_encoding_pre_z = agg_encoding
        batch_size = agg_encoding.shape[0]

        # Sample z and decode trajectories.
        z = torch.randn(batch_size, self.num_samples, self.lv_dim, device=device)
        h = self.leaky_relu(self.hidden(torch.cat((agg_encoding, z), dim=2)))
        traj = self.op_traj(h)
        traj = traj.reshape(batch_size, self.num_samples, self.op_len, 2)

        # K-means cluster trajectories AND keep per-sample labels.
        traj_clustered, cluster_scores, lbls = cluster_traj_with_lbls(
            self.num_clusters, traj)

        # ---- Per-cluster token features ----
        ta_size = self.target_agent_enc_size
        target_agent_enc = agg_encoding_pre_z[:, 0, :ta_size]
        lane_per_sample = agg_encoding_pre_z[:, :, ta_size:]

        global_lane_ctx = lane_per_sample.mean(dim=1)
        per_cluster_lane_ctx = _pool_by_cluster(lane_per_sample, lbls, self.num_clusters)

        target_agent_rep = target_agent_enc.unsqueeze(1).expand(-1, self.num_clusters, -1)
        global_lane_rep = global_lane_ctx.unsqueeze(1).expand(-1, self.num_clusters, -1)
        traj_flat = traj_clustered.reshape(batch_size, self.num_clusters, -1)
        cluster_scores_rep = cluster_scores.unsqueeze(-1).float()

        token_in = torch.cat([traj_flat, target_agent_rep, per_cluster_lane_ctx,
                              global_lane_rep, cluster_scores_rep], dim=-1)

        tokens = self.token_proj(token_in)
        tokens = self.transformer(tokens)
        logits = self.conf_op(tokens).squeeze(-1)
        log_probs = self.log_softmax(logits)

        predictions = {'traj': traj_clustered, 'probs': log_probs}
        if isinstance(inputs, dict):
            for key, val in inputs.items():
                if key not in ('agg_encoding', 'text_embedding'):
                    predictions[key] = val
        predictions['cluster_scores'] = cluster_scores
        return predictions
