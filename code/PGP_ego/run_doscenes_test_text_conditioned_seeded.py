"""
Deterministic, seeded variant of run_doscenes_test_text_conditioned.py.

Identical pipeline (with-language test-conditioned eval) but fully reproducible
for a given --seed. Three randomness sources are pinned:
  1. latent z = torch.randn(...)        -> torch.manual_seed / cuda.manual_seed_all
  2. PGP graph-traversal Categorical    -> same torch RNG
  3. KMeans(init='random')              -> models.decoders.utils.set_kmeans_seed
                                           (passed into the ray remote per call)

The original (unseeded, stochastic) script and exp7's published result are left
untouched; this is a separate experiment that re-evaluates the SAME exp7
checkpoint deterministically. Re-running with the same seed reproduces the ADE
bit-for-bit; different seeds give different (reproducible) draws.

Reuses all stage_* helpers from the original module; only inference is wrapped
to seed first.
"""
import argparse
import os
import pickle
import random
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_doscenes_test_text_conditioned as base
from models.decoders import utils as decoder_utils
from train_eval.initialization import initialize_prediction_model
import train_eval.utils as u


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    decoder_utils.set_kmeans_seed(seed)          # pins KMeans init in ray workers
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def stage_inference_seeded(cfg, helper, test_dir, checkpoint, text_lookup, text_dim,
                           seed, batch_size=4, num_workers=0, num_samples=100):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = initialize_prediction_model(
        cfg['encoder_type'], cfg['aggregator_type'], cfg['decoder_type'],
        cfg['encoder_args'], cfg['aggregator_args'], cfg['decoder_args'],
    ).float().to(device)
    model.eval()
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.aggregator.num_samples = num_samples
    model.decoder.num_samples = num_samples
    print(f'[inference] ckpt: {checkpoint}  seed={seed}')

    sa = dict(cfg['test_set_args'])
    sa['random_flips'] = False
    sa['split'] = 'doscenes_test'
    sa.pop('text_emb_pkl', None)
    ds = base.NuScenesEgoGraphsDoScenes('load_data', test_dir, sa, helper)
    anchor_tokens = [t.split('_', 1)[1] for t in ds.token_list]
    # num_workers=0 so the main-process RNG stream stays deterministic.
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    empty = np.zeros(text_dim, dtype=np.float32)
    seed_everything(seed)                         # pin RNG right before the loop
    out = {}
    cursor = 0
    with torch.no_grad():
        for bi, data in enumerate(dl):
            data = u.send_to_device(u.convert_double_to_float(data))
            B = data['ground_truth']['traj'].shape[0]
            batch_tokens = anchor_tokens[cursor:cursor + B]
            embs = np.stack([text_lookup.get(t, empty) for t in batch_tokens], axis=0)
            data['inputs']['text_embedding'] = torch.as_tensor(embs, dtype=torch.float32, device=device)
            preds = model(data['inputs'])
            traj = preds['traj'].detach().cpu().numpy()
            probs = preds['probs'].detach().cpu().numpy()
            gt = data['ground_truth']['traj'].detach().cpu().numpy()
            for b in range(traj.shape[0]):
                top_idx = int(np.argmax(probs[b]))
                out[batch_tokens[b]] = {
                    'top_idx': top_idx,
                    'top_traj_pgp': traj[b, top_idx].astype(np.float32),
                    'all_traj_pgp': traj[b].astype(np.float32),
                    'probs': probs[b].astype(np.float32),
                    'gt_pgp': gt[b].astype(np.float32),
                }
            cursor += traj.shape[0]
            if (bi + 1) % 5 == 0 or cursor == len(ds):
                print(f'  infer batch {bi+1}/{len(dl)}  ({cursor}/{len(ds)})')
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--test_root', required=True)
    p.add_argument('--trainval_stats', required=True)
    p.add_argument('--test_preproc', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--doscenes_repo', required=True)
    p.add_argument('--text_emb_pkl', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--num_samples', type=int, default=100)
    p.add_argument('--skip_preprocess', action='store_true')
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg['version'] = 'v1.0-test'

    helper = base.make_test_helper(args.test_root)
    nusc = helper.data
    scene_tuples = base.scenes_used_for_eval(nusc)
    print(f'[main] {len(scene_tuples)} scenes; seed={args.seed}')
    text_lookup, text_dim = base.build_text_lookup(helper, scene_tuples, args.text_emb_pkl)

    if not args.skip_preprocess:
        base.stage_preprocess(cfg, helper, args.test_preproc, args.trainval_stats,
                              batch_size=args.batch_size)

    out = stage_inference_seeded(cfg, helper, args.test_preproc, args.checkpoint,
                                 text_lookup, text_dim, args.seed,
                                 batch_size=args.batch_size, num_samples=args.num_samples)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'inference_cache.pkl'), 'wb') as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)

    scene_to_instr = {}
    with open(args.text_emb_pkl, 'rb') as f:
        s2i = pickle.load(f)['scene_to_instruction']
    for anchor_tok, scene_tok in scene_tuples:
        scene = nusc.get('scene', scene_tok)
        try:
            scene_num = int(scene['name'].split('-')[1])
        except Exception:
            scene_num = -1
        scene_to_instr[scene_tok] = s2i.get(scene_num, '')
    base.stage_submission(out, scene_tuples, os.path.join(args.out_dir, 'submission.csv'),
                          scene_to_instr=scene_to_instr)
    agg, _ = base.stage_self_eval(out, scene_tuples, helper, args.test_root,
                                  args.doscenes_repo, os.path.join(args.out_dir, 'self_eval_metrics.json'))

    print(f'\n===== seed={args.seed}  ADE@6s = {agg["ade_6s"]:.4f}  FDE = {agg["fde"]:.4f} =====')
    for k in ['ade_2s', 'ade_4s', 'ade_6s', 'fde', 'miss_rate', 'offroad_rate', 'offyaw']:
        print(f'   {k:14s} = {agg[k]:.4f}')


if __name__ == '__main__':
    main()
