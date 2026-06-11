"""
Generate Gemini (gemini-embedding-001) embeddings for every unique doScenes
instruction and write a cache pickle consumed by NuScenesEgoGraphsText and the
test-time text-injection eval.

Cache schema (pickle dict):
    instr_embeddings    : dict[str, np.ndarray(dim,)]   unique instruction -> emb
    scene_to_instruction: dict[int, str]                scene_number -> chosen instruction
    empty_embedding     : np.ndarray(dim,)              zero vector (no-op residual)
    dim                 : int

One instruction per scene is chosen deterministically: the longest non-blank
instruction across all annotators (longest = most information / most referential
detail). Ties broken by lexical order for reproducibility.
"""
import argparse
import csv
import glob
import os
import pickle
import time

import numpy as np

from google import genai
from google.genai import types


def load_keys(path):
    return [l.strip() for l in open(path) if l.strip().startswith('AIza')]


def collect_scene_instructions(ann_dir):
    """scene_number -> chosen instruction (longest non-blank across annotators)."""
    per_scene = {}
    for f in sorted(glob.glob(os.path.join(ann_dir, '*.csv'))):
        with open(f, newline='') as fh:
            r = csv.reader(fh)
            header = next(r, None)
            for row in r:
                if len(row) < 3:
                    continue
                snum, _itype, instr = row[0].strip(), row[1].strip(), row[2].strip()
                if not snum.isdigit() or not instr:
                    continue
                sn = int(snum)
                cur = per_scene.get(sn)
                # longest wins; tie -> lexicographically smaller for determinism
                if cur is None or len(instr) > len(cur) or \
                        (len(instr) == len(cur) and instr < cur):
                    per_scene[sn] = instr
    return per_scene


def embed_all(unique_instrs, keys, dim, model='gemini-embedding-001'):
    embs = {}
    ki = 0
    clients = [genai.Client(api_key=k) for k in keys]
    for n, instr in enumerate(unique_instrs):
        for attempt in range(len(keys) * 2):
            c = clients[ki % len(clients)]
            try:
                r = c.models.embed_content(
                    model=model, contents=instr,
                    config=types.EmbedContentConfig(output_dimensionality=dim))
                v = np.asarray(r.embeddings[0].values, dtype=np.float32)
                # gemini-embedding-001 with output_dimensionality<3072 is NOT
                # auto-normalised; L2-normalise for stable downstream scale.
                nrm = np.linalg.norm(v)
                if nrm > 0:
                    v = v / nrm
                embs[instr] = v
                break
            except Exception as e:
                msg = str(e)[:80]
                ki += 1  # rotate key on any error (rate limit / transient)
                if attempt == len(keys) * 2 - 1:
                    raise RuntimeError(f'failed embedding {instr!r}: {msg}')
                time.sleep(1.0)
        ki += 1  # round-robin keys to spread quota
        if (n + 1) % 50 == 0 or (n + 1) == len(unique_instrs):
            print(f'  embedded {n+1}/{len(unique_instrs)}')
    return embs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ann_dir', default='/home/user/Desktop/DriveX/doScenes_repo/Annotations')
    p.add_argument('--keys', default='/home/user/Desktop/DriveX/Gemini_keys.txt')
    p.add_argument('--out', default='/home/user/Desktop/DriveX/data/doscenes_gemini_emb.pkl')
    p.add_argument('--dim', type=int, default=768)
    args = p.parse_args()

    scene_to_instr = collect_scene_instructions(args.ann_dir)
    unique = sorted(set(scene_to_instr.values()))
    print(f'scenes with instruction: {len(scene_to_instr)}  unique instructions: {len(unique)}')

    keys = load_keys(args.keys)
    print(f'using {len(keys)} API keys')
    embs = embed_all(unique, keys, args.dim)

    cache = {
        'instr_embeddings': embs,
        'scene_to_instruction': scene_to_instr,
        'empty_embedding': np.zeros(args.dim, dtype=np.float32),
        'dim': int(args.dim),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'wrote {args.out}  ({len(embs)} embeddings, dim={args.dim})')


if __name__ == '__main__':
    main()
