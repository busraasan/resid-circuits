"""Residual-stream features: last-token (and mean) block outputs per text, and Moth per-TR word sums.

    python -m residcircuits.activations --model <alias> --what {moth,tuckute}

writes, under paths.results, the reference layout:
    tuckute_feats/<alias>.npy (1000, L, D) fp16 and tuckute_feats/item_ids.npy
    moth_feats/<alias>/tr_story<sid>.npy (n_TR, L*D) fp16 per story, and moth_feats/<alias>/shape.npy [L, D]
"""

import argparse
import csv
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from residcircuits.data.moth import STORIES, TRAILING_SILENCE_TRS, story_lengths
from residcircuits.models import blocks, hook_residual, load_model
from residcircuits.paths import Paths, load_paths
from residcircuits.registry import MODELS

FP16_MAX = 65000  # features are clipped to this before the fp16 cast
LANGLOC_MAX_TOKENS = 12  # AlKhamissi localize.py truncation
# The Tuckute release keeps the sentences in data/, beside the data_SI/ folder of the all-ROI file.
TUCKUTE_SENTENCES = Path("data") / "brain-lang-data_participant_20230728.csv"

TR_DURATION = 2.0045  # seconds
NONLEXICAL = {"sp", "SENTENCE_START", "SENTENCE_END", "{BR}", "{LG}", "{LS}", "{NS}"}
MOTH_WINDOW = 1024  # tokens per forward pass, BOS included; windows overlap by half


@torch.no_grad()
def pooled_features(model, tok, texts: list[str], **tokenize) -> tuple[np.ndarray, np.ndarray]:
    """(last, mean): each (n, L, D) float32, the last-token and token-mean block outputs of each text, batch size 1."""
    n_layers, d = len(blocks(model)), model.config.hidden_size
    last = np.zeros((len(texts), n_layers, d), np.float32)
    mean = np.zeros_like(last)
    store = {}
    handles = hook_residual(model, store)
    try:
        for i, text in enumerate(texts):
            enc = tok(text, return_tensors="pt", **tokenize).to(model.device)
            model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            for layer in range(n_layers):
                h = store[layer][0].float()
                last[i, layer], mean[i, layer] = h[-1].cpu().numpy(), h.mean(0).cpu().numpy()
    finally:
        for h in handles:
            h.remove()
    return last, mean


def last_token_features(model, tok, texts: list[str]) -> np.ndarray:
    """(n, L, D) float32 last-token block outputs, the tokenizer's default special tokens."""
    return pooled_features(model, tok, texts)[0]


def langloc_reps(model, tok, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(last, mean) block outputs of localizer stimuli, truncated to LANGLOC_MAX_TOKENS tokens."""
    return pooled_features(model, tok, texts, truncation=True, max_length=LANGLOC_MAX_TOKENS)


def langloc_stimuli(stimuli_dir: Path) -> tuple[list[str], list[str]]:
    """(sentences, nonword lists): 240 each, words stim2..stim13 lowercased and space-joined."""
    sentences, nonwords = [], []
    for f in sorted(stimuli_dir.glob("langloc_fmri_run*_stim_set*.csv")):
        with open(f) as fh:
            for row in csv.DictReader(fh):
                text = " ".join(row[f"stim{i}"].lower() for i in range(2, 14)).strip()
                (sentences if row["stim14"] == "S" else nonwords).append(text)
    if not len(sentences) == len(nonwords) == 240:
        raise ValueError(f"langloc stimuli: {len(sentences)} sentences, {len(nonwords)} nonwords; expected 240 each")
    return sentences, nonwords


def tuckute_sentences(paths: Paths) -> tuple[np.ndarray, list[str]]:
    """(item_ids ascending, sentence of each): the 1000 cond-B baseline sentences."""
    csv_path = paths.tuckute_allroi_csv.parents[1] / TUCKUTE_SENTENCES
    df = pd.read_csv(csv_path, usecols=["item_id", "sentence", "cond"])
    by_id = df[df.cond == "B"].drop_duplicates("item_id").set_index("item_id").sentence.sort_index()
    if len(by_id) != 1000:
        raise ValueError(f"{csv_path}: {len(by_id)} cond-B sentences, expected 1000")
    return by_id.index.to_numpy(), by_id.tolist()


# ---- Moth: TextGrid word timing -> per-TR sums of each word's last-token features


def _word_tier(path: Path) -> list[tuple[float, str]]:
    """(onset seconds, label) of each interval in the second ("word") IntervalTier of a long-format TextGrid."""
    lines = [line.strip() for line in path.read_text().split("\n")]
    tiers = [i for i, line in enumerate(lines) if line == '"IntervalTier"']
    if len(tiers) < 2:
        raise ValueError(f"{path}: expected a phone and a word IntervalTier, found {len(tiers)} tiers")
    start = tiers[1]
    return [(float(lines[p]), lines[p + 2].strip('"')) for p in range(start + 5, start + 5 + 3 * int(lines[start + 4]), 3)]


def _letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", re.sub(r"\{[A-Z]+\}", "", text).lower())


def story_textgrids(moth_data: Path) -> dict[str, Path]:
    """Story id -> its TextGrid: the one whose first 8 words share the longest letter prefix with the story text."""
    keys = {}
    for p in sorted((moth_data / "stimuli" / "textgrids" / "stimulus_textgrids").glob("*.TextGrid")):
        keys[p] = _letters("".join([w for _, w in _word_tier(p) if w not in NONLEXICAL][:8]))
    out = {}
    for sid in STORIES:
        txt = _letters((moth_data / "stimuli" / f"story_{sid}.txt").read_text()[:200])
        scores = {p: next((i for i, (a, b) in enumerate(zip(txt, key)) if a != b), min(len(txt), len(key)))
                  for p, key in keys.items()}
        best = max(scores, key=scores.get)  # first maximum in sorted order
        if scores[best] < 5:
            raise ValueError(f"story_{sid}: no TextGrid matches (best prefix {scores[best]})")
        out[sid] = best
    return out


def story_words(textgrid: Path) -> list[tuple[float, str]]:
    """(onset, lowercased word) of each lexical item."""
    return [(t, w.lower()) for t, w in _word_tier(textgrid) if w not in NONLEXICAL]


@torch.no_grad()
def moth_tr_features(model, tok, words: list[tuple[float, str]], n_tr: int) -> np.ndarray:
    """(n_tr, L*D) float32: per TR, the sum of the block outputs at the last token of each word entering at that TR.

    A word enters TR ceil((onset + leading silence) / TR) - 1. The story is one text of space-joined words, run in
    windows of MOTH_WINDOW tokens with stride half a window, so each token sees at least half a window of context.
    A BOS is prepended to every window iff the tokenizer adds one natively.
    """
    n_layers, d = len(blocks(model)), model.config.hidden_size
    native_bos = tok.bos_token_id is not None and tok("a").input_ids[0] == tok.bos_token_id
    max_pos = getattr(model.config, "n_positions", None) or getattr(model.config, "max_position_embeddings", 2048)
    win = min(MOTH_WINDOW, max_pos) - int(native_bos)
    stride = win // 2
    lead = TRAILING_SILENCE_TRS * TR_DURATION
    tr_of = [int(np.ceil((t + lead) / TR_DURATION)) - 1 for t, _ in words]

    text, spans = "", []
    for _, w in words:
        text += " " if text else ""  # empty labels before the first word add no space
        spans.append((len(text), len(text) + len(w)))
        text += w
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = enc.input_ids
    starts = np.array([o[0] for o in enc.offset_mapping])
    ends = np.array([o[1] for o in enc.offset_mapping])
    words_at = {}  # token index -> the words whose last token it is
    for wi, (s, e) in enumerate(spans):
        overlap = np.flatnonzero((starts < e) & (ends > s))
        last = overlap.max() if len(overlap) else np.flatnonzero(starts <= s).max()
        words_at.setdefault(int(last), []).append(wi)

    acc = torch.zeros(n_tr, n_layers * d, dtype=torch.float32, device=model.device)
    pre = [tok.bos_token_id] if native_bos else []
    store = {}
    handles = hook_residual(model, store)
    try:
        for st in range(0, len(ids), stride):
            lo = max(0, st + stride - win)
            model(torch.tensor([pre + ids[lo : st + stride]], device=model.device))
            for t in range(st, min(st + stride, len(ids))):
                for wi in words_at.get(t, []):
                    if 0 <= tr_of[wi] < n_tr:
                        p = t - lo + len(pre)
                        acc[tr_of[wi]] += torch.cat([store[layer][0, p].float() for layer in range(n_layers)])
    finally:
        for h in handles:
            h.remove()
    return acc.cpu().numpy()


def _fp16(a: np.ndarray) -> np.ndarray:
    return np.clip(a, -FP16_MAX, FP16_MAX).astype(np.float16)


def write_tuckute(alias: str, paths: Paths, model, tok) -> None:
    out = paths.results / "tuckute_feats"
    out.mkdir(parents=True, exist_ok=True)
    item_ids, sentences = tuckute_sentences(paths)
    feats = last_token_features(model, tok, sentences)
    np.save(out / f"{alias}.npy", _fp16(feats))
    tmp = out / f"item_ids.{os.getpid()}.npy"  # every model's chain writes this file: replace it atomically
    np.save(tmp, item_ids)
    os.replace(tmp, out / "item_ids.npy")
    print(f"tuckute_feats {feats.shape}; values beyond fp16 range: {int((np.abs(feats) > FP16_MAX).sum())}", flush=True)


def write_moth(alias: str, paths: Paths, model, tok) -> None:
    out = paths.results / "moth_feats" / alias
    out.mkdir(parents=True, exist_ok=True)
    n_keep = story_lengths(paths.moth_data)
    for sid, textgrid in story_textgrids(paths.moth_data).items():
        words = story_words(textgrid)
        np.save(out / f"tr_story{sid}.npy", _fp16(moth_tr_features(model, tok, words, n_keep[sid])))
        print(f"moth story {sid}: {len(words)} words, {n_keep[sid]} TRs", flush=True)
    np.save(out / "shape.npy", np.array([len(blocks(model)), model.config.hidden_size]))


WRITERS = {"tuckute": write_tuckute, "moth": write_moth}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m residcircuits.activations")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--what", nargs="+", required=True, choices=list(WRITERS))
    args = ap.parse_args(argv)
    paths = load_paths()
    model, tok = load_model(args.model, paths)
    for what in args.what:
        t0 = time.time()
        WRITERS[what](args.model, paths, model, tok)
        print(f"{what}: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
