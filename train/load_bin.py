"""Rebuild the PyTorch model from export/<name>/weights.bin + manifest.json and check it against golden.npz.
Usage: python load_bin.py N_D_d96L8_xray_180m   (needs torch, numpy and model.py next to this file)"""

import json
import sys

import numpy as np
import torch

from model import Config, Pawn


def load(folder: str) -> Pawn:
    with open(f"{folder}/manifest.json") as f:
        man = json.load(f)
    w = np.fromfile(f"{folder}/weights.bin", dtype="<f4")
    m = Pawn(Config(**man["config"]))
    sd = {
        t["name"]: torch.from_numpy(w[t["offset"] : t["offset"] + t["numel"]].reshape(t["shape"]).copy())
        for t in man["tensors"]
    }
    m.load_state_dict(sd)
    return m.eval()


if __name__ == "__main__":
    f = sys.argv[1]
    m, g = load(f), np.load(f"{f}/golden.npz")
    with torch.inference_mode():
        pol, val = m(torch.from_numpy(g["boards"].astype(np.int64)), torch.from_numpy(g["aux"]))
    print(
        "max |policy diff|",
        float(np.abs(pol.numpy() - g["policy"]).max()),
        "max |value diff|",
        float(np.abs(val.numpy() - g["value_logit"]).max()),
    )
