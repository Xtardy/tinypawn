"""Play a model (policy only, no search) against Stockfish at fixed UCI_Elo levels.
Same protocol as d3xvn/pawn play.py (results/matches.md there), so the Elo is on the same scale:

    python match.py MODEL_DIR --levels 1600 1900 2200 --games 200 --avoid-repetition

MODEL is an export folder (manifest.json + weights.bin), pawn's .safetensors file (config in the .json next to it)
or a training checkpoint path without extension.
"""

import argparse
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import numpy as np
import torch

from engine import Engine
from model import load_ckpt


def load_model(path: str):
    if path.endswith(".safetensors"):  # pawn's released weights (d3xvn/pawn), config in the .json next to it
        from safetensors.torch import load_file

        from model import Config, Pawn

        m = Pawn(Config(**json.load(open(path[: -len(".safetensors")] + ".json"))))
        m.load_state_dict(load_file(path))
        return m.eval()
    if os.path.exists(os.path.join(path, "manifest.json")):
        from load_bin import load

        return load(path)
    return load_ckpt(path)


def play_level(engine, level, games, movetime, open_plies, temp, seed, avoid_repetition, workers, sf_path):
    rng = np.random.default_rng(seed)
    sfs = [chess.engine.SimpleEngine.popen_uci(sf_path) for _ in range(games)]
    for sf in sfs:
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": level, "Threads": 1, "Hash": 16})
    boards = [chess.Board() for _ in range(games)]
    model_white = [i % 2 == 0 for i in range(games)]
    limit = chess.engine.Limit(time=movetime)
    with ThreadPoolExecutor(workers) as pool:
        while True:
            live = [i for i, b in enumerate(boards) if not b.is_game_over(claim_draw=True) and b.ply() < 400]
            if not live:
                break
            mine = [i for i in live if (boards[i].turn == chess.WHITE) == model_white[i]]
            theirs = [i for i in live if i not in set(mine)]
            opening = [i for i in mine if boards[i].ply() < open_plies]
            rest = [i for i in mine if boards[i].ply() >= open_plies]
            for group, t in ((opening, temp), (rest, 0.0)):
                picks = engine.best_moves([boards[i] for i in group], t, rng, avoid_repetition)
                for i, mv in zip(group, picks):
                    boards[i].push(mv)
            for i, res in zip(theirs, pool.map(lambda i: sfs[i].play(boards[i], limit), theirs)):
                boards[i].push(res.move)
    for sf in sfs:
        sf.quit()
    w = d = l = 0
    draws = Counter()
    for b, white in zip(boards, model_white):
        out = b.outcome(claim_draw=True)
        if out is None or out.winner is None:
            d += 1
            draws[out.termination.name.lower() if out else "move_cap"] += 1
        elif out.winner == (chess.WHITE if white else chess.BLACK):
            w += 1
        else:
            l += 1
    pgns = [chess.Board().variation_san(b.move_stack) for b in boards]
    return w, d, l, (w + 0.5 * d) / games, draws, pgns


def mle_elo(results):
    """Maximum-likelihood rating given (opponent_elo, score, games) triples (same as pawn)."""
    best, best_ll = None, -1e18
    for r in range(600, 3400):
        ll = 0.0
        for opp, s, n in results:
            p = 1 / (1 + 10 ** ((opp - r) / 400))
            ll += n * (s * math.log(p) + (1 - s) * math.log(1 - p))
        if ll > best_ll:
            best, best_ll = r, ll
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--levels", type=int, nargs="+", default=[1600, 1900, 2200])
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--movetime", type=float, default=0.05)
    ap.add_argument("--open-plies", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--avoid-repetition", action="store_true")
    ap.add_argument("--workers", type=int, default=6, help="Stockfish searches in parallel (<= physical cores)")
    ap.add_argument("--threads", type=int, default=2, help="torch threads for the model")
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--out", default="", help="JSON file for per-level results and games")
    ap.add_argument("--chunk", type=int, default=0, help="play the games of a level in chunks of this size (memory)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    engine = Engine(load_model(args.model), device="cpu")
    results, log = [], {"args": vars(args), "levels": []}
    for k, level in enumerate(args.levels):
        t0 = time.time()
        # games are played in chunks (one Stockfish process per game in a chunk) to bound memory
        chunk = args.chunk or args.games
        w = d = l = 0
        draws, pgns = Counter(), []
        for c in range(0, args.games, chunk):
            n = min(chunk, args.games - c)
            cw, cd, cl, _, cdr, cp = play_level(
                engine, level, n, args.movetime, args.open_plies, args.temp, k + 1000 * (c // chunk),
                args.avoid_repetition, args.workers, args.stockfish,
            )
            w, d, l = w + cw, d + cd, l + cl
            draws.update(cdr)
            pgns += cp
            if n < args.games:
                print(f"  SF {level}: {c + n}/{args.games} games, +{w} ={d} -{l}", flush=True)
        s = (w + 0.5 * d) / args.games
        perf = level + 400 * math.log10(max(s, 1e-3) / max(1 - s, 1e-3))
        print(f"vs SF {level}: +{w} ={d} -{l}  score {s:.3f}  perf {perf:.0f}  draws {dict(draws)}  "
              f"({time.time() - t0:.0f} s)", flush=True)
        results.append((level, s, args.games))
        log["levels"].append({"level": level, "w": w, "d": d, "l": l, "score": s, "perf": perf,
                              "draws": dict(draws), "games": pgns})
    log["elo"] = mle_elo(results)
    print(f"estimated Elo (Stockfish UCI_Elo scale): {log['elo']}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(log, f)


if __name__ == "__main__":
    main()
