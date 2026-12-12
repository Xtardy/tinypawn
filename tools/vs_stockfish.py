"""David INT8 (chip C kernel, build/eval_pc) against Stockfish 19 at limited strength, from the initial position.
Move choice = the firmware's: policy argmax, and if the value > 0.6 we avoid repeating a position.

  python -I tools/vs_stockfish.py ELO N_GAMES OUTPUT.jsonl [movetime_s]
"""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import chess
import chess.engine
import chess.pgn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from puzzles import encode_fen, legal_idx  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE, BLOB = os.path.join(ROOT, "build/eval_pc"), os.path.join(ROOT, "build/david.bin")
SF = os.environ.get("STOCKFISH", "stockfish")


def david_move(board):
    f = board.fen()
    b, cs, ep, flip = encode_fen(f)
    leg = legal_idx(chess.Board(f), flip)
    rec = bytes(b.astype(np.uint8)) + bytes([cs, ep]) + struct.pack("<H", len(leg)) + struct.pack(f"<{len(leg)}H", *[i for i, _ in leg])
    with tempfile.TemporaryDirectory() as d:
        pin, pout = os.path.join(d, "pos.bin"), os.path.join(d, "out.bin")
        open(pin, "wb").write(rec)
        subprocess.run([EXE, BLOB, pin, pout], check=True, stdout=subprocess.DEVNULL)
        out = np.fromfile(pout, dtype="<f4")
    lg, v = out[:len(leg)], float(out[len(leg)])
    pw = 1 / (1 + math.exp(-v))
    # positions since the last irreversible move (like the firmware's g_hist)
    seen, tmp = set(), board.copy()
    seen.add(tmp._transposition_key())
    while tmp.move_stack:
        m = tmp.pop()
        irrev = tmp.is_capture(m) or tmp.piece_type_at(m.from_square) == chess.PAWN
        if irrev:
            break
        seen.add(tmp._transposition_key())
    order = np.argsort(-lg, kind="stable")
    if pw > 0.6:
        for i in order:
            q = board.copy(stack=False)
            q.push(leg[i][1])
            if q._transposition_key() not in seen:
                return leg[i][1], pw
    return leg[order[0]][1], pw


def game(args):
    k, elo, movetime = args
    david_white = k % 2 == 0
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    eng.configure({"UCI_LimitStrength": True, "UCI_Elo": elo, "Threads": 1, "Hash": 16})
    board, wins = chess.Board(), []
    while not board.is_game_over(claim_draw=True) and board.ply() < 400:
        if (board.turn == chess.WHITE) == david_white:
            m, pw = david_move(board)
            wins.append(round(pw * 100))
        else:
            m = eng.play(board, chess.engine.Limit(time=movetime)).move
        board.push(m)
    eng.quit()
    res = board.result(claim_draw=True)
    score = {"1-0": 1, "0-1": 0}.get(res, 0.5)
    score = score if david_white else 1 - score
    g = chess.pgn.Game.from_board(board)
    g.headers.update(White="David" if david_white else f"Stockfish 19 ({elo})", Black=f"Stockfish 19 ({elo})" if david_white else "David")
    return {"k": k, "david_white": david_white, "score": score, "result": res, "plies": board.ply(),
            "mate": board.is_checkmate(), "uci": [m.uci() for m in board.move_stack], "win": wins, "pgn": str(g)}


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    elo, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    movetime = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 12))) as ex, open(out, "w") as fo:
        tot = 0
        for i, r in enumerate(ex.map(game, [(k, elo, movetime) for k in range(int(os.environ.get("K0", 0)), int(os.environ.get("K0", 0)) + n)])):
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            tot += r["score"]
        print(f"{elo}: {tot}/{n}")
