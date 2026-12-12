"""Batched PyTorch move selection + DeepMind 10k Lichess puzzle evaluator."""

import csv

import chess
import numpy as np
import torch

from board import encode_fen, uci_to_idx


def encode_boards(boards: list[chess.Board]):
    enc = [encode_fen(b.fen()) for b in boards]
    pieces = np.stack([e[0] for e in enc]).astype(np.int64)
    aux = np.array([(e[1], e[2]) for e in enc], dtype=np.int64)
    return pieces, aux, [e[3] for e in enc]


def legal_moves(board: chess.Board, flip: bool):
    out = []
    for mv in board.legal_moves:
        if mv.promotion and mv.promotion != chess.QUEEN:
            continue
        out.append((uci_to_idx(mv.uci(), flip), mv))
    return out


class Engine:
    def __init__(
        self,
        model: torch.nn.Module,
        device: str = "cuda",
        batch: int = 1024,
        num_layers: int | None = None,
        body_dtype: torch.dtype | None = None,
        select: str = "policy",  # "policy" (argmax policy) or "q" (argmax action-value head)
    ):
        self.select = select
        self.model = model
        self.device = device
        self.batch = batch
        self.num_layers = num_layers
        self.body_dtype = body_dtype

    @torch.inference_mode()
    def logits(self, boards: list[chess.Board]):
        self.model.eval()
        pieces, aux, flips = encode_boards(boards)
        pol, val = [], []
        for i in range(0, len(boards), self.batch):
            pb = torch.from_numpy(pieces[i : i + self.batch]).to(self.device, non_blocking=True)
            ab = torch.from_numpy(aux[i : i + self.batch]).to(self.device, non_blocking=True)
            if self.select == "q":
                _, v, p = self.model(pb, ab, num_layers=self.num_layers, body_dtype=self.body_dtype, return_q=True)
            else:
                p, v = self.model(pb, ab, num_layers=self.num_layers, body_dtype=self.body_dtype)
            pol.append(p.float().cpu().numpy())
            val.append(torch.sigmoid(v.float()).cpu().numpy())
        return np.concatenate(pol), np.concatenate(val), flips

    def best_moves(self, boards: list[chess.Board], temperature: float = 0.0, rng=None, avoid_repetition=False):
        """avoid_repetition (pawn's filter): when the value head says we are winning (> 0.6), skip
        moves that repeat a position, since the model cannot see the game history."""
        if not boards:
            return []
        pol, val, flips = self.logits(boards)
        out = []
        for b, logits, v, flip in zip(boards, pol, val, flips):
            legal = legal_moves(b, flip)
            if avoid_repetition and float(np.ravel(v)[0]) > 0.6:
                fresh = []
                for i, mv in legal:
                    b.push(mv)
                    if not b.is_repetition(2):
                        fresh.append((i, mv))
                    b.pop()
                legal = fresh or legal
            scores = logits[[i for i, _ in legal]]
            if temperature > 0:
                p = np.exp((scores - scores.max()) / temperature)
                k = int((rng or np.random).choice(len(legal), p=p / p.sum()))
            else:
                k = int(scores.argmax())
            out.append(legal[k][1])
        return out


def puzzle_accuracy(engine: Engine, path: str = "data/puzzles.csv", limit: int | None = None):
    """Exact DeepMind puzzle protocol (same as d3xvn/pawn)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))[:limit]
    boards = [chess.Board(r["FEN"]) for r in rows]
    moves = [r["Moves"].split() for r in rows]
    solved = [None] * len(rows)
    ply = 0
    while True:
        active = [i for i in range(len(rows)) if solved[i] is None]
        if not active:
            break
        need = []
        for i in active:
            if ply >= len(moves[i]):
                solved[i] = True
            elif ply % 2 == 0:
                boards[i].push_uci(moves[i][ply])
            else:
                need.append(i)
        if need:
            for i, mv in zip(need, engine.best_moves([boards[i] for i in need])):
                if mv.uci() != moves[i][ply]:
                    boards[i].push(mv)
                    solved[i] = boards[i].is_checkmate()
                else:
                    boards[i].push(mv)
        ply += 1
    ratings = np.array([int(r["Rating"]) for r in rows])
    solved_arr = np.array(solved, dtype=bool)
    bands = {}
    for lo in range(0, 3200, 400):
        m = (ratings >= lo) & (ratings < lo + 400)
        if m.any():
            bands[f"{lo}-{lo + 399}"] = (float(solved_arr[m].mean()), int(m.sum()))
    return float(solved_arr.mean()), bands
