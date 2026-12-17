# TinyPawn: a chess engine on a $2 Wi-Fi chip

<p align="center">
  <a href="https://xtardy.github.io/tinypawn/"><img src="https://img.shields.io/badge/Play_%26_Flash_over_USB-xtardy.github.io%2Ftinypawn-2f6f3e?style=for-the-badge" alt="Play and Flash over USB"></a>
  <a href="https://lichess.org/@/David8266"><img src="https://img.shields.io/badge/David8266-~1730_blitz-4c566a?style=for-the-badge" alt="David8266 on Lichess"></a>
  <a href="https://lichess.org/@/GoliathS3"><img src="https://img.shields.io/badge/GoliathS3-~1840_blitz-4c566a?style=for-the-badge" alt="GoliathS3 on Lichess"></a>
  <a href="https://huggingface.co/xaviertardy/tinypawn"><img src="https://img.shields.io/badge/Hugging_Face-Models-d97706?style=for-the-badge" alt="Models on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3b82f6?style=for-the-badge" alt="MIT License"></a>
</p>

<p align="center"><img src="docs/img/demo.avif" width="860" alt="A $2 ESP8266 playing from Morphy's Opera Game, live over USB: the blue LED blinks while it thinks"></p>

An ESP8266 plays chess by itself. For each move it runs a 0.88M-parameter transformer over the 64
squares and plays the top-scoring legal move. No search, no opening book, no Stockfish on the board
(it only labelled the training positions): one forward pass, 2.82 seconds, while the LED blinks. A chip with 80 KB of RAM and no floating-point
unit plays at about 1700 on Lichess.

Its big brother, a 6.2M-parameter model, runs on an ESP32-S3 (240 MHz, with SIMD instructions) in about the same time.

Why no search? Because then it plays on intuition. It never calculates a single variation: it looks at
the board once and goes with the move that feels right, like a strong player in a bullet or blitz game. The
result feels oddly human: natural developing moves, sacrifices it senses rather than computes (the
bishop sacrifice in the Stockfish game below), and now and then a blunder no real engine would ever make.

## Play it

Both engines have Lichess bot accounts (blitz 3+2 or slower). The online games are played by a small
server running the same C engine, bit-identical to the chips and paced like them; the chips themselves
play on the bench.

- **[David8266](https://lichess.org/@/David8266)**: ESP8266, 0.88M parameters, about 1730 blitz (170+ games)
- **[GoliathS3](https://lichess.org/@/GoliathS3)**: ESP32-S3, 6.2M parameters, about 1840 blitz (150+ games)
- **On your own board**: flash and play directly in the browser over USB at **[xtardy.github.io/tinypawn](https://xtardy.github.io/tinypawn/)** ([Run it](#run-it)).

This started as a port of Deven Joshi's [pawn](https://github.com/d3xvn/pawn), a 0.94M-parameter
searchless chess model. The architecture, training recipe and evaluation protocol are his. I added
line-of-sight attention masks, trained on more data, had the small model learn from the big one
(distillation), wrote an int8 C engine and put it on two microcontrollers.

## Run it

Weights and firmware are on the [Releases page](../../releases/latest): `david.bin` and `goliath.bin`
(int8, for the chips and the PC engine) and the float models. The models are also on
[Hugging Face](https://huggingface.co/xaviertardy/tinypawn). Firmware is built with
[PlatformIO](https://platformio.org/) and flashed with esptool (`pip install platformio esptool`).

**Offline demo on an ESP8266** (4 MB flash, e.g. ESP-12E / NodeMCU / Wemos D1 mini). No Wi-Fi, no
account: the chip replays a won game against Stockfish, recomputes each of its own moves, checks them
against the game, and blinks while thinking. The serial monitor prints `OK` for each move and ends
with `24/24 moves identical`.

```sh
cd firmware/esp8266                     # put david.bin from the release here
python -m esptool --port /dev/ttyUSB0 write_flash 0x200000 david.bin    # weights, once (COM3 on Windows)
pio run -e demo -t upload
pio device monitor
```

The weights go at `0x200000`, the second half of the 4 MB flash, which the firmware leaves free
(`eagle.flash.4m2m.ld`). Uploading the firmware does not touch them, so the order does not matter and
you flash the weights once.

**David as a Lichess bot.** You need a new Lichess account that has never played a game, upgraded to a
bot account ([Lichess bot API](https://lichess.org/api#tag/Bot); the upgrade is irreversible), and a
token with the `bot:play` scope. Same folder, weights already flashed as above:

```sh
cp include/secrets.h.example include/secrets.h     # Wi-Fi name and password, Lichess token
pio run -e esp12e -t upload
```

If a clone board boot-loops, change `board_build.flash_mode = qio` to `dio` in `platformio.ini`.

**Goliath on an ESP32-S3 N16R8** (16 MB flash, 8 MB PSRAM; common on cheap S3 dev boards). Same steps,
the weights go into the `blob` partition. The demo mode is ESP8266 only for now.

```sh
cd firmware/esp32s3
cp include/secrets.h.example include/secrets.h
pio run -e s3 -t upload
python -m esptool --chip esp32s3 --port /dev/ttyACM0 write_flash 0x310000 goliath.bin   # ttyUSB0 on the UART port
```

**Play against the board in your browser.** Flash the USB firmware instead of the Lichess one: the chip
becomes a UCI engine on its serial port (115200 baud, no Wi-Fi), and the page in `web/` talks to it with
the Web Serial API (Chrome, Edge or Firefox 151+ on a computer). The page only draws the board; every move is computed
on the chip. The weights stay where they are, so a board that already runs the bot only needs the upload.

```sh
cd firmware/usb
pio run -e esp8266 -t upload            # or -e s3 for Goliath (answers on both USB connectors)
cd ../../web && python -m http.server 8000    # then open http://localhost:8000
```

The page is also published at [xtardy.github.io/tinypawn](https://xtardy.github.io/tinypawn/), with a
direct `esptool-js` one-click flasher (`tools/build_web.sh` builds that version) that auto-detects
ESP8266/ESP32-S3 and supports firmware-only updates; Chrome or Edge is recommended for flashing (Firefox
has a known quirk on Windows with older CH340 drivers). The same protocol works without a page: send
`position startpos moves e2e4` then `go` in any serial monitor, the chip answers `bestmove ...`.
`pc/uci_pc.c` is the same UCI engine for the PC, for any chess GUI:

```sh
gcc -O2 -Iengine pc/uci_pc.c engine/uci.c engine/pawn_int8.c engine/chess_pos.c -lm -o build/uci_pc
build/uci_pc david.bin
```

**On a PC** (Python 3.10+, `pip install -r requirements.txt`): the same C engine, bit-identical logits.

```sh
mkdir -p build
gcc -O2 -Iengine -o build/eval_pc pc/eval_pc.c engine/pawn_int8.c -lm
python -I tools/tinypawn_blob.py --model MODEL_DIR --calib ref/calib.fen -o build/david.bin   # float -> int8
python -I tools/puzzles.py MODEL_DIR build/david.bin puzzles.csv                              # 10k puzzles, float and int8
```

`MODEL_DIR` is an unzipped float model from the release (`weights.bin`, `manifest.json`,
`config.json`, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)). A rebuilt blob can differ from the released
`david.bin` by one int8 step on a few weights (numpy rounding); its strength is the same, but the
measurements here use the released files. `puzzles.csv` is the 10k-puzzle file
from DeepMind's [searchless_chess](https://github.com/google-deepmind/searchless_chess).

<details><summary>What is in this repository</summary>

```
engine/            int8 inference + legal move generator in C, shared by everything below
firmware/esp8266/  David8266 (PlatformIO)      firmware/esp32s3/  GoliathS3 (PlatformIO)
firmware/usb/      USB UCI firmware for both chips (no Wi-Fi, 115200 baud)
web/               browser chessboard + one-click esptool-js flasher (Web Serial)
pc/                the same engine on a PC: bit-identical logits, used for every accuracy number below
mirror/            Lichess bot that runs the PC engine at the chip's pace (for a small server)
tools/             int8 conversion, reference implementation in numpy, puzzles, matches
train/             training and evaluation code (PyTorch)
bench/             on-chip RAM and multiply-add speed benchmark
docs/              architecture notes and the figures
```

</details>

## Numbers

| | David (ESP8266) | Goliath (ESP32-S3) | pawn (reference) |
|---|---|---|---|
| Parameters | 0.88M | 6.2M | 0.94M |
| Multiply-adds per move | ~55M | ~404M | ~55M |
| Time per move on the chip | 2.82 s | ~3.0 s | (laptop) |
| RAM used by the model (workspace) | 36.6 KB | 72.7 KB | |
| DeepMind 10k puzzles (float) | 77.5 % | 83.7 % | 74.6 % |
| DeepMind 10k puzzles (int8, C engine = chip) | 77.1 % | 83.6 % | |
| Elo on the fixed-strength Stockfish 19 scale (below) | ~2360 | ~2580 | ~2270 |
| Lichess blitz | ~1730 | ~1840 | |

### Against Stockfish

<p align="center"><img src="docs/img/tinypawn.gif" width="720" alt="One of the ESP8266's wins against Stockfish 19 at its 2500 Elo setting"></p>

Score against Stockfish 19 at a fixed `UCI_Elo`, 1000 games per level, 50 ms per move, pawn's protocol
(`train/match.py`), float models (int8 changes them by −9 ±10 Elo for David, +4 ±10 for Goliath, see below). All three were run on the same machine.

| Stockfish `UCI_Elo` | pawn | David | Goliath |
|---|---|---|---|
| 1600 | 85 % | 90 % | 97 % |
| 1900 | 70 % | 77 % | 91 % |
| 2200 | 54 % | 60 % | 79 % |
| 2500 | 41 % | 50 % | 67 % |
| 2800 | 22 % | 26 % | 35 % |
| **Estimated Elo** (pawn's formula, all five levels) | **2268** | **2363** | **2575** |

The estimate depends on which levels go in: on pawn's three levels (1600 to 2200) the same games give
2108 for pawn (its README says ~2109), 2180 for David and 2385 for Goliath. Limited-strength Stockfish
also often fails to convert won positions, so read these as "same scale as pawn"; the Lichess rating is
the one to trust. Played head to head (2000 games from neutral openings, chip int8 engine), David beats
pawn by 48 Elo and Goliath beats pawn by 183: smaller gaps than on the Stockfish scale, and the more
direct measure.

### Puzzles

The 10,000 Lichess puzzles from DeepMind's
[searchless_chess](https://github.com/google-deepmind/searchless_chess): a puzzle counts as solved only
if every move of the solution is found. Every row plays without search (one network call per move).
The bottom group comes from the DeepMind paper (Ruoss et al., [arXiv 2402.04494](https://arxiv.org/abs/2402.04494),
Table 1): models trained on far more data (about 15 billion Stockfish labels) and compute, and AlphaZero
and Leela also see the move history. Same puzzles, very different budgets.

| Model | Parameters | Puzzles |
|---|---|---|
| **Goliath** (int8) | 6.2M | **83.6 %** |
| **David** (int8, the ESP8266 build) | 0.88M | **77.1 %** |
| pawn ([README](https://github.com/d3xvn/pawn)) | 0.94M | 74.6 % |
| Chessformer GAB (as reported by pawn) | 2.5M | 61.5 % |
| *DeepMind paper:* | | |
| AlphaZero, policy network only | 27.6M | 56.1 % |
| Leela Chess Zero, policy network only | n/a | 88.6 % |
| DeepMind transformer | 9M | 88.9 % |
| DeepMind transformer | 270M | 95.4 % |

## How it works

<p align="center"><img src="docs/img/architecture.svg" width="900" alt="Architecture"></p>

**The model** is pawn's design: one token per square, a small transformer, and a policy head that
scores every from→to pair. The engine plays the best-scoring legal move. A value head gives the win
probability; the bot only uses it to avoid repeating positions when it is winning.

<p align="center"><img src="docs/img/tokens.svg" width="800" alt="How one token is built"></p>

**The one architectural change: line-of-sight masks.** Plain attention has to learn from data which
squares "see" each other. Here, four 0/1 masks are rebuilt from the board each move and every head
learns how much to use each one. The masks have no parameters and cost almost nothing on the chip.

<p align="center"><img src="docs/img/line_of_sight.svg" width="900" alt="Line-of-sight and x-ray masks"></p>

**Training.** Stockfish evaluations from the
[Lichess evaluation database](https://database.lichess.org/#evals) (418M positions, CC0), one pass.
Goliath trained for about 20 h on one GPU, then David (~12 h) learned from both the Stockfish labels and
Goliath's outputs (distillation). Details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and `train/`.

## Making it fit

The constraint: 955 KB of int8 weights, about 45 KB of free RAM once Wi-Fi is up, a 160 MHz core with
no floating-point unit, and a move every few seconds. Details in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#on-the-chip-esp8266).

<p align="center"><img src="docs/img/ram.svg" width="900" alt="RAM use during one move, and what is inside the workspace"></p>

| Trick | What it buys |
|---|---|
| **Weights never enter RAM** | 955 KB stream from flash through a 2.3 KB tile. Workspace: 36.6 KB. |
| **Network and model take turns** | TLS needs about 25 KB and does not fit next to the workspace. Close, think, reconnect (0.8 s). |
| **Integer hot path** | Matmuls, softmax and SiLU in integer math with small tables: 11.6 s to 3.75 s per move. |
| **Hand-written Xtensa kernel** | 2x2 output tile, 3.48 cycles per multiply-add, flash at 80 MHz quad: 3.75 s to 2.74 s (2.82 s with the final overflow guards). |
| **int16 residual, one exponent per square** | The residual spans several orders of magnitude (block 0 alone grows it about 5000×). Int8 costs 0.4 point (David) and 0.1 point (Goliath) on the puzzles. |
| **Bit-exact PC build** | The same C engine runs on a PC and gives identical logits, so every accuracy number here was measured off-chip. |

Cost of int8, measured with the C engine against the float model (puzzle scores are in [Numbers](#numbers)):

| | David | Goliath |
|---|---|---|
| Same best move as float (300 test positions) | 94.0 % | 95.3 % |
| Int8 vs float, 2000-game match | −9 Elo (±10) | +4 Elo (±10) |

<p align="center"><img src="docs/img/speed.svg" width="900" alt="Speed-ups on the ESP8266"></p>

## What helped, what didn't

From pawn to David, on the 10k puzzles (float, 1 seed per run, noise about ±0.4 pt; measured during training, so they can differ by 0.1 pt from the tables above):

| Step | Data | Puzzles |
|---|---|---|
| pawn, as released | 180M positions | 74.6 % |
| + line-of-sight and x-ray attention masks | 180M | 75.2 % |
| + more data | 418M | 76.0 % |
| + distillation from Goliath | 418M | 77.4 % |

## Limits

- **No game history.** The model sees only the current position, so it can't see a threefold
  repetition coming. When its value head says it is winning, the bot avoids moves that repeat a position.
- **Always promotes to a queen.**
- **Blitz 3+2 and slower.** About 3 s of thinking plus network time per move rules out bullet.

## Credits

- [pawn](https://github.com/d3xvn/pawn) by Deven Joshi (MIT): architecture, training recipe, match protocol.
- [Lichess evaluation database](https://database.lichess.org/#evals) (CC0).
- DeepMind [searchless_chess](https://github.com/google-deepmind/searchless_chess): puzzle benchmark, ChessBench.
- [Stockfish](https://stockfishchess.org/) for the evaluations and the matches.
- Piece images in the figures: Colin M.L. Burnett (Wikimedia Commons, BSD license).

License: MIT.
