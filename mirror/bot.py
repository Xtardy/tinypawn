#!/usr/bin/env python3
"""VM replica of a TinyPawn bot (david8266 on ESP8266, goliaths3 on ESP32-S3): same INT8 network, same move choice,
same pacing as the board. Settings via environment variables (BOT_UA, BLOB, PACE_S, FORCED_S...).

Token: LICHESS_TOKEN environment variable (systemd service EnvironmentFile, never printed).
One game at a time, like the ESP. When idle, challenges other bots to a rated game (MATCH=1).
"""
import http.client, json, os, random, ssl, sys, threading, time, ctypes, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
TOKEN = os.environ["LICHESS_TOKEN"]
HOST = "lichess.org"
UA = os.environ.get("BOT_UA", "david8266-vm")

# ESP8266 pacing: ~2.75 s compute + ~0.85 s send = ~3.6 s of clock per move.
PACE_S = float(os.environ.get("PACE_S", "3.35"))   # wait before sending (sending from the VM costs ~0.25 s)
FORCED_S = float(os.environ.get("FORCED_S", "0.6"))  # forced move: the ESP does not compute, it only sends
LOW_MARGIN_S = 2.5                                  # below pace + margin, play without waiting
# ESP acceptance rule: (limit + 60·inc)·2 >= 60·9  → 3+2 and 5+0 yes, 3+0 and 3+1 no.
TC_MOVES, MOVE_COST_S = 60, 4.5
# Challenges to other bots
MATCH = os.environ.get("MATCH", "1") == "1"
IDLE_S = int(os.environ.get("IDLE_S", "600"))          # idle time before looking for an opponent
RATING_WINDOW = int(os.environ.get("RATING_WINDOW", "300"))
RECHALLENGE_S = 6 * 3600
RATING_SEED = int(os.environ.get("RATING_SEED", "1700"))  # assumed level while the rating is provisional                                 # no two challenges to the same bot within 6 h
MATCH_TCS = [(300, 0), (180, 2)]
# Preferred opponents (human-like play): challenged first when online, regardless of rating window.
PREFER = [u for u in os.environ.get("PREFER", "maia1,maia5,maia9,maia2200_10n,maia9_10n,maia9_30n").split(",") if u]
PREFER_RECHALLENGE_S = int(os.environ.get("PREFER_RECHALLENGE_S", "3600"))


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ engine
lib = ctypes.CDLL(os.path.join(HERE, "libpawnvm.so"))
lib.vm_think.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                         ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)]
if lib.vm_init(os.path.join(HERE, os.environ.get("BLOB", "david.bin")).encode()) != 0:
    sys.exit("unreadable blob")
engine_lock = threading.Lock()


def think(fen, moves):
    out = ctypes.create_string_buffer(6)
    v, stm = ctypes.c_float(), ctypes.c_int()
    with engine_lock:
        n = lib.vm_think(fen.encode(), moves.encode(), out, ctypes.byref(v), ctypes.byref(stm))
    return n, out.value.decode(), v.value


# ------------------------------------------------------------------ network
CTX = ssl.create_default_context()


def request(method, path, body=None, timeout=15):
    """Simple request; returns (code, text)."""
    c = http.client.HTTPSConnection(HOST, timeout=timeout, context=CTX)
    h = {"Authorization": "Bearer " + TOKEN, "User-Agent": UA}
    data = None
    if body is not None:
        data = urllib.parse.urlencode(body)
        h["Content-Type"] = "application/x-www-form-urlencoded"
    try:
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        return r.status, r.read().decode("utf-8", "replace")
    except (OSError, http.client.HTTPException) as e:
        log("network", method, path, type(e).__name__)
        return 0, ""
    finally:
        c.close()


class HTTPStatus(Exception):
    pass


def stream(path, timeout=30):
    """Generator of ndjson lines (None = keep-alive). Raises OSError if the stream drops."""
    c = http.client.HTTPSConnection(HOST, timeout=timeout, context=CTX)
    c.request("GET", path, headers={"Authorization": "Bearer " + TOKEN, "User-Agent": UA})
    r = c.getresponse()
    if r.status != 200:
        r.read()
        c.close()
        raise HTTPStatus(r.status)
    try:
        while True:
            line = r.readline()
            if not line:
                return
            line = line.strip()
            yield json.loads(line) if line else None
    finally:
        c.close()


# ------------------------------------------------------------------ state
me = {"id": "", "blitz": 1500}
busy = threading.Event()          # at least one game in progress
active = set()                    # games in progress (normally just one)
pending = [None]                  # challenge sent, pending
last_activity = [time.time()]
challenged = {}                   # bot -> date of the last challenge


def tc_ok(tc):
    if tc.get("type") != "clock":
        return False               # no correspondence: the ESP plays one game at a time
    lim, inc = tc.get("limit", 0), tc.get("increment", 0)
    return (lim + TC_MOVES * inc) >= TC_MOVES * MOVE_COST_S


def answer_challenge(ch):
    cid = ch["id"]
    who = (ch.get("challenger") or {}).get("id", "")
    if who == me["id"]:
        return                     # our own challenges
    var = (ch.get("variant") or {}).get("key", "")
    tc = ch.get("timeControl") or {}
    reason = None
    if var not in ("standard", "fromPosition"):
        reason = "standard"
    elif tc.get("type") != "clock":
        reason = "timeControl"
    elif not tc_ok(tc):
        reason = "tooFast"
    elif busy.is_set():
        reason = "later"
    log("challenge", cid, "from", who, var, tc.get("show", tc.get("type")), "->", reason or "accepted")
    if reason:
        request("POST", f"/api/challenge/{cid}/decline", {"reason": reason})
    else:
        request("POST", f"/api/challenge/{cid}/accept")


def play_game(gid):
    log("game", gid)
    fen, color, fails = "startpos", 0, 0
    try:
        while fails < 8:
            try:
                for ev in stream(f"/api/bot/game/stream/{gid}"):
                    if ev is None:
                        continue
                    t_recv = time.monotonic()
                    if ev.get("type") == "gameFull":
                        fen = ev.get("initialFen") or "startpos"
                        color = 0 if (ev.get("white") or {}).get("id", "").lower() == me["id"] else 1
                        st = ev.get("state") or {}
                    elif ev.get("type") == "gameState":
                        st = ev
                    else:
                        continue
                    status = st.get("status", "started")
                    if status not in ("started", "created"):
                        log("game over:", status, st.get("winner", ""))
                        return
                    moves = st.get("moves", "")
                    nply = len(moves.split()) if moves else 0
                    stm = (nply + (1 if " b " in fen else 0)) % 2
                    if stm != color:
                        continue
                    n, uci, v = think(fen, moves)
                    if n < 0:
                        log("unreadable position", n)
                        return
                    if n == 0:
                        continue
                    left = st.get("btime" if color else "wtime")
                    pace = FORCED_S if n == 1 else PACE_S
                    if left is not None and left / 1000 - (time.monotonic() - t_recv) < pace + LOW_MARGIN_S:
                        pace = 0       # clock low: play immediately (same move, no waiting)
                    wait = pace - (time.monotonic() - t_recv)
                    if wait > 0:
                        time.sleep(wait)
                    for _ in range(3):
                        code, _ = request("POST", f"/api/bot/game/{gid}/move/{uci}")
                        if code in (200, 400):
                            break
                        time.sleep(1)
                    log(f"move {uci} ({n} legal moves, estimated win {100 / (1 + 2.718281828 ** -v):.0f} %)"
                        f" sent at +{time.monotonic() - t_recv:.2f} s -> {code}")
                    fails = 0
                return         # stream ended cleanly: game finished
            except HTTPStatus as e:
                code = e.args[0] if e.args else 0
                if code == 404:
                    return
                fails += 1
                time.sleep(60 if code == 429 else 3)
            except (OSError, http.client.HTTPException, ValueError) as e:
                fails += 1
                log("game stream cut:", type(e).__name__)
                time.sleep(2)
        log("giving up on the game stream")
    finally:
        last_activity[0] = time.time()
        active.discard(gid)
        if not active:
            busy.clear()


def refresh_account():
    code, txt = request("GET", "/api/account")
    if code != 200:
        return False
    a = json.loads(txt)
    me["id"] = a["id"]
    bz = (a.get("perfs") or {}).get("blitz") or {}
    # Lichess starts bots at a provisional 3000: while < 20 games, we start from a realistic estimate
    me["blitz"] = bz.get("rating", RATING_SEED) if bz.get("games", 0) >= 20 and not bz.get("prov") else RATING_SEED
    log("account", a["id"], "title", a.get("title"), "blitz", me["blitz"])
    return True


def matchmaker():
    """If idle for IDLE_S, challenges an online bot of similar level (rated game, 5+0 or 3+2)."""
    while True:
        time.sleep(30)
        try:
            match_once()
        except Exception as e:  # the opponent finder must never crash
            log("matchmaker :", type(e).__name__, e)


def match_once():
    if not MATCH or busy.is_set() or time.time() - last_activity[0] < IDLE_S:
        return
    refresh_account()
    code, txt = request("GET", "/api/bot/online?nb=200", timeout=30)
    if code != 200:
        return
    cands, pref = [], []
    for line in txt.splitlines():
        if not line.strip():
            continue
        u = json.loads(line)
        if u.get("id") == me["id"] or u.get("disabled") or u.get("tosViolation"):
            continue
        if u["id"] in PREFER:
            pr = ((u.get("perfs") or {}).get("blitz") or {}).get("rating") or 0
            # more than 400 points below us, the score saturates (> 90 %): the game teaches nothing
            if pr >= me["blitz"] - 400 and time.time() - challenged.get(u["id"], 0) >= PREFER_RECHALLENGE_S:
                pref.append((u["id"], pr))
            continue
        r = ((u.get("perfs") or {}).get("blitz") or {}).get("rating")
        if r is None or abs(r - me["blitz"]) > RATING_WINDOW:
            continue
        if time.time() - challenged.get(u["id"], 0) < RECHALLENGE_S:
            continue
        cands.append((u["id"], r))
    last_activity[0] = time.time()   # next attempt in IDLE_S, accepted or not
    if not cands and not pref:
        log("no bot online within +/-", RATING_WINDOW)
        return
    if pref:   # Maia first: closest to our rating (scale that rises with David)
        pref.sort(key=lambda x: abs(x[1] - me["blitz"]))
        opp, r = pref[0]
    else:
        opp, r = random.choice(cands)
    lim, inc = random.choice(MATCH_TCS)
    challenged[opp] = time.time()
    code, txt = request("POST", f"/api/challenge/{opp}",
                      {"rated": "true", "clock.limit": lim, "clock.increment": inc,
                       "color": "random", "variant": "standard"})
    log(f"challenge sent to {opp} ({r}) in {lim // 60}+{inc} -> {code}")
    if code == 200:
        try:
            j = json.loads(txt)
            pending[0] = (j.get("challenge") or j).get("id")
        except ValueError:
            pass


def main():
    while not refresh_account():
        time.sleep(10)
    threading.Thread(target=matchmaker, daemon=True).start()
    while True:
        try:
            for ev in stream("/api/stream/event", timeout=30):
                if ev is None:
                    continue
                t = ev.get("type")
                if t == "challenge":
                    answer_challenge(ev["challenge"])
                elif t == "gameStart":
                    gid = (ev.get("game") or {}).get("gameId") or (ev.get("game") or {}).get("id")
                    if pending[0] and pending[0] != gid:   # a DIFFERENT pending challenge: cancel it
                        request("POST", f"/api/challenge/{pending[0]}/cancel")   # (cancelling the accepted challenge
                    pending[0] = None                                            #  = cancelling the game!)
                    if gid and gid not in active:      # stream reconnected: games in progress are resent
                        last_activity[0] = time.time()
                        active.add(gid)
                        busy.set()
                        threading.Thread(target=play_game, args=(gid,), daemon=True).start()
                elif t == "challengeDeclined":
                    c = ev.get("challenge") or {}
                    dest = (c.get("destUser") or {}).get("id")
                    why = c.get("declineReasonKey") or c.get("declineReason", "")
                    log("challenge declined by", dest, ":", why)
                    if dest and "later" not in str(why).lower():
                        challenged[dest] = time.time() + 7 * 86400   # outright refusal: not before 7 days
        except HTTPStatus as e:
            code = e.args[0] if e.args else 0
            log("event stream :", code)
            time.sleep(60 if code == 429 else 5)
        except (OSError, http.client.HTTPException, ValueError) as e:
            log("event stream cut:", type(e).__name__)
            time.sleep(5)


if __name__ == "__main__":
    main()
