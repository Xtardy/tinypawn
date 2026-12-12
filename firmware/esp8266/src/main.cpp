// TinyPawn Lichess bot on ESP8266: Wi-Fi + TLS (BearSSL) + move generator + INT8 inference.
// Only one thing at a time in RAM: either a TLS connection (~27 KB) or the workspace (~43 KB).
// Weights: TinyPawn blob written at 0x200000 (tools/tinypawn_blob.py).
#include <Arduino.h>
#include <ESP8266WiFi.h>
#include <WiFiClientSecureBearSSL.h>
#include <time.h>
#include "pawn_int8.h"
#include "chess_pos.h"
#include "roots.h"
#include <core_esp8266_waveform.h>
#if __has_include("secrets.h")
#include "secrets.h"
#elif defined(DEMO_MOVES)  // the offline demo never connects
#define WIFI_SSID ""
#define WIFI_PASS ""
#define LICHESS_TOKEN ""
#else
#error "Create include/secrets.h from include/secrets.h.example"
#endif

#define LOG(fmt, ...) Serial.printf_P(PSTR("[bot] " fmt "\n"), ##__VA_ARGS__)

static const uint32_t BLOB_ADDR = 0x200000;
static const int LINE_MAX = 6144;          // one ndjson line (gameFull of a long game ~ 4 KB)
// Pacing: we accept if limit + 60 x increment covers 60 moves at MOVE_COST_S (compute ~2.8 s + send ~0.9 s
// + stream reopening if the opponent moves immediately). 3+2 and 5+0 pass, 3+0 and 3+1 do not.
static const long MOVE_COST_S = 4.5 * 2, MOVE_COST_DIV = 2, TC_MOVES = 60;
static const uint32_t NET_MARGIN_MS = 2500;  // move send + margin, added to the measured compute time
static const char HOST[] PROGMEM = "lichess.org";

extern "C" void pawn_yield(void) { yield(); }
static void rd(uint32_t off, void *dst, uint32_t n) { ESP.flashRead(BLOB_ADDR + off, (uint32_t *)dst, n); }

// Blue LED of the ESP-12E module (GPIO2, on when low): blinks while a move is computed.
// The waveform generator runs on a timer1 interrupt, so it blinks even during the blocking inference.
static const uint8_t LED_PIN = 2;
static const uint32_t LED_HALF_US = 70000;  // ~7 Hz
static void led_think(bool on) {
  if (on) startWaveform(LED_PIN, LED_HALF_US, LED_HALF_US);
  else { stopWaveform(LED_PIN); digitalWrite(LED_PIN, HIGH); }
}

// ---------------------------------------------------------------- network
static BearSSL::Session g_sess;
static BearSSL::X509List *g_ta;
static BearSSL::WiFiClientSecure *g_cli;
static bool g_chunked;
static long g_left;   // bytes left in the current chunk (chunked)
static char *g_line;  // line buffer, allocated only during network phases
static char g_me[40];

static void line_buf(bool on) {
  if (on && !g_line) g_line = (char *)malloc(LINE_MAX);
  if (!on && g_line) { free(g_line); g_line = nullptr; }
}

static void net_close() {
  if (g_cli) { g_cli->abort(); delete g_cli; g_cli = nullptr; }  // RST: no TIME_WAIT holding ~200 bytes per connection
}

static int raw_read(uint32_t timeout) {  // byte, -1 timeout, -2 connection closed
  uint32_t t0 = millis();
  while (!g_cli->available()) {
    if (!g_cli->connected()) return -2;
    if (millis() - t0 > timeout) return -1;
    delay(5);
  }
  return g_cli->read();
}

static int raw_line(char *b, int max, uint32_t timeout) {
  int n = 0;
  for (;;) {
    int c = raw_read(timeout);
    if (c < 0) return c;
    if (c == '\n') break;
    if (c != '\r' && n < max - 1) b[n++] = (char)c;
  }
  b[n] = 0;
  return n;
}

static int body_read(uint32_t timeout) {
  if (!g_chunked) return raw_read(timeout);
  if (g_left == 0) {
    char h[16];
    int n;
    do { n = raw_line(h, sizeof h, timeout); } while (n == 0);  // CRLF after the previous chunk
    if (n < 0) return n;
    g_left = strtol(h, nullptr, 16);
    if (g_left == 0) return -2;  // end of stream
  }
  int c = raw_read(timeout);
  if (c >= 0) g_left--;
  return c;
}

// Body line (ndjson). Returns the length, -1 timeout, -2 end. Line too long: truncated.
static int read_line(uint32_t timeout) {
  int n = 0;
  for (;;) {
    int c = body_read(timeout);
    if (c < 0) return n ? n : c;
    if (c == '\n') break;
    if (n < LINE_MAX - 1) g_line[n++] = (char)c;
  }
  g_line[n] = 0;
  return n;
}

// Opens an HTTPS request; returns the HTTP code (<0 on connection failure).
static int net_open(const char *method, const char *path) {
  net_close();
  g_cli = new BearSSL::WiFiClientSecure();
  g_cli->setTrustAnchors(g_ta);
  g_cli->setSession(&g_sess);
  g_cli->setBufferSizes(16384, 512);  // lichess.org does not support MFLN: 16 KB receive buffer
  g_cli->setTimeout(15000);
  uint32_t t0 = millis();
  char host[16];
  strcpy_P(host, HOST);
  if (!g_cli->connect(host, 443)) {
    char err[80];
    int e = g_cli->getLastSSLError(err, sizeof err);
    LOG("TLS connection failed (%d %s), heap %u", e, err, ESP.getFreeHeap());
    net_close();
    return -1;
  }
  uint32_t t1 = millis();
  char req[256];
  int n = snprintf_P(req, sizeof req,
                     PSTR("%s %s HTTP/1.1\r\nHost: lichess.org\r\nAuthorization: Bearer %s\r\n"
                          "User-Agent: TinyPawn-ESP8266\r\nAccept: application/x-ndjson\r\n"
                          "Content-Length: 0\r\nConnection: close\r\n\r\n"),
                     method, path, LICHESS_TOKEN);
  g_cli->write((const uint8_t *)req, n);
  char h[128];
  if (raw_line(h, sizeof h, 15000) < 0) { net_close(); return -1; }
  int code = atoi(h + 9);
  g_chunked = false;
  g_left = 0;
  for (;;) {
    int k = raw_line(h, sizeof h, 15000);
    if (k < 0) { net_close(); return -1; }
    if (k == 0) break;
    if (!strncasecmp_P(h, PSTR("transfer-encoding:"), 18) && strcasestr(h, "chunked")) g_chunked = true;
  }
  LOG("%s %s -> %d (TLS %lu ms, total %lu ms, heap %u)", method, path, code, t1 - t0, millis() - t0,
      ESP.getFreeHeap());
  return code;
}

// ---------------------------------------------------------------- minimal JSON
static const char *jfind(const char *s, const char *pat) {
  const char *p = strstr(s, pat);
  return p ? p + strlen(pat) : nullptr;
}
static bool jstr(const char *s, const char *key, char *out, int n) {  // "key":"value"
  if (!s) return false;
  char pat[40];
  snprintf(pat, sizeof pat, "\"%s\":\"", key);
  const char *p = jfind(s, pat);
  if (!p) return false;
  int i = 0;
  while (*p && *p != '"' && i < n - 1) out[i++] = *p++;
  out[i] = 0;
  return true;
}
static long jnum(const char *s, const char *key, long def) {
  if (!s) return def;
  char pat[40];
  snprintf(pat, sizeof pat, "\"%s\":", key);
  const char *p = jfind(s, pat);
  return p ? atol(p) : def;
}

// ---------------------------------------------------------------- game
static pos_t g_init, g_pos;
static uint16_t g_hist[128];  // hashes (16 bits) of positions since the last irreversible move
static int g_nh;
static int g_color;  // 0 white, 1 black
static long g_clock_ms = -1;         // our remaining time at the last received state (-1: no clock)
static uint32_t g_clock_at;          // millis() when this state was received
static uint32_t g_think_ms = 3000;   // last measured compute time

static bool replay(const char *moves) {  // moves : "e2e4 e7e5 ..." terminated by '"' or 0
  g_pos = g_init;
  g_nh = 0;
  g_hist[g_nh++] = (uint16_t)pos_hash(&g_pos);
  const char *p = moves;
  while (p && *p && *p != '"') {
    while (*p == ' ') p++;
    if (!*p || *p == '"') break;
    char u[6] = {0};
    int i = 0;
    while (*p && *p != ' ' && *p != '"' && i < 5) u[i++] = *p++;
    move_t m;
    if (pos_parse_uci(&g_pos, u, &m)) { LOG("illegal move received: %s", u); return false; }
    pos_make(&g_pos, m);
    if (g_pos.half == 0) g_nh = 0;
    if (g_nh < 128) g_hist[g_nh++] = (uint16_t)pos_hash(&g_pos);
  }
  return true;
}

static bool seen(uint16_t h) {
  for (int i = 0; i < g_nh; i++)
    if (g_hist[i] == h) return true;
  return false;
}

// Picks a move: policy argmax; if the value > 0.6 we avoid repeating a position.
static int material(const pos_t *p) {  // material of the side to move minus the opponent's
  static const int8_t V[7] = {0, 1, 3, 3, 5, 9, 0};
  int s = 0;
  for (int i = 0; i < 64; i++)
    if (p->sq[i]) s += ((p->sq[i] >> 3) == p->stm ? 1 : -1) * V[p->sq[i] & 7];
  return s;
}
// Emergency move (clock nearly empty): material over 2 plies, mate in 1 played, stalemate avoided if we are ahead.
static bool quick_move(char uci[6]) {
  move_t mv[256], rep[256];
  int n = pos_legal(&g_pos, mv);
  if (n <= 0) return false;
  int best = 0, bs = -1000000, lead = material(&g_pos);
  for (int i = 0; i < n; i++) {
    pos_t q = g_pos;
    pos_make(&q, mv[i]);
    int nr = pos_legal(&q, rep), sc;
    if (nr == 0) sc = pos_in_check(&q) ? 100000 : (lead > 0 ? -50000 : 0);
    else {
      sc = 1000000;
      for (int k = 0; k < nr; k++) {
        pos_t q2 = q;
        pos_make(&q2, rep[k]);
        int m = material(&q2);  // q2: we are to move again
        if (m < sc) sc = m;
      }
      sc = sc * 4 + (pos_in_check(&q) ? 1 : 0);
    }
    if (sc > bs) { bs = sc; best = i; }
    yield();
  }
  pos_uci(mv[best], uci);
  return true;
}

static bool think(char uci[6]) {
  uint8_t board[64];
  int c, e, n;
  uint16_t *idx;
  move_t *mv;
  {  // 256-entry lists on the stack, then exact-size copies on the heap
    uint16_t ti[256];
    move_t tm[256];
    n = pos_encode(&g_pos, board, &c, &e, ti, tm);
    if (n <= 0) return false;
    idx = (uint16_t *)malloc(n * 2);
    mv = (move_t *)malloc(n * 2);
    memcpy(idx, ti, n * 2);
    memcpy(mv, tm, n * 2);
  }
  if (n == 1) { pos_uci(mv[0], uci); free(idx); free(mv); LOG("forced move %s", uci); return true; }
  float *lg = (float *)malloc(n * sizeof(float));
  uint32_t heap = ESP.getFreeHeap(), blk = ESP.getMaxFreeBlockSize();
  void *ws = pawn_ws_new();
  if (!ws || !lg) {
    pawn_ws_free(ws);
    LOG("not enough memory (heap %u, block %u, need %u): restarting", heap, blk, pawn_ws_size());
    delay(100);
    ESP.restart();
  }
  uint32_t t0 = millis();
  float v = 0;
  led_think(true);
  int r = pawn_forward(rd, ws, board, c, e, idx, n, lg, &v);
  led_think(false);
  uint32_t dt = millis() - t0;
  g_think_ms = dt;
  pawn_ws_free(ws);
  if (r) { LOG("pawn_forward = %d (incompatible blob?)", r); free(lg); free(idx); free(mv); return false; }
  const float pw = 1.f / (1.f + expf(-v));
  int best = -1;
  for (int pass = 0; pass < 2 && best < 0; pass++)
    for (int i = 0; i < n; i++) {
      if (best >= 0 && lg[i] <= lg[best]) continue;
      if (pass == 0 && pw > 0.6f) {
        pos_t q = g_pos;
        pos_make(&q, mv[i]);
        if (seen((uint16_t)pos_hash(&q))) continue;
      }
      best = i;
    }
  pos_uci(mv[best], uci);
  LOG("move %s (logit %.2f, estimated win %.0f %%, %d legal moves) in %lu ms, heap before %u / block %u", uci, lg[best],
      100 * pw, n, dt, heap, blk);
  free(lg); free(idx); free(mv);
  return true;
}

static bool process_state(const char *s, bool *over, bool *my_turn) {
  char st[24];
  if (jstr(s, "status", st, sizeof st) && strcmp(st, "started") && strcmp(st, "created")) {
    LOG("game over: %s", st);
    *over = true;
    return true;
  }
  g_clock_ms = jnum(s, g_color ? "btime" : "wtime", -1);
  g_clock_at = millis();
  const char *mv = jfind(s, "\"moves\":\"");
  if (!replay(mv)) return false;
  *my_turn = g_pos.stm == g_color;
  return true;
}

static void play_game(const char *id) {
  char path[64], uci[6];
  int fails = 0;
  LOG("game %s", id);
  for (;;) {
    line_buf(true);
    snprintf_P(path, sizeof path, PSTR("/api/bot/game/stream/%s"), id);
    int code = net_open("GET", path);
    if (code != 200) {
      net_close();
      if (code == 404 || ++fails > 8) { LOG("giving up on the game stream (%d)", code); line_buf(false); return; }
      delay(code == 429 ? 60000 : 3000);
      continue;
    }
    bool over = false, my_turn = false, ok = true;
    for (;;) {
      int n = read_line(30000);
      if (n < 0) { ok = false; break; }  // stream cut: reconnecting
      if (n == 0) continue;               // empty line = keep-alive
      char type[16] = "";
      jstr(g_line, "type", type, sizeof type);
      if (!strcmp(type, "gameFull")) {
        char fen[100];
        if (jstr(g_line, "initialFen", fen, sizeof fen) && strcmp(fen, "startpos")) {
          if (pos_set_fen(&g_init, fen)) { LOG("unreadable initial FEN"); over = true; break; }
        } else {
          pos_start(&g_init);
        }
        char wid[40] = "";
        jstr(jfind(g_line, "\"white\":{"), "id", wid, sizeof wid);
        g_color = strcasecmp(wid, g_me) ? 1 : 0;
        if (!process_state(jfind(g_line, "\"state\":{"), &over, &my_turn)) { over = true; break; }
      } else if (!strcmp(type, "gameState")) {
        if (!process_state(g_line, &over, &my_turn)) { over = true; break; }
      } else {
        continue;  // chatLine, opponentGone...
      }
      if (over || my_turn) break;
    }
    net_close();
    if (over) { line_buf(false); return; }
    if (!ok || !my_turn) { delay(500); continue; }
    fails = 0;
    line_buf(false);  // free everything before inference
    long left = g_clock_ms < 0 ? -1 : g_clock_ms - (long)(millis() - g_clock_at);
    if (left >= 0 && left < (long)(g_think_ms + NET_MARGIN_MS)) {
      if (!quick_move(uci)) { LOG("no move"); return; }
      LOG("clock %ld ms: emergency move %s", left, uci);
    } else if (!think(uci)) { LOG("no move"); return; }
    snprintf_P(path, sizeof path, PSTR("/api/bot/game/%s/move/%s"), id, uci);
    for (int k = 0; k < 3; k++) {
      code = net_open("POST", path);
      net_close();
      if (code == 200 || code == 400) break;  // 400: move rejected (game finished in the meantime...)
      delay(1000);
    }
  }
}

// ---------------------------------------------------------------- challenges and events
static void answer_challenge(const char *line) {
  const char *ch = jfind(line, "\"challenge\":{");
  char id[16], who[40] = "", var[24] = "", tc[16] = "";
  if (!jstr(ch, "id", id, sizeof id)) return;
  jstr(jfind(ch, "\"challenger\":{"), "id", who, sizeof who);
  if (!strcasecmp(who, g_me)) return;  // our own challenges
  jstr(jfind(ch, "\"variant\":{"), "key", var, sizeof var);
  const char *tco = jfind(ch, "\"timeControl\":{");
  jstr(tco, "type", tc, sizeof tc);
  long lim = jnum(tco, "limit", 0), inc = jnum(tco, "increment", 0);
  const char *reason = nullptr;
  if (strcmp(var, "standard") && strcmp(var, "fromPosition")) reason = "standard";
  else if (!strcmp(tc, "clock") && (lim + TC_MOVES * inc) * MOVE_COST_DIV < TC_MOVES * MOVE_COST_S) reason = "tooFast";
  LOG("challenge %s from %s : %s, %s %ld+%ld -> %s", id, who, var, tc, lim, inc, reason ? reason : "accepted");
  net_close();
  char path[80];
  if (reason) snprintf_P(path, sizeof path, PSTR("/api/challenge/%s/decline?reason=%s"), id, reason);
  else snprintf_P(path, sizeof path, PSTR("/api/challenge/%s/accept"), id);
  net_open("POST", path);
  net_close();
}

static bool get_account() {
  line_buf(true);
  int code = net_open("GET", "/api/account");
  bool ok = false;
  if (code == 200 && read_line(15000) > 0) {
    ok = jstr(g_line, "id", g_me, sizeof g_me);
    char title[8] = "";
    jstr(g_line, "title", title, sizeof title);
    LOG("account %s (title %s)", g_me, title[0] ? title : "none: upgrade the account to BOT!");
  }
  net_close();
  line_buf(false);
  return ok;
}

static void wifi_up() {
  if (WiFi.status() == WL_CONNECTED) return;
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED) {
    if (millis() - t0 > 30000) { LOG("Wi-Fi unreachable, restarting"); ESP.restart(); }
    delay(200);
  }
  LOG("Wi-Fi OK, IP %s", WiFi.localIP().toString().c_str());
}

#ifdef DEMO_MOVES
// Offline demo mode (for filming): replays a real Lichess game of the bot and recomputes each of its moves
// on the board, LED blinking during computation. Checks that the move found is the one played online.
static const char DEMO[] PROGMEM = DEMO_MOVES;
static void demo_game() {
  static char moves[512];
  strncpy_P(moves, DEMO, sizeof moves - 1);
  int total = 0;
  for (char *q = moves; *q; q++) if (*q == ' ') total++;
  total++;
  pos_start(&g_init);
  LOG("DEMO start, %d plies, David plays %s", total, DEMO_COLOR ? "black" : "white");
  char buf[512];
  int ok = 0, nd = 0;
  for (int ply = 0; ply < total; ply++) {
    // prefix of the first ply moves
    int sp = 0, k = 0;
    for (; moves[k] && sp < ply; k++) if (moves[k] == ' ') sp++;
    memcpy(buf, moves, k); buf[k] = 0;
    char expect[6] = {0};
    for (int i = 0; i < 5 && moves[k + i] && moves[k + i] != ' '; i++) expect[i] = moves[k + i];
    if (!replay(buf)) { LOG("DEMO replay impossible"); return; }
    if ((ply & 1) != DEMO_COLOR) {
      LOG("DEMO ply %d opponent %s", ply + 1, expect);
      delay(DEMO_OPP_MS);
      continue;
    }
    char uci[6];
    uint32_t t0 = millis();
    if (!think(uci)) { LOG("DEMO no move"); return; }
    nd++;
    bool same = !strcmp(uci, expect);
    ok += same;
    LOG("DEMO ply %d david %s expected %s %s %lu ms", ply + 1, uci, expect, same ? "OK" : "DIFF", millis() - t0);
    delay(DEMO_PAUSE_MS);
  }
  LOG("DEMO end: %d/%d moves identical to the recorded game", ok, nd);
}
#endif

void setup() {
  Serial.begin(115200);
  delay(200);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH);
#ifdef DEMO_MOVES
  WiFi.persistent(false);
  WiFi.mode(WIFI_OFF);
  LOG("TinyPawn demo, blob %u B, free heap %u", pawn_blob_size(), ESP.getFreeHeap());
  return;
#endif
  LOG("TinyPawn bot, blob %u B, workspace %u B, free heap %u", pawn_blob_size(), pawn_ws_size(),
      ESP.getFreeHeap());
  LOG("boot: %s", ESP.getResetInfo().c_str());
  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  wifi_up();
  configTime(0, 0, "pool.ntp.org", "time.google.com");
  while (time(nullptr) < 1700000000) delay(200);  // the time is used to verify certificates
  {
    char *pem = (char *)malloc(strlen_P(GTS_Root_R1) + 1);
    strcpy_P(pem, GTS_Root_R4);
    g_ta = new BearSSL::X509List(pem);
    strcpy_P(pem, GTS_Root_R1);
    g_ta->append(pem);
    strcpy_P(pem, GTS_WE1);
    g_ta->append(pem);
    free(pem);
  }
  while (!get_account()) delay(10000);
  LOG("ready, free heap %u, largest block %u", ESP.getFreeHeap(), ESP.getMaxFreeBlockSize());
}

void loop() {
#ifdef DEMO_MOVES
  demo_game();
  delay(DEMO_RESTART_MS);
  return;
#endif
  wifi_up();
  line_buf(true);
  int code = net_open("GET", "/api/stream/event");
  if (code != 200) { net_close(); delay(code == 429 ? 60000 : 5000); return; }
  for (;;) {
    int n = read_line(20000);  // keep-alive every ~6 s
    if (n < 0) break;
    if (n == 0) continue;
    char type[24] = "";
    jstr(g_line, "type", type, sizeof type);
    if (!strcmp(type, "challenge")) { answer_challenge(g_line); break; }
    if (!strcmp(type, "gameStart")) {
      char id[16];
      if (jstr(jfind(g_line, "\"game\":{"), "gameId", id, sizeof id) ||
          jstr(jfind(g_line, "\"game\":{"), "id", id, sizeof id)) {
        net_close();
        play_game(id);
      }
      break;
    }
  }
  net_close();
  delay(500);
}
