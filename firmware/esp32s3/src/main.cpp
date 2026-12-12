// TinyPawn Lichess bot "Goliath" on ESP32-S3: Wi-Fi + TLS (mbedTLS) + move generator + INT8 inference (PIE).
// Same game logic as bot8266 (David). Differences: weights in PSRAM ("blob" partition), workspace
// allocated once, game stream kept open during computation, moves sent over a persistent connection.
#include <Arduino.h>
#include <WiFi.h>
#include <NetworkClientSecure.h>
#include <esp_partition.h>
#include <esp_wifi.h>
#include <time.h>
#include "pawn_int8.h"
#include "chess_pos.h"
#include "roots.h"
#if __has_include("secrets.h")
#include "secrets.h"
#else
#error "Create include/secrets.h (WIFI_SSID, WIFI_PASS, LICHESS_TOKEN)"
#endif

#define LOG(fmt, ...) Serial.printf("[bot] " fmt "\n", ##__VA_ARGS__)

static const int LINE_CAP = 16384;
// Pacing: like David (limit + 60 x increment covers 60 moves at 4.5 s) -> 3+2 and 5+0 yes, 3+0 and 3+1 no.
static const long MOVE_COST_S = 4.5 * 2, MOVE_COST_DIV = 2, TC_MOVES = 60;
static const uint32_t NET_MARGIN_MS = 2000;
static const char HOST[] = "lichess.org";

static uint8_t *g_blob;
static void *g_ws;
static void rd(uint32_t off, void *dst, uint32_t n) { memcpy(dst, g_blob + off, n); }
extern "C" void pawn_yield(void) {}

// ---------------------------------------------------------------- network
static char *g_ca;              // trust anchors (concatenated PEMs)
struct Conn {
  NetworkClientSecure *c = nullptr;
  bool chunked = false;
  long left = 0;                // bytes left in the chunk (chunked) or body (Content-Length)
  long clen = -1;
  bool close_after = false;
};
static Conn g_st;               // stream (events or game)
static Conn g_po;               // short requests (moves, challenges), persistent connection
static char *g_line;
static char g_me[40];
static uint8_t g_ap[6];
static int g_ap_ch, g_ap_rssi;

static void cclose(Conn &k) {
  if (k.c) { k.c->stop(); delete k.c; k.c = nullptr; }
}
static int raw_read(Conn &k, uint32_t timeout) {  // byte, -1 timeout, -2 connection closed
  uint32_t t0 = millis();
  while (!k.c->available()) {
    if (!k.c->connected()) return -2;
    if (millis() - t0 > timeout) return -1;
    delay(2);
  }
  return k.c->read();
}
static int raw_line(Conn &k, char *b, int max, uint32_t timeout) {
  int n = 0;
  for (;;) {
    int c = raw_read(k, timeout);
    if (c < 0) return c;
    if (c == '\n') break;
    if (c != '\r' && n < max - 1) b[n++] = (char)c;
  }
  b[n] = 0;
  return n;
}
static int body_read(Conn &k, uint32_t timeout) {
  if (!k.chunked) {
    if (k.clen >= 0) { if (k.left <= 0) return -2; int c = raw_read(k, timeout); if (c >= 0) k.left--; return c; }
    return raw_read(k, timeout);
  }
  if (k.left == 0) {
    char h[16];
    int n;
    do { n = raw_line(k, h, sizeof h, timeout); } while (n == 0);
    if (n < 0) return n;
    k.left = strtol(h, nullptr, 16);
    if (k.left == 0) { raw_line(k, h, sizeof h, 1000); k.left = -1; return -2; }  // end: final CRLF consumed
  }
  if (k.left < 0) return -2;
  int c = raw_read(k, timeout);
  if (c >= 0) k.left--;
  return c;
}
static int read_line_c(Conn &k, uint32_t timeout) {
  int n = 0;
  for (;;) {
    int c = body_read(k, timeout);
    if (c < 0) return n ? n : c;
    if (c == '\n') break;
    if (n < LINE_CAP - 1) g_line[n++] = (char)c;
  }
  g_line[n] = 0;
  return n;
}
static int read_line(uint32_t timeout) { return read_line_c(g_st, timeout); }

// Sends the request and reads the headers; returns the HTTP code (<0 on failure). keep: persistent connection.
static int request(Conn &k, const char *method, const char *path, bool keep) {
  uint32_t t0 = millis(), t1 = t0;
  for (int attempt = 0; attempt < 2; attempt++) {
    if (!k.c || !k.c->connected()) {
      cclose(k);
      k.c = new NetworkClientSecure();
      k.c->setCACert(g_ca);
      if (!k.c->connect(HOST, 443, 10000)) {
        char err[100] = "";
        k.c->lastError(err, sizeof err);
        LOG("TLS connection failed (%s), heap %u", err, ESP.getFreeHeap());
        cclose(k);
        return -1;
      }
      t1 = millis();
    }
    char req[300];
    int n = snprintf(req, sizeof req,
                     "%s %s HTTP/1.1\r\nHost: lichess.org\r\nAuthorization: Bearer %s\r\n"
                     "User-Agent: TinyPawn-ESP32S3\r\nAccept: application/x-ndjson\r\n"
                     "Content-Length: 0\r\nConnection: %s\r\n\r\n",
                     method, path, LICHESS_TOKEN, keep ? "keep-alive" : "close");
    k.c->write((const uint8_t *)req, n);
    char h[160];
    if (raw_line(k, h, sizeof h, 15000) < 0) { cclose(k); continue; }  // persistent connection closed: reopen
    int code = atoi(h + 9);
    k.chunked = false; k.left = 0; k.clen = -1; k.close_after = !keep;
    for (;;) {
      int m = raw_line(k, h, sizeof h, 15000);
      if (m < 0) { cclose(k); return -1; }
      if (m == 0) break;
      if (!strncasecmp(h, "transfer-encoding:", 18) && strcasestr(h, "chunked")) k.chunked = true;
      if (!strncasecmp(h, "content-length:", 15)) k.clen = k.left = atol(h + 15);
      if (!strncasecmp(h, "connection:", 11) && strcasestr(h, "close")) k.close_after = true;
    }
    LOG("%s %s -> %d (TLS %lu ms, total %lu ms)", method, path, code, t1 - t0, millis() - t0);
    return code;
  }
  return -1;
}
// Short request on the persistent connection: body read and discarded.
static int post(const char *method, const char *path) {
  int code = request(g_po, method, path, true);
  if (code < 0) return code;
  uint32_t t0 = millis();
  while (millis() - t0 < 5000) {
    int c = body_read(g_po, 5000);
    if (c < 0) break;
  }
  if (g_po.close_after || (!g_po.chunked && g_po.clen < 0)) cclose(g_po);
  return code;
}
static int net_open(const char *method, const char *path) { return request(g_st, method, path, false); }
static void net_close() { cclose(g_st); }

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
  static uint16_t idx[256];
  static move_t mv[256];
  static float lg[256];
  uint8_t board[64];
  int c, e;
  int n = pos_encode(&g_pos, board, &c, &e, idx, mv);
  if (n <= 0) return false;
  if (n == 1) { pos_uci(mv[0], uci); LOG("forced move %s", uci); return true; }
  uint32_t t0 = millis();
  float v = 0;
  int r = pawn_forward(rd, g_ws, board, c, e, idx, n, lg, &v);
  uint32_t dt = millis() - t0;
  g_think_ms = dt;
  if (r) { LOG("pawn_forward = %d (incompatible blob?)", r); return false; }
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
  LOG("move %s (logit %.2f, estimated win %.0f %%, %d legal moves) in %lu ms", uci, lg[best], 100 * pw, n, dt);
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
    snprintf(path, sizeof path, "/api/bot/game/stream/%s", id);
    int code = net_open("GET", path);
    if (code != 200) {
      net_close();
      if (code == 404 || ++fails > 8) { LOG("giving up on the game stream (%d)", code); return; }
      delay(code == 429 ? 60000 : 3000);
      continue;
    }
    fails = 0;
    bool over = false;
    for (;;) {  // the stream stays open during computation and sending
      int n = read_line(30000);
      if (n < 0) break;   // stream cut: reconnecting
      if (n == 0) continue;
      char type[16] = "";
      jstr(g_line, "type", type, sizeof type);
      bool my_turn = false;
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
      if (over) break;
      if (!my_turn) continue;
      long left = g_clock_ms < 0 ? -1 : g_clock_ms - (long)(millis() - g_clock_at);
      if (left >= 0 && left < (long)(g_think_ms + NET_MARGIN_MS)) {
        if (!quick_move(uci)) { LOG("no move"); over = true; break; }
        LOG("clock %ld ms: emergency move %s", left, uci);
      } else if (!think(uci)) { LOG("no move"); over = true; break; }
      snprintf(path, sizeof path, "/api/bot/game/%s/move/%s", id, uci);
      for (int k = 0; k < 3; k++) {
        code = post("POST", path);
        if (code == 200 || code == 400) break;  // 400: move rejected (game finished in the meantime...)
        delay(500);
      }
    }
    net_close();
    if (over) return;
    delay(500);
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
  char path[80];
  if (reason) snprintf(path, sizeof path, ("/api/challenge/%s/decline?reason=%s"), id, reason);
  else snprintf(path, sizeof path, ("/api/challenge/%s/accept"), id);
  post("POST", path);
}

static bool get_account() {
    int code = net_open("GET", "/api/account");
  bool ok = false;
  if (code == 200 && read_line(15000) > 0) {
    ok = jstr(g_line, "id", g_me, sizeof g_me);
    char title[8] = "";
    jstr(g_line, "title", title, sizeof title);
    LOG("account %s (title %s)", g_me, title[0] ? title : "none: upgrade the account to BOT!");
  }
  net_close();
    return ok;
}

static int g_try;
static void wifi_up() {
  if (WiFi.status() == WL_CONNECTED) return;
  int mode = g_try++ % 2;  // 0: normal on the strongest access point; 1: forced WPA2 (no PMF)
  LOG("Wi-Fi connection, attempt %d (%s)", g_try, mode ? "forced WPA2" : "normal");
  if (g_ap_ch) WiFi.begin(WIFI_SSID, WIFI_PASS, g_ap_ch, g_ap); else WiFi.begin(WIFI_SSID, WIFI_PASS);
  if (mode) {  // router in mixed WPA2/WPA3 mode: WPA3 (SAE) fails (reason 17). Without PMF, the S3 falls back to WPA2 like the ESP8266.
    wifi_config_t cfg;
    esp_wifi_disconnect();
    esp_wifi_get_config(WIFI_IF_STA, &cfg);
    cfg.sta.pmf_cfg.capable = false;
    cfg.sta.pmf_cfg.required = false;
    cfg.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;
    cfg.sta.sae_pwe_h2e = WPA3_SAE_PWE_HUNT_AND_PECK;
    cfg.sta.rm_enabled = 0; cfg.sta.btm_enabled = 0; cfg.sta.mbo_enabled = 0; cfg.sta.ft_enabled = 0;
    cfg.sta.transition_disable = 0;
    esp_wifi_set_config(WIFI_IF_STA, &cfg);
    esp_wifi_connect();
  }
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED) {
    if (millis() - t0 > 15000 && g_try < 4) { WiFi.disconnect(); delay(200); wifi_up(); return; }
    if (millis() - t0 > 15000) {
      LOG("Wi-Fi unreachable (status %d)", (int)WiFi.status());
      int n = WiFi.scanNetworks();
      bool found = false;
      for (int i = 0; i < n; i++)
        if (WiFi.SSID(i) == WIFI_SSID) {
          found = true;
          LOG("network seen: signal %d dBm, channel %d, security %d", WiFi.RSSI(i), WiFi.channel(i), (int)WiFi.encryptionType(i));
        }
      if (!found) LOG("network NOT seen among %d networks (5 GHz only?)", n);
      delay(1000);
      ESP.restart();
    }
    delay(200);
  }
  LOG("Wi-Fi OK, IP %s", WiFi.localIP().toString().c_str());
}

void setup() {
  Serial.begin(115200);
  delay(300);
  LOG("TinyPawn Goliath, blob %u B, workspace %u B, boot: reason %d", pawn_blob_size(),
      pawn_ws_size(), (int)esp_reset_reason());
  uint32_t sz = pawn_blob_size();
  const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "blob");
  g_blob = (uint8_t *)heap_caps_malloc(sz, MALLOC_CAP_SPIRAM);
  g_ws = pawn_ws_new();
  g_line = (char *)malloc(LINE_CAP);
  if (!p || !g_blob || !g_ws || !g_line || esp_partition_read(p, 0, g_blob, sz) != ESP_OK ||
      *(uint32_t *)g_blob != PAWN_MAGIC) {
    LOG("weights unreadable (partition, PSRAM or blob): halting");
    for (;;) delay(1000);
  }
  g_ca = (char *)malloc(strlen(GTS_Root_R4) + strlen(GTS_Root_R1) + strlen(GTS_WE1) + 1);
  strcpy(g_ca, GTS_Root_R4); strcat(g_ca, GTS_Root_R1); strcat(g_ca, GTS_WE1);
  WiFi.onEvent([](arduino_event_id_t ev, arduino_event_info_t info) {
    if (ev == ARDUINO_EVENT_WIFI_STA_DISCONNECTED) LOG("Wi-Fi refused, reason %d", info.wifi_sta_disconnected.reason);
  });
  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  {
    WiFi.disconnect();
    delay(100);
    int n = WiFi.scanNetworks(), best = -200;
    for (int i = 0; i < n; i++) {
      if (WiFi.RSSI(i) > best) best = WiFi.RSSI(i);
      if (WiFi.SSID(i) == WIFI_SSID) {
        LOG("our network seen: %d dBm, channel %d, security %d, access point %s", WiFi.RSSI(i), WiFi.channel(i),
            (int)WiFi.encryptionType(i), WiFi.BSSIDstr(i).c_str());
        if (!g_ap_ch || WiFi.RSSI(i) > g_ap_rssi) { g_ap_ch = WiFi.channel(i); g_ap_rssi = WiFi.RSSI(i); memcpy(g_ap, WiFi.BSSID(i), 6); }
      }
    }
    LOG("initial scan: %d networks, best signal %d dBm, tx power %d", n, best, (int)WiFi.getTxPower());
  }
  wifi_up();
  LOG("Wi-Fi connected on attempt %d", g_try);
  configTime(0, 0, "pool.ntp.org", "time.google.com");
  while (time(nullptr) < 1700000000) delay(200);  // the time is used to verify certificates
  while (!get_account()) delay(10000);
  LOG("ready, free internal heap %u, free PSRAM %u", ESP.getFreeHeap(), ESP.getFreePsram());
}

void loop() {
  wifi_up();
  int code = net_open("GET", "/api/stream/event");
  if (code != 200) { net_close(); delay(code == 429 ? 60000 : 5000); return; }
  for (;;) {
    int n = read_line(20000);  // keep-alive every ~6 s
    if (n < 0) break;
    if (n == 0) continue;
    char type[24] = "";
    jstr(g_line, "type", type, sizeof type);
    if (!strcmp(type, "challenge")) { answer_challenge(g_line); continue; }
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
}
