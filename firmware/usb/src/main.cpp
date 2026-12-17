// TinyPawn over USB: the chip is a UCI engine on its serial port (115200 baud), no Wi-Fi.
// Used by the browser page (web/, Web Serial API) and by any UCI tool that can open a serial port.
// The protocol and the move choice are in engine/uci.c (same code as the PC engine pc/uci_pc.c).
//
// Weights: same place as the Lichess firmware, so a board that already runs the bot only needs this upload.
//   ESP8266: david.bin at 0x200000.  ESP32-S3: goliath.bin in the "blob" partition (0x310000).
#include <Arduino.h>
#include "pawn_int8.h"
#include "uci.h"

#if defined(ESP8266)
#include <ESP8266WiFi.h>
#include <core_esp8266_waveform.h>
#define ENGINE_NAME "TinyPawn David (ESP8266, d96L8 int8)"
#define BLOB_WHERE "0x200000"
static const uint32_t BLOB_ADDR = 0x200000;
extern "C" void pawn_yield(void) { yield(); }
static void rd(uint32_t off, void *dst, uint32_t n) { ESP.flashRead(BLOB_ADDR + off, (uint32_t *)dst, n); }
static const char *blob_init(void) { return NULL; }
// Blue LED of the ESP-12E (GPIO2, on when low), blinking on a timer interrupt during the blocking inference.
static const uint8_t LED_PIN = 2;
static void led_init(void) { pinMode(LED_PIN, OUTPUT); digitalWrite(LED_PIN, HIGH); }
static void led_think(int on) {
  if (on) startWaveform(LED_PIN, 70000, 70000);
  else { stopWaveform(LED_PIN); digitalWrite(LED_PIN, HIGH); }
}
#define PORTS 1
static Stream *const g_port[PORTS] = {&Serial};
#else  // ESP32-S3: the weights are copied once into PSRAM
#include <esp_partition.h>
#define ENGINE_NAME "TinyPawn Goliath (ESP32-S3, d192L16 int8)"
#define BLOB_WHERE "the blob partition (0x310000)"
static uint8_t *g_blob;
extern "C" void pawn_yield(void) {}
static void rd(uint32_t off, void *dst, uint32_t n) { memcpy(dst, g_blob + off, n); }
static const char *blob_init(void) {
  const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "blob");
  if (!p) return "no blob partition in the flash table";
  g_blob = (uint8_t *)heap_caps_malloc(pawn_blob_size(), MALLOC_CAP_SPIRAM);
  if (!g_blob) return "no PSRAM (needs an ESP32-S3 with 8 MB OPI PSRAM)";
  if (esp_partition_read(p, 0, g_blob, pawn_blob_size()) != ESP_OK) return "cannot read the blob partition";
  return NULL;
}
static void led_init(void) {}
static void led_think(int) {}
// Both connectors answer: the native USB port (Serial, USB CDC on boot) and the UART port (Serial0).
#define PORTS 2
static Stream *const g_port[PORTS] = {&Serial, &Serial0};
#endif

static Stream *g_out = g_port[0];  // the port the current command came from
static void out_line(const char *s) { g_out->print(s); g_out->print('\n'); }
static uint32_t ms(void) { return millis(); }
static uci_t g_uci;

static const int LINE_CAP = 4096;  // a 300-move game in UCI notation is about 3 KB
static char g_line[PORTS][LINE_CAP];
static int g_len[PORTS];
static bool g_drop[PORTS];  // current line too long: ignored up to its end

void setup() {
#if defined(ESP8266)
  WiFi.persistent(false);
  WiFi.mode(WIFI_OFF);
  Serial.setRxBufferSize(1024);
  Serial.begin(115200);
#else
  Serial.setRxBufferSize(LINE_CAP);
  Serial0.setRxBufferSize(LINE_CAP);
  Serial.begin(115200);
  Serial0.begin(115200);
#endif
  led_init();
  g_uci.name = ENGINE_NAME;
  g_uci.weights_where = BLOB_WHERE;
  g_uci.rd = rd;
  g_uci.ws = pawn_ws_new();
  g_uci.err = g_uci.ws ? blob_init() : NULL;
  g_uci.ok = g_uci.ws && !g_uci.err && uci_blob_ok(rd);
  g_uci.out = out_line;
  g_uci.ms = ms;
  g_uci.think = led_think;
  uci_init(&g_uci);
  for (int p = 0; p < PORTS; p++) {
    g_out = g_port[p];
    out_line("");  // the ESP8266 boot ROM prints garbage at 74880 baud first
    uci_hello(&g_uci);
#if defined(ESP8266)
    g_out->printf("info string free heap %u, largest block %u\n", ESP.getFreeHeap(), ESP.getMaxFreeBlockSize());
#endif
  }
}

void loop() {
  for (int p = 0; p < PORTS; p++) {
    Stream *s = g_port[p];
    while (s->available()) {
      int ch = s->read();
      if (ch == '\n' || ch == '\r') {
        g_out = s;
        if (g_drop[p]) {
          out_line("info string error: line too long");
        } else if (g_len[p]) {
          g_line[p][g_len[p]] = 0;
          uci_command(&g_uci, g_line[p]);
        }
        g_len[p] = 0;
        g_drop[p] = false;
      } else if (g_len[p] < LINE_CAP - 1) {
        g_line[p][g_len[p]++] = (char)ch;
      } else {
        g_drop[p] = true;
      }
    }
  }
  yield();
}
