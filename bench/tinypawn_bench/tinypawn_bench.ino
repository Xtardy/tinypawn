// tiny_pawn board bench: free RAM (boot, Wi-Fi, TLS to lichess.org) and int8 matmul speed.
// Boards: ESP8266 (Arduino core 3.x, set Tools > CPU Frequency = 160 MHz) and ESP32-S3 (Arduino-ESP32 3.x).
// 1) put your Wi-Fi name/password below  2) upload  3) Serial Monitor 115200  4) copy the whole output.
// The GEMM is one transformer matmul: 64 tokens x K inputs -> N outputs (K = N = model width).
// Nothing is sent to lichess.org except one HEAD request; TLS is not verified here (bench only).

#include <Arduino.h>
#if defined(ESP8266)
#include <ESP8266WiFi.h>
#include <WiFiClientSecureBearSSL.h>
#else
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include "esp_heap_caps.h"
#endif

#define WIFI_SSID "your-ssid"
#define WIFI_PASS "your-password"

#if defined(CONFIG_IDF_TARGET_ESP32S3)
#define BENCH_PIE 1  // S3 SIMD kernel (inline asm). If it does not compile, set to 0 and say so.
#else
#define BENCH_PIE 0
#endif

static const int T = 64;  // tokens = squares
#define FLASH_W 262144     // weight bytes kept in flash (8x the flash cache) to measure streaming
#if defined(ESP8266)
static const int DIMS[] = {96};
alignas(16) static const int8_t WF[FLASH_W] PROGMEM = {1};
#else
static const int DIMS[] = {96, 256};
alignas(16) static const int8_t WF[FLASH_W] = {1};
#endif
static const int8_t* volatile WF_v = WF;  // volatile: the compiler cannot assume the contents
static uint32_t foff = 0;
static const int8_t* flash_ptr(uint32_t n) {
  if (foff + n > FLASH_W) foff = 0;
  const int8_t* p = WF_v + foff;
  foff += n;
  return p;
}

static uint32_t rs = 12345;
static inline uint32_t rnd() { return (rs = rs * 1664525u + 1013904223u) >> 8; }
static inline uint32_t rnd32() { return (rnd() << 8) ^ rnd(); }

static void* amalloc(size_t n) {
#if defined(ESP8266)
  void* p = malloc(n);
#else
  void* p = heap_caps_aligned_alloc(16, n, MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);
#endif
  if (!p) Serial.printf("alloc %u bytes FAILED\n", (unsigned)n);
  return p;
}
static void afree(void* p) {
#if defined(ESP8266)
  free(p);
#else
  heap_caps_free(p);
#endif
}

static void heap(const char* tag) {
#if defined(ESP8266)
  Serial.printf("[heap] %-16s free %6u  largest block %6u  frag %u%%\n", tag, (unsigned)ESP.getFreeHeap(),
                (unsigned)ESP.getMaxFreeBlockSize(), (unsigned)ESP.getHeapFragmentation());
#else
  Serial.printf("[heap] %-16s free %6u  largest block %6u  min ever %6u  psram %u\n", tag, (unsigned)ESP.getFreeHeap(),
                (unsigned)ESP.getMaxAllocHeap(), (unsigned)ESP.getMinFreeHeap(), (unsigned)ESP.getPsramSize());
#endif
}

// ---------------------------------------------------------------- kernels: Y[t][n] = (sum_k X[t][k] W[n][k]) >> 8
static void gemm_i8(const int8_t* X, const int8_t* W, int8_t* Y, int N, int K) {  // A
  for (int n = 0; n < N; n++)
    for (int t = 0; t < T; t++) {
      const int8_t *x = X + t * K, *w = W + n * K;
      int32_t s = 0;
      for (int k = 0; k < K; k++) s += (int32_t)x[k] * w[k];
      Y[t * N + n] = (int8_t)(s >> 8);
    }
}

static void gemm_i8w(const int8_t* X, const int8_t* W, int8_t* Y, int N, int K) {  // B: 32-bit loads
  for (int n = 0; n < N; n++)
    for (int t = 0; t < T; t++) {
      const uint32_t *x = (const uint32_t*)(X + t * K), *w = (const uint32_t*)(W + n * K);
      int32_t s = 0;
      for (int k = 0; k < K / 4; k++) {
        uint32_t a = x[k], b = w[k];
        s += (int32_t)(int8_t)a * (int8_t)b + (int32_t)(int8_t)(a >> 8) * (int8_t)(b >> 8) +
             (int32_t)(int8_t)(a >> 16) * (int8_t)(b >> 16) + (int32_t)(int8_t)(a >> 24) * (int8_t)(b >> 24);
      }
      Y[t * N + n] = (int8_t)(s >> 8);
    }
}

static void gemm_u8i16(const uint8_t* X, const int16_t* W, int8_t* Y, int N, int K) {  // C
  for (int n = 0; n < N; n++)
    for (int t = 0; t < T; t++) {
      const uint8_t* x = X + t * K;
      const int16_t* w = W + n * K;
      int32_t s = 0;
      for (int k = 0; k < K; k++) s += (int32_t)x[k] * w[k];
      Y[t * N + n] = (int8_t)(s >> 8);
    }
}

static void gemm_i16(const int16_t* X, const int16_t* W, int8_t* Y, int N, int K) {  // D
  for (int n = 0; n < N; n++)
    for (int t = 0; t < T; t++) {
      const int16_t *x = X + t * K, *w = W + n * K;
      int32_t s = 0;
      for (int k = 0; k < K; k++) s += (int32_t)x[k] * w[k];
      Y[t * N + n] = (int8_t)(s >> 8);
    }
}

static void gemm_u8i16_flash(const uint8_t* X, int16_t* row, int8_t* Y, int N, int K) {  // E
  const int8_t* src = flash_ptr(N * K * 2);
  for (int n = 0; n < N; n++) {
    memcpy_P(row, src + n * K * 2, K * 2);  // one weight row from flash to RAM, reused by the 64 tokens
    for (int t = 0; t < T; t++) {
      const uint8_t* x = X + t * K;
      int32_t s = 0;
      for (int k = 0; k < K; k++) s += (int32_t)x[k] * row[k];
      Y[t * N + n] = (int8_t)(s >> 8);
    }
  }
}

static void gemm_i4(const uint8_t* X, const uint8_t* W4, int8_t* Y, int N, int K) {  // F: 2 weights per byte
  for (int n = 0; n < N; n++)
    for (int t = 0; t < T; t++) {
      const uint8_t *x = X + t * K, *w = W4 + n * K / 2;
      int32_t s = 0;
      for (int j = 0; j < K / 2; j++) {
        uint8_t b = w[j];
        s += (int32_t)x[2 * j] * ((int8_t)(b << 4) >> 4) + (int32_t)x[2 * j + 1] * ((int8_t)b >> 4);
      }
      Y[t * N + n] = (int8_t)(s >> 8);
    }
}

// G: two output rows per 32-bit multiply. P[k] = w1 * 65536 + w0 (int4 weights, uint8 inputs):
// 16 products (|x w| <= 2040) fit in the low 16-bit lane, then the two lanes are split.
static void gemm_swar(const uint8_t* X, const int32_t* P, int8_t* Y, int N, int K) {
  for (int n = 0; n < N; n += 2)
    for (int t = 0; t < T; t++) {
      const uint8_t* x = X + t * K;
      const int32_t* p = P + (n / 2) * K;
      int32_t s0 = 0, s1 = 0;
      for (int k0 = 0; k0 < K; k0 += 16) {
        int32_t s = 0;
        for (int k = k0; k < k0 + 16; k++) s += (int32_t)x[k] * p[k];
        int32_t lo = (int16_t)s;
        s0 += lo;
        s1 += (s - lo) >> 16;
      }
      Y[t * N + n] = (int8_t)(s0 >> 8);
      Y[t * N + n + 1] = (int8_t)(s1 >> 8);
    }
}

static void gemm_tern(const uint8_t* X, const uint32_t* M, int8_t* Y, int N, int K) {  // H: +1/-1 bit masks
  for (int n = 0; n < N; n++)
    for (int t = 0; t < T; t++) {
      const uint8_t* x = X + t * K;
      const uint32_t* m = M + n * (K / 16);
      int32_t s = 0;
      for (int b = 0; b < K / 32; b++) {
        uint32_t pos = m[2 * b], neg = m[2 * b + 1];
        const uint8_t* xb = x + 32 * b;
        for (int i = 0; i < 32; i++) {
          int32_t v = xb[i];
          s += (v & -(int32_t)((pos >> i) & 1)) - (v & -(int32_t)((neg >> i) & 1));
        }
      }
      Y[t * N + n] = (int8_t)(s >> 8);
    }
}

#if BENCH_PIE
static inline int32_t dot_pie(const int8_t* a, const int8_t* b, int n) {  // n % 16 == 0, 16-byte aligned
  int32_t lo;
  int it = n / 16;
  asm volatile(
      "ee.zero.accx\n"
      "beqz %[it], 2f\n"
      "1:\n"
      "ee.vld.128.ip q0, %[pa], 16\n"
      "ee.vld.128.ip q1, %[pb], 16\n"
      "addi %[it], %[it], -1\n"
      "ee.vmulas.s8.accx q0, q1\n"
      "bnez %[it], 1b\n"
      "2:\n"
      "rur.accx_0 %[lo]\n"
      : [lo] "=r"(lo), [pa] "+r"(a), [pb] "+r"(b), [it] "+r"(it)
      :
      : "memory");
  return lo;
}
static void gemm_pie(const int8_t* X, const int8_t* W, int8_t* Y, int N, int K) {  // P
  for (int n = 0; n < N; n++)
    for (int t = 0; t < T; t++) Y[t * N + n] = (int8_t)(dot_pie(X + t * K, W + n * K, K) >> 8);
}
#endif

// ---------------------------------------------------------------- timing
template <typename F>
static float mmacs(const char* name, uint32_t macs, F f) {
  f();
  uint32_t calls = 0, t0 = micros(), el;
  do {
    f();
    calls++;
    yield();
    el = micros() - t0;
  } while (el < 600000);
  float r = (float)macs * calls / el;  // MAC per microsecond = M MAC/s
  Serial.printf("  %-40s %7.2f M MAC/s | 60M MAC move %6.2f s | 400M MAC move %6.2f s\n", name, r, 60.0f / r,
                400.0f / r);
  return r;
}
static void check(const char* name, const int8_t* a, const int8_t* b, int n) {
  for (int i = 0; i < n; i++)
    if (a[i] != b[i]) {
      Serial.printf("  check %s: MISMATCH at %d (%d vs %d)\n", name, i, a[i], b[i]);
      return;
    }
  Serial.printf("  check %s: ok\n", name);
}

static void bench_dim(int D, bool pie_flash) {
  (void)pie_flash;
  const int N = D, K = D;
  const uint32_t macs = (uint32_t)T * N * K;
  Serial.printf("\n== GEMM %d tokens x %d -> %d (%lu MAC per call) ==\n", T, K, N, (unsigned long)macs);
  int8_t* X = (int8_t*)amalloc(T * K);
  int8_t* Y = (int8_t*)amalloc(T * N);
  int8_t* Y2 = (int8_t*)amalloc(T * N);
  for (int i = 0; i < T * K; i++) X[i] = (int8_t)rnd();
  const uint8_t* XU = (const uint8_t*)X;

#if BENCH_PIE
  if (pie_flash) {  // last, in case the SIMD load from flash faults
    mmacs("P S3 SIMD int8, weights read from flash", macs, [&] { gemm_pie(X, flash_ptr(N * K), Y, N, K); });
    afree(X); afree(Y); afree(Y2);
    return;
  }
#endif
  int8_t* W = (int8_t*)amalloc(N * K);
  for (int i = 0; i < N * K; i++) W[i] = (int8_t)rnd();
  mmacs("A int8 x int8 (byte loads)", macs, [&] { gemm_i8(X, W, Y, N, K); });
  mmacs("B int8 x int8 (32-bit loads)", macs, [&] { gemm_i8w(X, W, Y2, N, K); });
  check("B == A", Y, Y2, T * N);
#if BENCH_PIE
  mmacs("P S3 SIMD int8 (RAM)", macs, [&] { gemm_pie(X, W, Y2, N, K); });
  check("P == A", Y, Y2, T * N);
#endif
  afree(W);

  int16_t* W16 = (int16_t*)amalloc(N * K * 2);
  for (int i = 0; i < N * K; i++) W16[i] = (int8_t)rnd();
  mmacs("C uint8 x int16 weights", macs, [&] { gemm_u8i16(XU, W16, Y, N, K); });
  int16_t* X16 = (int16_t*)amalloc(T * K * 2);
  for (int i = 0; i < T * K; i++) X16[i] = X[i];
  mmacs("D int16 x int16", macs, [&] { gemm_i16(X16, W16, Y2, N, K); });
  afree(X16);
  afree(W16);
  int16_t* row = (int16_t*)amalloc(K * 2);
  mmacs("E uint8 x int16, weights streamed flash", macs, [&] { gemm_u8i16_flash(XU, row, Y, N, K); });
  afree(row);

  uint8_t* W4 = (uint8_t*)amalloc(N * K / 2);
  for (int i = 0; i < N * K / 2; i++) W4[i] = (uint8_t)rnd();
  int32_t* P = (int32_t*)amalloc(N / 2 * K * 4);
  for (int n = 0; n < N; n += 2)
    for (int k = 0; k < K; k++) {
      uint8_t b0 = W4[n * K / 2 + k / 2], b1 = W4[(n + 1) * K / 2 + k / 2];
      int32_t w0 = (k & 1) ? ((int8_t)b0 >> 4) : ((int8_t)(b0 << 4) >> 4);
      int32_t w1 = (k & 1) ? ((int8_t)b1 >> 4) : ((int8_t)(b1 << 4) >> 4);
      P[(n / 2) * K + k] = w1 * 65536 + w0;
    }
  mmacs("F int4 x uint8 (nibble unpack)", macs, [&] { gemm_i4(XU, W4, Y, N, K); });
  mmacs("G int4 x uint8 SWAR (2 MAC per mul)", macs, [&] { gemm_swar(XU, P, Y2, N, K); });
  check("G == F", Y, Y2, T * N);
  afree(P);
  afree(W4);

  uint32_t* M = (uint32_t*)amalloc(N * (K / 16) * 4);
  for (int i = 0; i < N * K / 32; i++) {
    uint32_t pos = rnd32(), neg = rnd32() & ~pos;
    M[2 * i] = pos;
    M[2 * i + 1] = neg;
  }
  mmacs("H ternary x uint8 (add/sub masks)", macs, [&] { gemm_tern(XU, M, Y, N, K); });
  afree(M);
  afree(X);
  afree(Y);
  afree(Y2);
}

// ---------------------------------------------------------------- network: what is left for the model
static void net() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) delay(100);
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("wifi: FAILED (check WIFI_SSID / WIFI_PASS)");
    return;
  }
  Serial.printf("wifi: connected in %lu ms, RSSI %d dBm\n", (unsigned long)(millis() - t0), (int)WiFi.RSSI());
  heap("wifi up");
  {
#if defined(ESP8266)
    BearSSL::WiFiClientSecure c;
    c.setInsecure();
    bool mfln = c.probeMaxFragmentLength("lichess.org", 443, 1024);
    Serial.printf("tls: lichess.org max fragment length 1024: %s\n", mfln ? "supported" : "NOT supported");
    if (mfln)
      c.setBufferSizes(1024, 1024);
    else
      c.setBufferSizes(16384, 512);
#else
    WiFiClientSecure c;
    c.setInsecure();
#endif
    heap("tls before");
    t0 = millis();
    bool ok = c.connect("lichess.org", 443);
    Serial.printf("tls: connect %s in %lu ms\n", ok ? "OK" : "FAILED", (unsigned long)(millis() - t0));
    heap("tls connected");
    if (ok) {
      c.print("HEAD / HTTP/1.1\r\nHost: lichess.org\r\nUser-Agent: tinypawn-bench\r\nConnection: close\r\n\r\n");
      c.setTimeout(5000);
      String line = c.readStringUntil('\n');
      Serial.printf("tls: reply \"%s\"\n", line.c_str());
      heap("tls reply read");
    }
    c.stop();
  }
  heap("tls closed");
}

void setup() {
  Serial.begin(115200);
  delay(1500);
#if defined(ESP8266)
  WiFi.persistent(false);
  WiFi.mode(WIFI_OFF);
  Serial.printf("\n\n=== tiny_pawn bench: ESP8266 @ %u MHz, flash %u KB, core %s ===\n", (unsigned)ESP.getCpuFreqMHz(),
                (unsigned)(ESP.getFlashChipRealSize() / 1024), ESP.getCoreVersion().c_str());
#else
  Serial.printf("\n\n=== tiny_pawn bench: %s rev %d @ %u MHz, flash %u KB, psram %u KB, cores %d ===\n",
                ESP.getChipModel(), (int)ESP.getChipRevision(), (unsigned)ESP.getCpuFreqMHz(),
                (unsigned)(ESP.getFlashChipSize() / 1024), (unsigned)(ESP.getPsramSize() / 1024), (int)ESP.getChipCores());
#endif
  heap("boot");
  net();
  WiFi.disconnect(true);
  WiFi.mode(WIFI_OFF);
  delay(200);
  heap("wifi off");
  for (int D : DIMS) bench_dim(D, false);
#if BENCH_PIE
  for (int D : DIMS) bench_dim(D, true);
#endif
  Serial.println("\n=== DONE ===");
}

void loop() { delay(1000); }
