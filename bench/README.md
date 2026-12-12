# Board bench

`tinypawn_bench/tinypawn_bench.ino` measures, on the real chip:

- free RAM at boot, with Wi-Fi up, and with a TLS connection to lichess.org open and then closed
  (the model runs with TLS closed, so "tls closed" is the RAM budget for activations);
- matmul speed for one transformer layer shape (64 squares x width), in M MAC/s, with several weight formats:
  int8 (A, B), 16-bit weights (C, D), 16-bit weights streamed from flash (E, the realistic ESP8266 path),
  int4 (F), int4 with two MACs per multiply (G), ternary (H), and on the ESP32-S3 the SIMD unit (P).
  Each line also gives the seconds per move for a 60M MAC model (David) and a 400M MAC model (Goliath).

## Run it (ESP8266)

1. Arduino IDE > Preferences > Additional boards URL:
   `http://arduino.esp8266.com/stable/package_esp8266com_index.json`, then Boards Manager > install "esp8266".
2. Tools > Board: your board (e.g. "LOLIN(WEMOS) D1 R2 & mini" or "NodeMCU 1.0"),
   **CPU Frequency: 160 MHz**, Flash Size: 4MB (any FS size).
3. Put your Wi-Fi name and password in `WIFI_SSID` / `WIFI_PASS` at the top of the sketch.
4. Upload, open Serial Monitor at 115200 baud, wait for `=== DONE ===` (about 30 s), copy the whole output.

ESP32-S3: same, with the "esp32" boards package (Espressif) and board "ESP32S3 Dev Module".
If the SIMD part does not compile, set `BENCH_PIE` to 0.

The `check ... ok` lines confirm the fast kernels compute the same result as the plain one.
TLS certificate checking is off in this bench only (one HEAD request, no account, no token).
