#!/usr/bin/env bash
# Builds the browser site into OUT: the page (web/) plus the USB firmware and the weights, so that the
# page can also flash a board in one click (esptool-js direct flasher + firmware/manifest.json).
# Usage: tools/build_web.sh OUT BLOBS_DIR      (BLOBS_DIR holds david.bin and goliath.bin from the release)
# Test:  python -m http.server -d OUT 8000, then open http://localhost:8000 in Chrome, Edge or Firefox 151+.
set -euo pipefail
OUT=$1
BLOBS=$2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
for b in david.bin goliath.bin; do
  [ -f "$BLOBS/$b" ] || { echo "missing $BLOBS/$b (Releases page)" >&2; exit 1; }
done

pio run -d "$ROOT/firmware/usb" -e esp8266 -e s3
B="$ROOT/firmware/usb/.pio/build"

rm -rf "$OUT"
mkdir -p "$OUT/firmware"
cp -r "$ROOT/web/." "$OUT/"
F="$OUT/firmware"
cp "$B/esp8266/firmware.bin" "$F/esp8266-usb.bin"
cp "$B/s3/bootloader.bin" "$F/s3-bootloader.bin"
cp "$B/s3/partitions.bin" "$F/s3-partitions.bin"
cp "$B/s3/firmware.bin" "$F/s3-usb.bin"
cp "$BLOBS/david.bin" "$BLOBS/goliath.bin" "$F/"

VERSION=$(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo dev)
cat > "$F/manifest.json" <<EOF
{
  "version": "$VERSION",
  "chips": {
    "ESP8266": {
      "label": "TinyPawn David (ESP8266)",
      "firmware": [
        { "path": "esp8266-usb.bin", "offset": 0 }
      ],
      "weights": [
        { "path": "david.bin", "offset": 2097152 }
      ]
    },
    "ESP32-S3": {
      "label": "TinyPawn Goliath (ESP32-S3)",
      "firmware": [
        { "path": "s3-bootloader.bin", "offset": 0 },
        { "path": "s3-partitions.bin", "offset": 32768 },
        { "path": "s3-usb.bin", "offset": 65536 }
      ],
      "weights": [
        { "path": "goliath.bin", "offset": 3211264 }
      ]
    }
  }
}
EOF
# Tells the page that the one-click install is available.
sed 's/<body>/<body data-install="1">/' "$OUT/index.html" > "$OUT/index.html.tmp"
mv "$OUT/index.html.tmp" "$OUT/index.html"
grep -q 'data-install="1"' "$OUT/index.html" || { echo "failed to enable data-install in index.html" >&2; exit 1; }
echo "site ready in $OUT ($(du -sh "$OUT" | cut -f1))"
