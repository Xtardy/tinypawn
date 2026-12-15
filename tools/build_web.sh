#!/usr/bin/env bash
# Builds the browser site into OUT: the page (web/) plus the USB firmware and the weights, so that the
# page can also flash a board in one click (ESP Web Tools manifests).
# Usage: tools/build_web.sh OUT BLOBS_DIR      (BLOBS_DIR holds david.bin and goliath.bin from the release)
# Test:  python -m http.server -d OUT 8000, then open http://localhost:8000 in Chrome or Edge.
set -euo pipefail
OUT=$1
BLOBS=$2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
for b in david.bin goliath.bin; do
  [ -f "$BLOBS/$b" ] || { echo "missing $BLOBS/$b (Releases page)" >&2; exit 1; }
done

pio run -d "$ROOT/firmware/usb" -e esp8266 -e s3
B="$ROOT/firmware/usb/.pio/build"
BOOT_APP0=$(find "${PLATFORMIO_CORE_DIR:-$HOME/.platformio}/packages/framework-arduinoespressif32/tools/partitions" \
  -name boot_app0.bin | head -n 1)
[ -n "$BOOT_APP0" ] || { echo "boot_app0.bin not found in the PlatformIO packages" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT/firmware"
cp -r "$ROOT/web/." "$OUT/"
F="$OUT/firmware"
cp "$B/esp8266/firmware.bin" "$F/esp8266-usb.bin"
cp "$B/s3/bootloader.bin" "$F/s3-bootloader.bin"
cp "$B/s3/partitions.bin" "$F/s3-partitions.bin"
cp "$BOOT_APP0" "$F/s3-boot_app0.bin"
cp "$B/s3/firmware.bin" "$F/s3-usb.bin"
cp "$BLOBS/david.bin" "$BLOBS/goliath.bin" "$F/"

VERSION=$(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo dev)
cat > "$F/manifest-esp8266.json" <<EOF
{
  "name": "TinyPawn David over USB (ESP8266)",
  "version": "$VERSION",
  "new_install_prompt_erase": false,
  "builds": [{
    "chipFamily": "ESP8266",
    "parts": [
      { "path": "esp8266-usb.bin", "offset": 0 },
      { "path": "david.bin", "offset": 2097152 }
    ]
  }]
}
EOF
cat > "$F/manifest-s3.json" <<EOF
{
  "name": "TinyPawn Goliath over USB (ESP32-S3)",
  "version": "$VERSION",
  "new_install_prompt_erase": false,
  "builds": [{
    "chipFamily": "ESP32-S3",
    "parts": [
      { "path": "s3-bootloader.bin", "offset": 0 },
      { "path": "s3-partitions.bin", "offset": 32768 },
      { "path": "s3-boot_app0.bin", "offset": 57344 },
      { "path": "s3-usb.bin", "offset": 65536 },
      { "path": "goliath.bin", "offset": 3211264 }
    ]
  }]
}
EOF
# Tells the page that the one-click install is available.
sed -i 's/<body>/<body data-install="1">/' "$OUT/index.html"
echo "site ready in $OUT ($(du -sh "$OUT" | cut -f1))"
