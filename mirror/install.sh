#!/bin/sh
# Run ON the VM (sudo) from the copied folder: builds the engine, installs the service.
#   sh install.sh                         -> david8266 (blob david.bin, default network)
#   sh install.sh goliaths3 goliath goliath.bin "-DPAWN_D=192 -DPAWN_L=16 -DPAWN_H=6 -DPAWN_HID=384"
set -e
NAME="${1:-david8266}"; USR="${2:-david}"; BLOB="${3:-david.bin}"; CF="${4:-}"
apt-get update -qq && apt-get install -y -qq gcc python3 >/dev/null
id "$USR" >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin "$USR"
mkdir -p /opt/$NAME
cp bot.py "$BLOB" pawn_vm.c pawn_int8.c pawn_int8.h chess_pos.c chess_pos.h /opt/$NAME/
cd /opt/$NAME
gcc -O2 -ffp-contract=off -shared -fPIC -I. $CF pawn_vm.c pawn_int8.c chess_pos.c -lm -o libpawnvm.so
[ -f env ] || { echo "env missing (LICHESS_TOKEN=...)"; exit 1; }
chown -R root:$USR /opt/$NAME && chmod 640 env && chmod 750 /opt/$NAME
cp /tmp/$NAME.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now $NAME
systemctl restart $NAME
sleep 3; systemctl --no-pager status $NAME | head -5
