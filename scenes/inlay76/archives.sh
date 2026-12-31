#!/bin/bash
set -eu
for path in splice55/atlas.zip graft58/regions.zip;do
 f=${path#*/}
 if [ ! -s "$f" ];then
  if [ -s "../$path" ];then ln -s "../$path" "$f"
  else cat ../"$path".[0-9][0-9] > "$f.tmp";mv "$f.tmp" "$f";fi
 fi
done
sha256sum -c <<'HASH'
bfe76a023db49267ec1f5ef46d274c826095d9c40ba71e8758cc15807c72d21e  regions.zip
1ec8a7ef77e71b3a0527a7054837674fb9132b94cec842b5173313c2fe9923e0  atlas.zip
HASH

if [ ! -s sources76.zip ];then
 cat sources76.zip.00 sources76.zip.01 > sources76.zip.tmp
 mv sources76.zip.tmp sources76.zip
fi
sha256sum -c <<'HASH'
70bce347e358cfc10d8bed267d203df12523646b38c5e8d045b129e62bd8f29a  sources76.zip
HASH
