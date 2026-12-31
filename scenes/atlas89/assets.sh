#!/bin/bash
set -eu
if [ ! -s pieces.zip ];then
 cat pieces.zip.[0-9][0-9] > pieces.zip.tmp
 echo '8d3449e371f3a95a94da158ca3d194a08ca115e5f0b9d58438ed7684ea7347ee  pieces.zip.tmp' | sha256sum -c -
 mv pieces.zip.tmp pieces.zip
fi
if [ ! -s tiles.zip ];then
 cat tiles.zip.[0-9][0-9] > tiles.zip.tmp
 echo '2b6302bbbd5ec3e192b7efc909b5a5e8d7a7ba48217310f7a2e05f949c7fe414  tiles.zip.tmp' | sha256sum -c -
 mv tiles.zip.tmp tiles.zip
fi
sha256sum -c frozen.txt
