#!/bin/bash
set -eu
if [ ! -s pieces.zip ];then
 cat pieces.zip.[0-9][0-9] > pieces.zip.tmp
 echo '8d3449e371f3a95a94da158ca3d194a08ca115e5f0b9d58438ed7684ea7347ee  pieces.zip.tmp' | sha256sum -c -
 mv pieces.zip.tmp pieces.zip
fi
sha256sum -c frozen.txt
