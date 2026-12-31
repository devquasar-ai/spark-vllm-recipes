#!/bin/bash
# memguard.sh CONTAINER [MIN_GIB]
# Kills the container when less than MIN_GIB (default 8) of memory is available. CPU and GPU share a Spark's memory, so a model that takes
# too much can freeze the whole machine until it is power-cycled. Start it on every Spark BEFORE the model:
#   nohup ./memguard.sh ling33 8 > /dev/null 2>&1 &
# Logs the free memory and its lowest value to ~/memguard-CONTAINER.log. Ends when the container is gone (or never came up within 5 minutes).
C=$1; M=$(( ${2:-8} * 1048576 )); L=~/memguard-$C.log; low=999999999; seen=0; n=0
echo "$(date +%T) guarding $C, limit ${2:-8} GiB" > "$L"
while :; do
  while read -r k v _; do [ "$k" = MemAvailable: ] && { a=$v; break; }; done < /proc/meminfo
  [ "$a" -lt "$low" ] && low=$a
  if [ "$a" -lt "$M" ]; then
    p=$(docker inspect -f '{{.State.Pid}}' "$C" 2>/dev/null); echo "$(date +%T) $((a/1024)) MiB available: killing $C" >> "$L"; timeout 20 docker kill "$C" >> "$L" 2>&1; echo "$(date +%T) done" >> "$L"; exit 1
  fi
  n=$((n+1)); if [ $((n % 20)) = 0 ]; then
    if docker ps -q -f "name=^$C$" | grep -q .; then seen=1; elif [ $seen = 1 ] || [ $n -gt 1200 ]; then echo "$(date +%T) $C is gone; lowest $((low/1024)) MiB" >> "$L"; exit 0; fi
    echo "$(date +%T) available $((a/1024)) MiB, lowest $((low/1024)) MiB" >> "$L"
  fi
  sleep 0.25
done
