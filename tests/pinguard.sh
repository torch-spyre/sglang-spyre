#!/bin/bash
# pinguard.sh <cards csv> <cmd...>: run cmd pinned to the locked cards and watch it (RULES.md 2026-12-13).
# torch-spyre opens /dev/vfio/<group> only briefly and keeps an anon_inode:[vfio-device] fd (fdinfo does not name the
# device), so ownership is read from sysfs (/sys/bus/pci/devices/<bdf>/enable, 1 = held): the locked cards must read 0
# before and 1 once the run holds a device; cmd's tree holds at most one device fd per card, and any /dev/vfio/<group> fd it holds belongs to those cards
# (card index = sorted PCIDEVICE_IBM_COM_AIU_PF address, as torch-spyre maps SPYRE_DEVICES). A violation SIGKILLs cmd.
CARDS=$1; shift
# Card flocks ALL-OR-NOTHING (RULES.md 2026-12-13): try every lock with flock -n in ascending order; on any miss release
# all, sleep 2-5 min and retry (never hold one lock while waiting for another). The fds stay open for cmd's lifetime.
LOCK_DEADLINE=$(( $(date +%s) + ${LOCK_WAIT:-14400} ))
SORTED=$(echo $CARDS | tr ',' '\n' | sort -n)
while :; do
  got=""; miss=""
  for c in $SORTED; do
    eval "exec {fd_$c}>/tmp/spyre-card$c.lock"
    if flock -n $(eval echo \$fd_$c); then got="$got $c"; else miss=$c; break; fi
  done
  [ -z "$miss" ] && break
  for c in $SORTED; do eval "[ -n \"\${fd_$c:-}\" ] && exec {fd_$c}>&-"; unset fd_$c; done
  [ $(date +%s) -ge $LOCK_DEADLINE ] && { echo "PINGUARD lock timeout (card $miss busy)"; exit 3; }
  echo "PINGUARD card $miss busy (had:$got), released all; retry in a few min ($(date +%T))"
  sleep $(( 120 + RANDOM % 180 ))
done
echo "PINGUARD locks held: $CARDS ($(date +%T))"
export SPYRE_DEVICES=$CARDS
# Subset-card job recipe (finish/vision 8c31796, upstream parallel.py job_env): AIU_WORLD_SIZE = the card count and a
# spyre-comms session dir of its own.
export AIU_WORLD_SIZE=$(echo $CARDS | tr ',' '\n' | wc -l)
export SPYRE_COMMS_SESSION_DIR=${SPYRE_COMMS_SESSION_DIR:-ibm.spyrecomms.$(id -u).pinguard-$$-cards-${CARDS//,/-}}
case "$SPYRE_COMMS_SESSION_DIR" in */*) echo "PINGUARD REFUSED: SPYRE_COMMS_SESSION_DIR must be a bare name (spyreccl: single path component), got $SPYRE_COMMS_SESSION_DIR"; exit 8;; esac
echo "PINGUARD job: SPYRE_DEVICES=$SPYRE_DEVICES AIU_WORLD_SIZE=$AIU_WORLD_SIZE SPYRE_COMMS_SESSION_DIR=$SPYRE_COMMS_SESSION_DIR"
N=$(echo $CARDS | tr ',' '\n' | wc -l)
ADDRS=$(echo "$PCIDEVICE_IBM_COM_AIU_PF" | tr ',' '\n' | sort)
ALLOW=""; for c in ${CARDS//,/ }; do a=$(echo "$ADDRS" | sed -n "$((c+1))p"); ALLOW="$ALLOW $(basename $(readlink /sys/bus/pci/devices/$a/iommu_group))"; done
# RULES.md: card ownership = /sys/bus/pci/devices/<bdf>/enable (1 = held). The locked cards must read 0 before.
en() { cat /sys/bus/pci/devices/$(echo "$ADDRS" | sed -n "$(($1+1))p")/enable 2>/dev/null; }
BEFORE=""; for c in 0 1 2 3; do BEFORE="$BEFORE $(en $c)"; done
for c in ${CARDS//,/ }; do [ "$(en $c)" = 0 ] || { echo "PINGUARD REFUSED: card $c enable=$(en $c) before launch (held)"; exit 8; }; done
"$@" &
P=$!
ok=0
tree() { local q=$1; echo $q; for c in $(pgrep -P $q); do tree $c; done; }
die() { echo "PINGUARD VIOLATION: $1 -> killing"; for q in $(tree $P); do kill -9 $q 2>/dev/null; done; exit 9; }
# alive: running and not a zombie (RULES.md: never wait with kill -0, a zombie answers it forever)
alive() { local s; s=$(ps -o stat= -p $1 2>/dev/null); [ -n "$s" ] && [ "${s#Z}" = "$s" ]; }
# A TERM/INT/HUP to pinguard takes cmd's whole tree with it (2026-12-14 pf3 w3: the runners' timeout(1) is its own
# process group, so a watcher's pgid kill stopped pinguard but left the job, and the card flocks it inherited, running)
stop() { echo "PINGUARD stop ($1): killing cmd tree $(date +%T)"; local t; t=$(tree $P)
  for q in $t; do kill -TERM $q 2>/dev/null; done; for i in $(seq 20); do alive $P || break; sleep 1; done
  for q in $t $(tree $P); do kill -9 $q 2>/dev/null; done; exit 143; }
trap 'stop TERM' TERM; trap 'stop INT' INT; trap 'stop HUP' HUP
while alive $P; do
  total=0
  for q in $(tree $P); do
    links=$(for f in /proc/$q/fd/*; do readlink $f; done 2>/dev/null)
    for g in $(echo "$links" | grep -oE '^/dev/vfio/[0-9]+$' | xargs -n1 basename 2>/dev/null); do
      case " $ALLOW " in *" $g "*) ;; *) die "pid $q holds vfio group $g, allowed:$ALLOW";; esac
    done
    d=$(echo "$links" | grep -c 'vfio-device')
    # (no /proc/<pid>/environ check: setproctitle overwrites it in SGLang ranks; the ranks print their card instead)
    total=$((total + d))
  done
  [ $total -gt $N ] && die "$total vfio device fds for $N locked card(s)"
  # enable check once EVERY rank holds its device (total = N), or PINGUARD_GRACE s (default 180) after the first one
  # did: the ranks open their cards seconds apart, and checking at the first fd raced rank startup (2026-12-14 15:24,
  # pf2 DFlash2 MMLU: "card 3 enable=0" while ranks 0-2 already held theirs; card 3 probed clean afterwards)
  [ $ok = 0 ] && [ $total -gt 0 ] && [ -z "${FIRST:-}" ] && FIRST=$(date +%s)
  if [ $ok = 0 ] && [ $total -gt 0 ] && { [ $total -ge $N ] || [ $(( $(date +%s) - FIRST )) -ge ${PINGUARD_GRACE:-180} ]; }; then
    AFTER=""; for c in 0 1 2 3; do AFTER="$AFTER $(en $c)"; done
    for c in ${CARDS//,/ }; do [ "$(en $c)" = 1 ] || die "card $c enable=$(en $c) while this run holds a device"; done
    echo "PINGUARD enable before:$BEFORE after:$AFTER (cards 0-3; locked $CARDS)"
    for c in 0 1 2 3; do case ",$CARDS," in *",$c,"*) continue;; esac
      b=$(echo $BEFORE | cut -d' ' -f$((c+1))); a=$(echo $AFTER | cut -d' ' -f$((c+1)))
      [ "$b" = 0 ] && [ "$a" = 1 ] && echo "PINGUARD WARN: unlocked card $c flipped 0->1 during launch (check its owner)"; done
  fi
  if [ $ok = 0 ] && [ -n "${AFTER:-}" ]; then echo "PINGUARD ok: $total vfio device fd(s), SPYRE_DEVICES=$CARDS (groups$ALLOW)"; ok=1; fi
  sleep 10 & wait $!
done
wait $P
