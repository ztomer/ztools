#!/usr/bin/env bash
# Re-run models the sweep TRUNCATED, with a raised per-model ceiling.
#
# WHY. The sweep's ceiling is 14400s (4h). Under the corrected 32000-token budgets the
# reasoning models blow past it: nemotron averages 838s/task because it emits up to 77k
# characters of reasoning before answering, and ornith-9b is the same shape. Both were
# cut off mid-sweep -- nemotron at 17 of 24, ornith-9b at 13 of 24 -- and a model
# measured on a subset cannot be ranked against models measured on the full set.
# Worse, the tasks they miss are the LAST ones, which are the largest prompts, so the
# subset is biased toward the easy end. (Task counts in this comment are historical --
# the suite has grown since; read the count from the run, never from here.)
#
# The per-TASK timeout USED to be described here as "never the constraint" because it
# derives from measured rates and sat around 7055s. That was wrong, and the correction
# matters: the derivation reads the machine as it is, so a contended box measures slow
# rates, slow rates INFLATE the timeout, and the inflated timeout permits a longer
# stall. qwen3.8-27b-mxfp8 earned a 2-hour per-task ceiling from a decode rate of
# 0.1158 tok/s and then sat wedged for 83 minutes having completed nothing.
#
# Two things changed as a result, and this script relies on both: _derived_timeout now
# uses CLEAN samples only (falling back to the 900s floor rather than trusting a
# reading the sampler already distrusted), and eval/watchdog.py abandons a model that
# completes no task inside MODEL_STALL_SECONDS regardless of what any timeout believes.
set -euo pipefail

_rerun_dir=${BASH_SOURCE[0]%/*}; [ "$_rerun_dir" != "${BASH_SOURCE[0]}" ] || _rerun_dir=.   # no dirname process
ROOT="$(cd "$_rerun_dir/.." && pwd -P)"
cd "$ROOT"
GOH="${GOH_DIR:-$HOME/Projects/gates_of_heck}"

# The output helpers, defined BEFORE the source so a missing tui degrades instead of
# dying: `source` on an absent file prints "No such file or directory" and, under
# `set -e`, exits with nothing named. Same rule the house `gpu_lock.sh` states -- a guard
# that only returns non-zero is not enough, because `return` from a sourced file
# returns from the SOURCE and the caller carries on -- so the helpers are DEFINED here,
# not merely checked for.
for _rerun_helper in info ok warn err; do
  declare -F "$_rerun_helper" >/dev/null 2>&1 || eval "
    $_rerun_helper() { printf '%s\n' \"\$*\" >&2; }"
done
declare -F die >/dev/null 2>&1 || die() { err "$*"; exit "${2:-1}"; }
if [ -f "$GOH/tui/lib.sh" ]; then
  # shellcheck source=/dev/null
  source "$GOH/tui/lib.sh"
else
  warn "no tui/lib.sh under $GOH — output is plain text, no icons or colour."
  warn "set GOH_DIR to your gates_of_heck checkout (or run its install.sh) for the house TUI style."
fi
unset _rerun_helper

# Without the house lib the counted-noun helpers do not exist either; a plain stand-in keeps the
# messages right (ZT.GATEHYG, GOH.PLURALHEDGE).
declare -F counted >/dev/null 2>&1 || counted() { printf '%s %s' "$1" "$(plural_noun "$1" "$2")"; }
declare -F plural_noun >/dev/null 2>&1 || plural_noun() { if [ "$1" = 1 ]; then printf '%s' "$2"; else printf '%s' "${2}s"; fi; }

# Seams, so this script is testable without a 27GB server, without the machine's real
# /tmp and without writing the repo's own .sweep_status. `SWEEP_STATUS` is the SAME
# variable sweep_models.sh reads, so the two scripts default to one status file and a
# test redirects both with one setting. Production sets none of them.
OSAURUS_ONE="${ZTOOLS_OSAURUS_ONE:-$ROOT/tools/osaurus_one.sh}"
STATUS="${SWEEP_STATUS:-$ROOT/.sweep_status}"
CEILING="${RERUN_TIMEOUT:-36000}"
MIN_FREE_GB="${RERUN_MIN_FREE_GB:-6}"   # exhaustion floor only; pressure is gated separately
LOGDIR="${RERUN_LOGDIR:-${TMPDIR:-/tmp}/ztools-sweep}"; mkdir -p "$LOGDIR"

# Models to redo. Default: whatever .sweep_status recorded as not DONE.
if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  # LAST state per model, not every line. This script APPENDS its own result, so a
  # model fixed by an earlier invocation still has its old TRUNCATED line on disk --
  # `sort -u` would dutifully queue it again, forever.
  #
  # Queue only states that MORE TIME can actually fix. This used to be "anything not
  # DONE", which quietly assumed every non-DONE row was a run cut short -- so an
  # EXCLUDED model, recorded as permanently unrunnable, was re-queued as though it
  # were merely slow. That assumption cost 10 GPU-hours on ornith-1.0-9b-mxfp8 on
  # 2026-08-23: its row said TRUNCATED, this script dutifully offered it a bigger
  # ceiling, and no ceiling was ever the problem. An unrecognised state is left ALONE
  # for the same reason -- a state this script does not understand is not a state it
  # should assume it can fix.
  MODELS=()
  while IFS=$'\t' read -r state model; do
    case "$state" in
      TRUNCATED|FAILED) MODELS+=("$model") ;;
    esac
  done < <(awk -F'\t' 'NF>1 {last[$2]=$1} END {for (m in last) print last[m] "\t" m}' \
             "$STATUS" 2>/dev/null || true)
fi
[ "${#MODELS[@]}" -gt 0 ] || { ok "nothing truncated; nothing to redo"; exit 0; }
info "to redo: ${MODELS[*]}"

while pgrep -f "sweep_models.sh" >/dev/null 2>&1; do sleep 60; done

for MODEL in "${MODELS[@]}"; do
  # Restart the server FIRST, then measure free memory.
  #
  # Order matters and getting it wrong is what broke the first version of this script:
  # after a sweep osaurus still holds the last model resident (14GB+), so "available
  # memory" is low BY DESIGN and a naive threshold refuses to run on a perfectly clean
  # machine. Restarting frees it, which is also the state the sweep itself starts from,
  # so the check then measures what it is actually about -- whether something ELSE is
  # eating the box.
  "$OSAURUS_ONE" --restart >/dev/null 2>&1 || die "could not restart osaurus"

  # Gate on PRESSURE (swap + compressor), not on headroom.
  #
  # "Available memory" is the wrong instrument on this machine and the first version of
  # this guard was wrong because of it. After a sweep, wired GPU memory and the
  # file-backed page cache holding model weights legitimately push `available` down to
  # ~12GB on an idle, healthy box -- so a headroom threshold refuses to run on a machine
  # that had just completed a 24-task sweep at full speed.
  #
  # Swap and compressor separate the two states cleanly, which headroom never did:
  #
  #     during the 31GB leak    swap 12.88 GB   compressor 29.3 GB   (thrashing)
  #     healthy after a sweep   swap  1.43 GB   compressor  5.1 GB   (fine)
  #
  # A floor on free+available is kept only to catch outright exhaustion.
  # Pressure read in shell (the Python/psutil probe retired 2026-09-13 with the
  # Python runtime): swap from sysctl, compressor and free+inactive from vm_stat,
  # 16 KiB pages on Apple silicon. ONE awk reads both, each line by its content (the
  # swap line by `used =`, vm_stat's header by `page size of`, then its `Label: N.`
  # rows), and prints swap and compressor (GB, one decimal), available GB and the
  # thrashing verdict, compared on the rounded values the message shows; seven awks
  # and their subshells a model before (ZT.SPAWNSHELLSTUBS). A reading with no swap
  # figure or no page size is `unread` and refuses: the old empty SWAP_GB made the
  # verdict awk a syntax error, which read as "not thrashing". `&&`: a failed sysctl
  # fails the read under pipefail.
  _PRESSURE="$( { sysctl -n vm.swapusage && vm_stat; } | awk \
    -v max_swap="${RERUN_MAX_SWAP_GB:-8}" -v max_cmpr="${RERUN_MAX_CMPR_GB:-15}" '
    / used = / { for (i = 1; i <= NF; i++) if ($i == "used") { v = $(i + 2); sub(/M$/, "", v); swap = v / 1024; read = 1 }; next }
    /page size of/ { page = $0; gsub(/[^0-9]/, "", page); next }
    { split($0, kv, ":"); n = kv[2]; gsub(/[^0-9]/, "", n) }
    index($0, "Pages occupied by compressor") == 1 { cmpr = n }
    index($0, "Pages free") == 1 { free = n }
    index($0, "Pages inactive") == 1 { inactive = n }
    END {
      if (!read || page + 0 == 0) { print "- - 0 unread"; exit }
      gb = 1024 * 1024 * 1024
      s = sprintf("%.1f", swap); c = sprintf("%.1f", cmpr * page / gb)
      printf "%s %s %d %d\n", s, c, (free + inactive) * page / gb, (s + 0 > max_swap + 0 || c + 0 > max_cmpr + 0)
    }')"
  read -r SWAP_GB CMPR_GB AVAIL THRASHING <<< "$_PRESSURE"
  [ "$THRASHING" != unread ] \
    || die "could not read the memory pressure (sysctl vm.swapusage, vm_stat); refusing to measure"
  if [ "$THRASHING" = 1 ]; then
    echo "  top RSS:"; top -l 1 -o mem -n 5 -stats command,mem 2>/dev/null | tail -5 | sed 's/^/    /'
    echo "  RSS HIDES A COMPRESSED LEAK -- the 31GB one showed 0.55GB of RSS."
    echo "  Find it with:  top -l 1 -o mem -n 10 -stats pid,command,mem,cmprs"
    die "machine is thrashing (swap ${SWAP_GB}GB, compressor ${CMPR_GB}GB); refusing to measure"
  fi
  [ "$AVAIL" -ge "$MIN_FREE_GB" ] || die "only ${AVAIL}GB available; machine is exhausted"
  ok "$MODEL: no pressure (swap ${SWAP_GB}GB, compressor ${CMPR_GB}GB, ${AVAIL}GB available)"

  LOG="$LOGDIR/rerun-$MODEL.log"
  info "running $MODEL, ceiling ${CEILING}s, log: $LOG"
  START=${EPOCHSECONDS:-$(date +%s)}   # the clock in process on bash 5
  set +e
  timeout "$CEILING" "${ZTOOLS_BIN:-/opt/homebrew/bin/ztools}" model-eval --model "$MODEL" --suite full >"$LOG" 2>&1
  CODE=$?
  set -e
  ELAPSED=$(( ${EPOCHSECONDS:-$(date +%s)} - START ))

  # Count DISTINCT task names that reported a score. Counting lines over-counts retries;
  # counting only the ok marker under-counts, since a warn or a fail is still a score.
  # A scored task is one row of the native eval's results table.
  #
  # The `|| true` is INSIDE the braces, on the grep stage, and it is load-bearing rather
  # than defensive. `grep -o` prints its matches and then exits 1 when it matched
  # nothing, and this script runs `set -euo pipefail`, so pipefail made that exit the
  # ASSIGNMENT's status -- which aborted the script. The model that wedges before
  # scoring anything produces an empty log, so the trigger was precisely the case this
  # script exists for: it exited 1 at the count, recorded NOTHING, and never reached the
  # second model in its list. `DONE_COUNT=${DONE_COUNT:-0}` sat on the next line as
  # unreachable code. One awk now matches, dedups on the name ($2) and counts, printing
  # 0 for empty input and exiting 0 when nothing matched (the grep | sed | sort -u | wc
  # | tr pipeline was five programs a model: ZT.SPAWNSHELLSTUBS); the `|| true` keeps an
  # unreadable log a value too.
  DONE_COUNT="$(awk '/^\| [a-z_0-9]+ \| [0-9]+ \| / && !seen[$2]++ { n++ } END { printf "%d\n", n + 0 }' 2>/dev/null < "$LOG" || true)"
  [[ "$DONE_COUNT" =~ ^[0-9]+$ ]] || DONE_COUNT=0

  if [ "$CODE" -eq 124 ]; then
    warn "$MODEL TRUNCATED AGAIN at ${CEILING}s after $(counted "$DONE_COUNT" task) — raise RERUN_TIMEOUT"
    STATE=TRUNCATED
  elif [ "$CODE" -ne 0 ]; then
    warn "$MODEL exited $CODE after ${ELAPSED}s, $(counted "$DONE_COUNT" task)"
    STATE=FAILED
  else
    ok "$MODEL complete: $(counted "$DONE_COUNT" task) in ${ELAPSED}s"
    STATE=DONE
  fi
  printf '%s\t%s\t%ss\ttasks=%s\texit=%s\n' \
    "$STATE" "$MODEL" "$ELAPSED" "$DONE_COUNT" "$CODE" >> "$STATUS"
done
