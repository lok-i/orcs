#!/usr/bin/env bash
# Sync data and generated inputs. Run sync_deps.sh first.
#
#   sync_data.sh [MODE...]       default: all
#     inhouse   locked native motions (including EgoHTR) + reconstructed + nominal
#     omre      OmniRetarget terrain motions
#     grail     GRAIL terrain motions
#     all       all of the above
#   --no-smpl   sparse native motion roster; skip reconstructed/GRAIL SMPL data
#   --check     verify selected lock rows only; no network or generation

set -euo pipefail
. "$(dirname "$0")/_common.sh"

CHECK_ONLY=0
WITH_SMPL=1
modes=()
for arg in "$@"; do
    case "$arg" in
        --check) CHECK_ONLY=1 ;;
        --no-smpl) WITH_SMPL=0 ;;
        all|inhouse|omre|grail) modes+=("$arg") ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "[ERROR] unknown argument: $arg (expected all|inhouse|omre|grail|--no-smpl|--check)"; exit 2 ;;
    esac
done
[ ${#modes[@]} -gt 0 ] || modes=(all)
has() { [[ " ${modes[*]} " == *" $1 "* || " ${modes[*]} " == *" all "* ]]; }

rows=""
if has inhouse; then
    if [ "$WITH_SMPL" = 1 ]; then
        rows=$(lock_rows data/)
    else
        rows=$(lock_rows data/ reconstructed_motions)
    fi
fi

if [ "$CHECK_ONLY" = 1 ]; then
    [ -z "$rows" ] || verify_rows "$rows" data/
    exit
fi

use_venv

if has inhouse; then
    lean_sparse=$((1 - WITH_SMPL))
    sync_rows "$rows" "$lean_sparse"

    echo
    echo "=== install: shipped EgoHTR motion/terrain pairs ==="
    python -m orcs.cli.sync_native_data

    echo
    echo "=== generate: nominal motion ==="
    nominal_root="${ORCS_DATA_ROOT:-$REPO_ROOT/data}/nominal_motions"
    nominal="$nominal_root/nominal/stand/sample1/motion.npz"
    if [ -f "$nominal" ]; then
        echo "[ NOM OK ] already present"
    else
        orcs-make-nominal --out "$nominal_root" --device cpu
    fi

    echo
    echo "=== generate: BicycleKick reference (from YOUR BONES-SEED copy; derived, never shipped) ==="
    bones="${BONES_SEED_DIR:-$HOME/.local/share/bones-seed}/flip_360_001__A304.npz"
    kick="${ORCS_DATA_ROOT:-$REPO_ROOT/data}/bicycle_kick_motions/flip_kick/sample0"
    stale=$(python -c "import json, sys; from orcs.cli.make_bicycle_kick_reference import BUILDER
try: print(int(json.load(open(sys.argv[1])).get('builder', 0) < BUILDER))
except FileNotFoundError: print(1)" "$kick/metadata.json")
    if [ "$stale" = 0 ]; then
        echo "[ KICK OK ] already present"
    elif [ -f "$bones" ]; then
        orcs-make-bicycle-kick --source "$bones"
    elif [ -f "$kick/motion.npz" ]; then
        echo "[ KICK !! ] reference predates this builder and no BONES-SEED clip at $bones to rebuild it (set BONES_SEED_DIR)"
    else
        echo "[ KICK -- ] no BONES-SEED clip at $bones: Orcs-BicycleKick-* stays unregistered (set BONES_SEED_DIR)"
    fi
fi

sources=()
has omre && sources+=(omni)
has grail && sources+=(grail)
if [ ${#sources[@]} -gt 0 ]; then
    args=(--sources "$(IFS=,; echo "${sources[*]}")")
    [ "$WITH_SMPL" = 1 ] || args+=(--no-smpl)
    bash "$SETUP_DIR/perceptive_locomotion.sh" "${args[@]}"
fi

[ -z "$rows" ] || verify_rows "$rows" data/
