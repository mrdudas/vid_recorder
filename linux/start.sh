#!/bin/sh
# Desktop launcher (linux/install-desktop.sh): run.sh with the user's Rust
# on the PATH (a desktop session has no ~/.cargo/bin, and run.sh would then
# take the release path and unpack a release over the git checkout), one
# copy only (two would fight over the camera), output to a log file.
dir=$(cd "$(dirname "$0")/.." && pwd)
[ -d "$HOME/.cargo/bin" ] && PATH="$HOME/.cargo/bin:$PATH" && export PATH
if pgrep -x vid_recorder >/dev/null 2>&1; then
    notify-send -i camera-video "vid_recorder" "A program már fut." 2>/dev/null
    exit 0
fi
log="${XDG_STATE_HOME:-$HOME/.local/state}/vid_recorder.log"
mkdir -p "$(dirname "$log")"
exec "$dir/run.sh" "$@" >"$log" 2>&1
