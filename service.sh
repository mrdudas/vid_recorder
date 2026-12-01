#!/bin/sh
# Service mode: Claude Code in this folder, continuing the last session
# (`claude -c`), in a terminal window. Asks first; does nothing if Claude is
# already running here. Desktop icon: linux/install-desktop.sh.
dir=$(cd "$(dirname "$0")" && pwd)
PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PATH

# The token from .env (not versioned): CLAUDE_TOKEN="...".
if [ -f "$dir/.env" ]; then
    . "$dir/.env"
fi
if [ -n "$CLAUDE_TOKEN" ]; then
    export CLAUDE_CODE_OAUTH_TOKEN="$CLAUDE_TOKEN"
fi

say() {
    if command -v zenity >/dev/null 2>&1; then
        zenity --info --title="vid_recorder szervizmód" --text="$1" 2>/dev/null
    else
        notify-send -i utilities-terminal "vid_recorder szervizmód" "$1" 2>/dev/null || echo "$1"
    fi
}

# Already running in this folder (or below it)?
for p in $(pgrep -x claude 2>/dev/null); do
    case "$(readlink "/proc/$p/cwd" 2>/dev/null)" in
        "$dir" | "$dir"/*)
            say "A szervizmód már fut (Claude Code, folyamat: $p)."
            exit 0
            ;;
    esac
done

if ! command -v claude >/dev/null 2>&1; then
    say "A Claude Code nincs telepítve (claude parancs nem található)."
    exit 1
fi

question="Tényleg szervizmódba akarsz váltani?

Elindul a Claude Code egy terminálablakban, és ott folytatja, ahol legutóbb abbahagyta."
if command -v zenity >/dev/null 2>&1; then
    zenity --question --title="vid_recorder szervizmód" --text="$question" \
        --ok-label="Igen, indítsd" --cancel-label="Mégse" 2>/dev/null || exit 0
elif [ -t 0 ]; then
    printf '%s [i/N] ' "$question"
    read -r answer
    case "$answer" in i | I | igen | Igen) ;; *) exit 0 ;; esac
else
    exit 1
fi

# After Claude ends the window stays open with a shell.
run="cd '$dir' && claude -c; exec \"\${SHELL:-/bin/sh}\""
if [ -t 0 ] && [ -t 1 ]; then
    cd "$dir" && exec claude -c
elif command -v ptyxis >/dev/null 2>&1; then
    exec ptyxis --new-window --working-directory="$dir" -- sh -c "$run"
elif command -v gnome-terminal >/dev/null 2>&1; then
    exec gnome-terminal --working-directory="$dir" -- sh -c "$run"
else
    exec x-terminal-emulator -e sh -c "$run"
fi
