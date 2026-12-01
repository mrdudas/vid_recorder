#!/bin/sh
# Start icons on the desktop and in the application list (Linux,
# freedesktop): the program, and the service mode (service.sh).
dir=$(cd "$(dirname "$0")/.." && pwd)
chmod +x "$dir/linux/start.sh" "$dir/run.sh" "$dir/service.sh"
install() { # file name, contents
    apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
    mkdir -p "$apps"
    printf '%s' "$2" >"$apps/$1"
    echo "$apps/$1"
    desk=$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")
    if [ -d "$desk" ]; then
        printf '%s' "$2" >"$desk/$1"
        chmod +x "$desk/$1"
        # GNOME desktop icons: allow launching without asking.
        gio set "$desk/$1" metadata::trusted true 2>/dev/null
        echo "$desk/$1"
    fi
}
install vid_recorder.desktop "[Desktop Entry]
Type=Application
Name=vid_recorder
Comment=Felvétel az Allied Vision kamerával
Exec=\"$dir/linux/start.sh\"
Path=$dir
Icon=camera-video
Terminal=false
Categories=AudioVideo;Video;Recorder;
StartupWMClass=vid_recorder
"
install vid_recorder_service.desktop "[Desktop Entry]
Type=Application
Name=vid_recorder szervizmód
Comment=Claude Code a vid_recorder mappában, a legutóbbi munkamenet folytatása
Exec=\"$dir/service.sh\"
Path=$dir
Icon=utilities-terminal
Terminal=false
Categories=Development;
"
