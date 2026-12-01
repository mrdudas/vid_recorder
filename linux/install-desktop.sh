#!/bin/sh
# Start icon on the desktop and in the application list (Linux, freedesktop).
dir=$(cd "$(dirname "$0")/.." && pwd)
chmod +x "$dir/linux/start.sh" "$dir/run.sh"
entry="[Desktop Entry]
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
apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$apps"
printf '%s' "$entry" >"$apps/vid_recorder.desktop"
desk=$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")
if [ -d "$desk" ]; then
    printf '%s' "$entry" >"$desk/vid_recorder.desktop"
    chmod +x "$desk/vid_recorder.desktop"
    # GNOME desktop icons: allow launching without asking.
    gio set "$desk/vid_recorder.desktop" metadata::trusted true 2>/dev/null
    echo "$desk/vid_recorder.desktop"
fi
echo "$apps/vid_recorder.desktop"
