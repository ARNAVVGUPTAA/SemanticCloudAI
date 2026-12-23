#!/bin/sh
set -eu
cd "$(dirname "$0")"
root=$(pwd -P)
data=${XDG_DATA_HOME:-"$HOME/.local/share"}
id=io.github.SemanticCloud
bus=$id.SearchProvider
registration=/usr/local/share/gnome-shell/search-providers/$id.ini
desktop=$data/applications/$id.desktop
service=$data/dbus-1/services/$bus.service
if [ "$(id -u)" = 0 ]; then
  echo "Run as your desktop user. The registration step invokes sudo." >&2
  exit 1
fi
if [ "${1:-}" = --remove ]; then
  sudo rm -f "$registration"
  rm -f "$desktop" "$service"
  echo 'Log out and back in to remove the provider.'
  exit 0
fi
/usr/bin/python -c 'from shell_search import Gio,XML; assert XML.is_file()'
.venv/bin/python nautilus_cloud.py install
mkdir -p "$(dirname "$desktop")" "$(dirname "$service")"
cat > "$desktop" <<END
[Desktop Entry]
Type=Application
Name=Semantic Cloud
Comment=Find indexed documents
Icon=folder-saved-search
Exec=nautilus "$HOME/Semantic Cloud"
Categories=Utility;
Terminal=false
END
desktop-file-validate "$desktop"
cat > "$service" <<END
[D-BUS Service]
Name=$bus
Exec=/usr/bin/python "$root/shell_search.py"
END
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
cat > "$tmp" <<END
[Shell Search Provider]
DesktopId=$id.desktop
BusName=$bus
ObjectPath=/io/github/SemanticCloud/SearchProvider
Version=2
END
sudo install -Dm644 "$tmp" "$registration"
echo 'Log out and back in. Check Settings → Search → Semantic Cloud.'
