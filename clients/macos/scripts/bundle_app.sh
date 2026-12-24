#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG="${1:-debug}"

cd "${PKG_DIR}"
SDK_ARGS=()
if [[ ! -d "/Applications/Xcode.app" && -d "/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk" ]]; then
    # Command Line Tools 6.4.4 does not ship SwiftUIMacros required by MacOSX27.3.sdk's @State macro.
    SDK_ARGS=(--sdk /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk)
fi

swift build -c "${CONFIG}" "${SDK_ARGS[@]}"

BIN_PATH="$(swift build -c "${CONFIG}" "${SDK_ARGS[@]}" --show-bin-path)/NotesBotApp"
APP_DIR="${PKG_DIR}/build/NotesBot.app"
CONTENTS_DIR="${APP_DIR}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"

CORE_DIR="$(cd "${PKG_DIR}/../../core" && pwd)"

rm -rf "${APP_DIR}"
mkdir -p "${MACOS_DIR}"
cp "${BIN_PATH}" "${MACOS_DIR}/NotesBotApp"
chmod +x "${MACOS_DIR}/NotesBotApp"

cat > "${CONTENTS_DIR}/Info.plist" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>NotesBotApp</string>
    <key>CFBundleIdentifier</key>
    <string>local.notesbot.macos</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Notes Bot</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.2.4</string>
    <key>CFBundleVersion</key>
    <string>6</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NotesBotCoreDir</key>
    <string>${CORE_DIR}</string>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
    </dict>
</dict>
</plist>
EOF

codesign --force --deep --sign - --identifier local.notesbot.macos "${APP_DIR}"

echo "Bundled: ${APP_DIR}"
echo "Launch with: open \"${APP_DIR}\""
