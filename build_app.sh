#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=safe.bareRepository
export GIT_CONFIG_VALUE_0=all

echo "Building SmartClip (app + CLI)..."
swift build -c release

APP_DIR="$SCRIPT_DIR/SmartClip.app"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
FRAMEWORKS_DIR="$CONTENTS_DIR/Frameworks"
RESOURCES_DIR="$CONTENTS_DIR/Resources"

rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$FRAMEWORKS_DIR" "$RESOURCES_DIR"

cp ".build/release/SmartClip" "$MACOS_DIR/SmartClip"
cp ".build/release/smartclip-cli" "$MACOS_DIR/smartclip-cli"
cp "Info.plist" "$CONTENTS_DIR/Info.plist"
if [ -f "Resources/AppIcon.icns" ]; then
    cp "Resources/AppIcon.icns" "$RESOURCES_DIR/AppIcon.icns"
fi
if [ -f "Resources/AppLogo.png" ]; then
    cp "Resources/AppLogo.png" "$RESOURCES_DIR/AppLogo.png"
fi
chmod +x "$MACOS_DIR/SmartClip" "$MACOS_DIR/smartclip-cli"

# Bundle dynamic libraries (libCLiteRTLM_mac.dylib) into Contents/Frameworks
for dylib in .build/release/*.dylib; do
    if [ -f "$dylib" ]; then
        cp -L "$dylib" "$FRAMEWORKS_DIR/"
    fi
done

for bin in "$MACOS_DIR/SmartClip" "$MACOS_DIR/smartclip-cli"; do
    if ! otool -l "$bin" | grep -q "@executable_path/../Frameworks"; then
        install_name_tool -add_rpath "@executable_path/../Frameworks" "$bin"
    fi
done

codesign --force --deep --sign - --identifier "com.smartclip.mac" "$APP_DIR"

echo "Packaged $APP_DIR"
echo "CLI binary: $MACOS_DIR/smartclip-cli"
