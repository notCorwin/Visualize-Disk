#!/bin/bash
set -euo pipefail

for arg in "$@"; do
    [[ "$arg" == -h || "$arg" == --help ]] || continue
    cat <<'EOF'
./install.sh [--skip-build] [--no-install]

默认从当前源码构建并签名，然后替换 /Applications/Visualize Disk.app。
若应用正在运行，安装后退出并重新打开即可使用新版。

  --skip-build  使用已有的 target/release/visualize-disk，跳过编译
  --no-install  只打包到 target/release/bundle，不替换本机应用
  -h, --help    显示此帮助
EOF
    exit 0
done

ROOT="$(CDPATH= cd -- "$(dirname "$0")" && pwd)"
exec "$ROOT/scripts/package-macos.sh" "$@"
