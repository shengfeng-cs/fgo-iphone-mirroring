#!/bin/zsh
# 在访达里双击打开：启动 FGO 网页控制台，并自动打开浏览器。
# 如果已经有一个旧的控制台在运行，会先把它停掉（相当于重启，换上最新代码）。
DIR="${0:A:h}"
cd "$DIR" || exit 1
PORT=8765

if [[ ! -x "$DIR/.venv/bin/python" ]]; then
  echo "第一次使用，正在安装依赖（需要联网，约 1~2 分钟）……"
  if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    echo "需要 Python 3.10 或更高版本：到 https://www.python.org/downloads/ 下载安装后再双击一次"
    echo "按回车键退出"; read
    exit 1
  fi
  if ! { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }; then
    rm -rf .venv
    echo "安装失败，检查网络后再双击一次。按回车键退出"; read
    exit 1
  fi
fi

for pid in $(lsof -ti tcp:$PORT 2>/dev/null); do
  if ps -o command= -p "$pid" | grep -q "fgo.py web"; then
    echo "停止旧的控制台（进程 $pid）"
    kill "$pid"
    sleep 1
  else
    echo "端口 $PORT 被别的程序占用了：$(ps -o command= -p "$pid")"
    echo "按回车键退出"; read
    exit 1
  fi
done

echo "启动 FGO 网页控制台：http://127.0.0.1:$PORT"
echo "关掉这个窗口或按 Ctrl+C 就会退出控制台"
echo
exec "$DIR/.venv/bin/python" "$DIR/fgo.py" web --port $PORT
