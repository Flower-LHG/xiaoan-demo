# -*- coding: utf-8 -*-
"""小安 · 纵向推演 Demo 的可选本地静态服务器（只用 Python 标准库）。

用法：
    python xiaoan_demo/app.py
    python xiaoan_demo/app.py --port 8877 --no-open
"""
from __future__ import annotations

import argparse
import functools
import http.server
import threading
import webbrowser
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        # 本地 Demo：避免浏览器缓存旧数据，改了 data.js 刷新即生效
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt: str, *args) -> None:  # 安静一点
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="小安 · 纵向推演 Demo 本地服务器")
    parser.add_argument("--port", type=int, default=8765, help="端口（默认 8765）")
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    handler = functools.partial(Handler, directory=str(DEMO_DIR))
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as exc:
        raise SystemExit(f"端口 {args.port} 启动失败：{exc}\n可以换一个端口：python xiaoan_demo/app.py --port {args.port + 1}")

    url = f"http://127.0.0.1:{args.port}/index.html"
    print(f"小安 · 纵向推演 Demo 已启动：{url}")
    print("按 Ctrl+C 停止。")
    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
