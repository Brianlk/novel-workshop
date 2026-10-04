"""临时诊断入口：冻结环境下同步运行后端服务，异常直接抛出到控制台。"""
from __future__ import annotations

import sys
import traceback

print("[debug] 进程启动", flush=True)

from desktop.core.backend_bridge import BackendService, find_free_port, wait_for_backend

print("[debug] backend_bridge 导入完成", flush=True)


def main() -> int:
    port = find_free_port()
    print(f"[debug] 使用端口 {port}", flush=True)
    service = BackendService(port)
    import threading

    t = threading.Thread(target=service.run, daemon=True)
    t.start()
    print("[debug] 后端线程已启动，等待就绪", flush=True)
    try:
        ok = wait_for_backend(f"http://127.0.0.1:{port}", timeout=15)
    except Exception:
        traceback.print_exc()
        return 2
    print(f"[debug] 后端就绪: {ok}", flush=True)
    if ok:
        import httpx

        r = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=5)
        print(f"[debug] /api/health => {r.status_code} {r.text[:200]}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    code = main()
    print(f"[debug] 退出 code={code}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    raise SystemExit(code)
