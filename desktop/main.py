"""桌面端入口：进程内启动本地服务并打开主窗口。

用法：python -m desktop.main
"""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication, QMessageBox


def main() -> int:  # pragma: no cover - GUI 入口
    from desktop.core.api_client import ApiClient
    from desktop.core.backend_bridge import BackendService, find_free_port, wait_for_backend
    from desktop.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    port = find_free_port()
    service = BackendService(port)
    service.start()

    if not wait_for_backend(service.base_url):
        service.stop()
        QMessageBox.critical(None, "启动失败", "本地服务启动超时，请重试或查看日志。")
        return 1

    window = MainWindow(ApiClient(service.base_url))
    window.show()

    app.aboutToQuit.connect(service.stop)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
