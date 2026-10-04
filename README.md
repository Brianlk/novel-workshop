# 🌧️ 雨生编辑器（Flora Editor）

> 面向中文文字与小说创作的 Windows 本地 AI 编辑器：用提示词模板组织设定，以文风系统提供参考，再调用用户选择的大语言模型生成和修改文章。

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.142-009688)
![PySide6](https://img.shields.io/badge/PySide6-6.11-41CD52)
![Platform](https://img.shields.io/badge/Platform-Windows-orange)
![License](https://img.shields.io/badge/License-MIT-green)

雨生编辑器是一款本地运行的桌面应用：它把人物、背景、剧情、范例和其他约束整理成可复用模板，通过可视化生成链路组合提示词，并将成稿、模板和文风语料保存在本机。

项目以 Windows 桌面端为正式产品形态，服务层内嵌于桌面进程，不提供 Web、SaaS 或远程自托管能力。

## 功能特点

- **项目管理**：多项目与章节管理，版本历史随时回溯与对比。
- **提示词模板管理**：将人物、背景、剧情、范例文章和其他约束分开保存，按写作需要启用。
- **多服务 AI 生成**：选择不同 AI 服务和模型，按模板、上下文与文风配置生成文章；支持续写、重写、扩写、润色与去 AI 味处理。
- **智能风格链**：从范例文章提取 Style Card，并按写作场景选择少量参考片段。
- **Style RAG 文风语料库**：导入大规模 TXT、DOC 或 DOCX 参考文本，检索与当前写作场景匹配的文风片段。
- **本地 Style Engine**：在本机分析中文句式节奏、标点和功能词等特征。
- **写作看板**：进度仪表盘，可视化各章节完成状态与整体进度。
- **人物关系图谱**：自动抽取并绘制人物关系图。
- **版本对比**：内置差异视图，直观比较两个版本的变化。
- **多格式导出**：将项目导出为 Markdown / TXT / EPUB。

## 技术栈

| 层 | 技术 |
| --- | --- |
| 服务层 | FastAPI + Uvicorn（内嵌于桌面进程，无需单独部署） |
| 桌面 UI | PySide6（Qt for Python） |
| 数据层 | SQLAlchemy 2.x ORM + SQLite（Alembic 迁移） |
| HTTP 客户端 | httpx |
| 导出 | ebooklib + lxml（EPUB） |

单进程架构：`desktop.main` 启动时在同一进程内拉起 FastAPI（uvicorn 运行于 QThread），UI 通过本机回环地址的 REST API 与服务层通信。

## 安装依赖

需要 Python 3.10 或更高版本：

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

开发（含测试与 Lint）：

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
```

## 启动命令

```powershell
.\.venv\Scripts\python -m desktop.main
```

启动后主窗口自动弹出，本地服务自动监听本机回环地址的空闲端口，无需任何手动配置。

开发检查与目录说明见[开发指南](docs/development.md)。

## 运行测试

```powershell
.\.venv\Scripts\python -m pytest tests/unit
```

## 打包说明

使用 PyInstaller 打包为单文件 EXE：

```powershell
.\.venv\Scripts\python -m pip install pyinstaller
.\.venv\Scripts\python -m PyInstaller flora-editor.spec --noconfirm
```

产物为 `dist/雨生编辑器.exe`，双击即可运行，无需安装 Python。也可直接运行打包脚本：

```powershell
.\build_exe.cmd
```

> 打包产物目录 `build/`、`dist/` 已加入 `.gitignore`。

## 重构说明

本项目已从 **Flask + Tauri（Web 前端 + Rust 壳）** 架构重构为 **FastAPI + PySide6** 纯 Python 桌面架构：

- **服务层**：Flask 降级方案替换为 FastAPI 应用工厂（`backend/app_factory.py`），uvicorn 运行在桌面进程内的 QThread 中，不再需要独立的 `flora-server.exe`。
- **桌面端**：Tauri/Rust 壳与浏览器前端（`server/` 中的 JS/CSS/HTML）替换为 PySide6 原生 Qt 界面（`desktop/`），并新增看板、关系图谱、版本对比与导出视图。
- **数据层**：Flask-SQLAlchemy 替换为独立的 SQLAlchemy 2.x ORM 与 Alembic 迁移（`backend/db/`）。
- **打包**：从「两个 EXE + NSIS 安装包」简化为 PyInstaller 单文件 EXE。

旧代码（`server/`、`scripts/`、`src-tauri/`、Node 配置与旧测试）已归档至 `_legacy_backup/`，仅作参考，不再参与构建与测试。

## 基本使用

1. 在"模板管理"中创建或选择人物、背景、剧情、范例文章等模板。
2. 在设置中配置 AI 服务及其 API Key。
3. 回到工作台，启用本次需要的模板，按需选择风格卡与上下文，点击"生成文章"。
4. 在编辑器中修改成稿，使用版本对比与历史记录管理文章。

## 许可证

[MIT](LICENSE)
