# CHANGELOG

本檔是本專案唯一的紀錄。格式與規則見 `plan.md` §2.2 第 6 條：每個任務在同一個 commit 內補一行，
區段 `## YYYY-MM-DD` 由新到舊，`NN` 為當日流水號，`action` 取 plan／add／debug／refactor／test／audit。
日期是紀錄識別碼，不是時程。

## 2026-09-07

- `2026-09-07-01` add — 建立倉庫骨架：git 初始化、`plan.md` §3.2 的目錄配置、`pyproject.toml`、`.python-version`（3.12）、`.gitignore`、`.gitattributes`（強制 LF，避免 CRLF 讓 `reproduce.sh` 在 bash 下失效）；`uv sync` 解析到 torch 2.11.0+cu128 與 torchvision 0.26.0+cu128（cu128 index 上 cp312/win_amd64 的最新版），`uv.lock` 一併入版控。
