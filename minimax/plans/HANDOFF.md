# HANDOFF

## Goal

新增 `gen-edit.sh`（Qwen-Image-Edit-2511，mflux / MLX）做「看圖照指令改圖」，並用它把百家樂 banner 改成：成年日本女性、藍色兩件式泳衣、聖誕節色調、文字不變。

使用者原本要求用 pi-H3，但 pi-H3 只能 t2v / i2v（影片），不能改圖；使用者 2026-12-01 同意改用 Qwen-Image-Edit-2511。

## Current Progress

- 已完成（未 commit）：
  - `gen-edit.sh` → `src/qwen_edit_gen.py`（thin launcher，走 `lib/run_python_entry.sh`）。
  - 共用小工具抽到 `src/image_gen_common.py`，`src/ernie_image_gen.py` 改為引用（ERNIE 剪貼簿訊息改成英文，測試跟著改）。
  - 測試 `tests/test_qwen_edit.py`；全套 63 passed，2 failed 為既有的 `test_p2m.py`（缺模組，與本次無關）。
  - 提示詞 `prompts/prompt_edit_baccarat_xmas.txt`。
- 模型：改用 `mflux-community/qwen-image-edit-2511-mflux-q8`（37.5 GB，已 8-bit），搭配 `--base-model qwen-image-edit-2511`（會套用 2511 的 `zero_cond_t`）。原版 `Qwen/Qwen-Image-Edit-2511` 57.7 GB 下載已停掉，HF cache 裡留有約 2 GB 未完成的 blob。
- q8 下載完成（14:23）：xet 版 14:13 因網路中斷失敗並清掉已下載的 28 GB，改用 `HF_HUB_DISABLE_XET=1`（HTTP，可續傳）重下成功；28 個檔案大小與 HF metadata 全部一致。
- 背景程序（14:24 起）：`./gen-edit.sh -i <scratchpad>/source_banner.png --prompt-file prompts/prompt_edit_baccarat_xmas.txt -y --seed 42`，1616x656、20 步，約 116 s/步（預計 15:05 完成），log 在 session scratchpad `qwen_edit_run.log`。
- 背景程序（14:26 起）：ERNIE 東南亞女性＋聖誕洋裝版 `prompts/prompt_ernie_baccarat_xmas_sea.txt`，1568x640、seed 42/43，log 在 session scratchpad `ernie_xmas_sea.log`。
- 下載期間先用 ERNIE-Image-Turbo 純文生圖做替代版（使用者要求）：`prompts/prompt_ernie_baccarat_xmas.txt`，1568x640、8 步、seed 42/43，2 張共 328 秒。輸出 `outputs/ernie_turbo_prompt_ernie_baccarat_xmas_1568x640_20261201_141608_seed_42.png`、`..._seed_43.png`。兩張文字拼字都正確、logo 三段結構符合描述。
- 原圖：session scratchpad `source_banner.png`（870x352）。scratchpad 可能被清掉，必要時請使用者重給。

## Blockers and Active Decisions

- 未驗證：Mac 上每步秒數、q8 版能否正常改圖、文字是否真的保留。
- 預設解析度 `auto` = 約 1 MP、同原圖比例（此圖 → 1616x656），預設 20 步。

## Next Steps

1. 等 Qwen 改圖完成（log 出現 `🎉 Done:`）。
2. 記錄總時間，目視檢查人物、泳衣、聖誕色調、文字。
3. 字壞掉時：先試 `--negative-prompt "distorted text, misspelled letters"` 或換 seed，再回報。

## Worktree State

- 分支 `master`，本次程式改動已 commit 並 push。
- 使用者原本就有的未 commit 檔：`prompts/prompt_ernie.txt`、`prompts/prompt_ernie_part1.txt`、`prompts/prompt_ernie_part2.txt`（不要動）。
- 本次改動：新增 `gen-edit.sh`、`src/image_gen_common.py`、`src/qwen_edit_gen.py`、`tests/test_qwen_edit.py`、`prompts/prompt_edit_baccarat_xmas.txt`；修改 `src/ernie_image_gen.py`、`tests/test_ernie_image.py`、`plans/HANDOFF.md`。
