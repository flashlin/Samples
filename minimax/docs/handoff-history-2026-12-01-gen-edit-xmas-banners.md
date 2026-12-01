# HANDOFF 封存：gen-edit.sh 與聖誕 banner（2026-12-01）

結案：使用者選定第二張 banner 用 ERNIE 寫實版（`outputs/ernie_turbo_prompt_ernie_social_gaming_xmas_real_1600x624_20261201_150836_seed_42.png` / `_seed_43.png`）；第一張不再處理。

## 實測數字

- Qwen-Image-Edit-2511 q8（mflux）在本機：單獨跑約 93–116 s/步，20 步約 32 分鐘（1648x640）；與 ERNIE 同時跑會拉長到 145–215 s/步。
- ERNIE-Image-Turbo Q8：1568x640 / 1600x624、8 步、2 張，單獨約 328–471 秒，與 Qwen 同跑約 729 秒。
- 下載：xet 斷線會清掉已下載內容；`HF_HUB_DISABLE_XET=1` 的 HTTP 下載可續傳。

## 結案前的 HANDOFF 原文

## HANDOFF

### Goal

新增 `gen-edit.sh`（Qwen-Image-Edit-2511，mflux / MLX）做「看圖照指令改圖」，並用它把百家樂 banner 改成：成年日本女性、藍色兩件式泳衣、聖誕節色調、文字不變。

使用者原本要求用 pi-H3，但 pi-H3 只能 t2v / i2v（影片），不能改圖；使用者 2026-12-01 同意改用 Qwen-Image-Edit-2511。

### Current Progress

- 已完成（未 commit）：
  - `gen-edit.sh` → `src/qwen_edit_gen.py`（thin launcher，走 `lib/run_python_entry.sh`）。
  - 共用小工具抽到 `src/image_gen_common.py`，`src/ernie_image_gen.py` 改為引用（ERNIE 剪貼簿訊息改成英文，測試跟著改）。
  - 測試 `tests/test_qwen_edit.py`；全套 63 passed，2 failed 為既有的 `test_p2m.py`（缺模組，與本次無關）。
  - 提示詞 `prompts/prompt_edit_baccarat_xmas.txt`。
- 模型：改用 `mflux-community/qwen-image-edit-2511-mflux-q8`（37.5 GB，已 8-bit），搭配 `--base-model qwen-image-edit-2511`（會套用 2511 的 `zero_cond_t`）。原版 `Qwen/Qwen-Image-Edit-2511` 57.7 GB 下載已停掉，HF cache 裡留有約 2 GB 未完成的 blob。
- q8 下載完成（14:23）：xet 版 14:13 因網路中斷失敗並清掉已下載的 28 GB，改用 `HF_HUB_DISABLE_XET=1`（HTTP，可續傳）重下成功；28 個檔案大小與 HF metadata 全部一致。
- Qwen 改圖實跑結果（14:24–15:12，2930 秒；大部分時間與 ERNIE 搶 GPU，單跑約 116 s/步，同跑 145–215 s/步）：`outputs/qwen_edit_baccarat_xmas_source_banner_1616x656_20261201_142400.png`。人物換成日本女性＋淺藍比基尼、背景保留龍／金幣／桌並加聖誕花圈與雪花；**文字壞掉**（BACCARAT 變成類似 "BACCCARAT"、Live 模糊、logo 縮小變形）。
- ERNIE 東南亞＋聖誕洋裝版：`outputs/ernie_turbo_prompt_ernie_baccarat_xmas_sea_1568x640_20261201_142627_seed_42.png`、`..._seed_43.png`，文字正確。
- 第二張 banner（社群遊戲，原圖 session scratchpad `source_social_banner.png` 720x280）ERNIE 聖誕版：
  - `prompts/prompt_ernie_social_gaming_xmas.txt` → `outputs/ernie_turbo_prompt_ernie_social_gaming_xmas_1600x624_20261201_145639_seed_42/43.png`：偏 3D 卡通。
  - `prompts/prompt_ernie_social_gaming_xmas_real.txt`（強調真實照片）→ `outputs/ernie_turbo_prompt_ernie_social_gaming_xmas_real_1600x624_20261201_150836_seed_42/43.png`（471 秒）：人物稍寫實，整體仍偏 CG；左側 6 顆泡泡含加號正確，右側 6 顆（要求 4 顆）。
- 原圖：session scratchpad `source_banner.png`（870x352）。scratchpad 可能被清掉，必要時請使用者重給。

### Blockers and Active Decisions

- 未驗證：Mac 上每步秒數、q8 版能否正常改圖、文字是否真的保留。
- 預設解析度 `auto` = 約 1 MP、同原圖比例（此圖 → 1616x656），預設 20 步。

### Next Steps

1. 第二張 Qwen 改圖已完成（15:21–15:53，1894 秒，約 93 s/步）：`outputs/qwen_edit_social_gaming_xmas_source_social_banner_1648x640_20261201_152137.png`。
   - 好：人物寫實、紅絲絨繞頸聖誕裝＋白毛邊＋金亮片、背景深綠紅＋雪花、足球紅緞帶、輪盤積雪。
   - 壞：伸出的左手臂變成半透明白色毛絨長條（假影）；拉霸機數字從 "087" 變成類似 "07"；泡泡數量與位置改變、加號移到右上；星星位置偏移。
2. 等使用者決定：換 seed 並在提示詞明寫「左手臂保持裸露皮膚、沒有袖子或毛邊」「087 三個數字」重跑（約 32 分鐘），或接受現狀。

### Worktree State

- 分支 `master`，本次程式改動已 commit 並 push。
- 使用者原本就有的未 commit 檔：`prompts/prompt_ernie.txt`、`prompts/prompt_ernie_part1.txt`、`prompts/prompt_ernie_part2.txt`（不要動）。
- 本次改動：新增 `gen-edit.sh`、`src/image_gen_common.py`、`src/qwen_edit_gen.py`、`tests/test_qwen_edit.py`、`prompts/prompt_edit_baccarat_xmas.txt`；修改 `src/ernie_image_gen.py`、`tests/test_ernie_image.py`、`plans/HANDOFF.md`。
