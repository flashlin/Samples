# HANDOFF

## Goal

新增 `gen-z-image-turbo.sh`（Z-Image-Turbo，mflux / MLX）做寫實文生圖，並用它重做第二張 banner（社群遊戲）的聖誕版，元素要像真實拍攝、不要 CG 感。上一個目標見 `docs/handoff-history-2026-12-01-gen-edit-xmas-banners.md`。

## Current Progress

- 已完成（未 commit）：
  - `gen-z-image-turbo.sh` → `src/zimage_gen.py`（thin launcher）。預設模型 `mflux-community/z-image-turbo-mflux-q8`（11 GB）＋ `--base-model z-image-turbo`，9 步，1024x1024；提示詞前綴 `prompt_zimage_`。
  - 共用層 `src/image_gen_common.py` 新增 `normalize_resolution_text`、`parse_dimensions`、`print_dry_run`、`execute_mflux`；`ernie_image_gen.py`、`qwen_edit_gen.py` 改用它們（ERNIE 解析度錯誤訊息改為英文）。測試改為 patch `image_gen_common.subprocess` / `shutil`。
  - `tests/test_zimage.py`；主環境 `.venv` 全套 73 passed、2 skipped。
  - `tests/test_p2m.py`：2 個測試需要 `.venv-sam3d` 的 `trimesh`、`pygltflib`、`open3d`，主環境改為 `pytest.importorskip` 並寫明原因；`.venv-sam3d/bin/python -m pytest tests/test_p2m.py` 10 passed。
  - 提示詞 `prompts/prompt_zimage_social_gaming_xmas.txt`（所有元素寫成實拍道具：蝕刻玻璃球、LED 燈串、鍍鉻拉霸滾輪 087、木輪盤、皮革足球、長曝光光繪）。
- Z-Image 實跑（16:21–16:25，2 張共 203 秒，約 11 s/步）：`outputs/zimage_turbo_social_gaming_xmas_1600x624_20261201_162157_seed_42.png`、`_seed_43.png`。
  - 好：人物與道具都像實拍（玻璃球、燈串、鍍鉻拉霸 087 正確、木輪盤、金亮粉星星）。
  - 缺：沒有足球、背景是素色深色布幕（沒有聖誕樹／雪／光暈）、沒有金色光軌；人物看手機而不是看鏡頭。
  - 根因：提示詞 658 tokens，超過 Z-Image 的 512-token 上限，後段被截掉（log 有 `WARNING: The prompt fills the 512-token limit of Z-Image`）。

## Blockers and Active Decisions

- 未驗證：Z-Image-Turbo 在本機的出圖速度與寫實程度。

## Next Steps

1. 使用者要求拉霸數字不要 087／0887（不吉利）。提示詞改成 888（預設），另在 session scratchpad 生 777 版比較；四張數字都正確：
   - 888：`outputs/zimage_turbo_social_gaming_xmas_1600x624_20261201_163127_seed_42.png`、`_seed_43.png`
   - 777：`outputs/zimage_turbo_social_gaming_xmas_777_1600x624_20261201_163444_seed_42.png`、`_seed_43.png`
   - seed 43 看鏡頭、有金星（推薦 888 seed 43）；seed 42 看手機。
2. 等使用者選定。

## Worktree State

- 分支 `master`。未 commit：`prompts/prompt_zimage_social_gaming_xmas.txt`（087 → 888）、`plans/HANDOFF.md`。
- 使用者原本就有的未 commit 檔：`prompts/prompt_ernie.txt`、`prompts/prompt_ernie_part1.txt`、`prompts/prompt_ernie_part2.txt`（不要動）。
