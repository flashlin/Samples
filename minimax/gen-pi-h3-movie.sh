#!/usr/bin/env bash
# Generate a 30-second high-resolution (1024x576) photorealistic movie with native stereo audio
# using MiniMax pi-H3 (4-step FL2VA) + MiniMax H3 Fun ControlNet Union 2.0 (Depth + Pose),
# driven directly by the closer-framed (38mm) 30s Blender motion guide:
#   - Female performer: Gangnam Style dance (Mixamo real mocap)
#   - Male performer:   Fast continuous martial arts kata (CMU Empi real mocap)
#   - Setting:          Historic Taiwanese red-brick "永興商號" old-street storefront
#   - Camera:           Closer 38mm 360-degree Steadicam orbit (729 frames @ 24fps = 3 x 243)
#
# Usage:
#   ./gen-pi-h3-movie.sh                  # Full 30s 1024x576 4-step pi-H3 photorealistic render
#   ./gen-pi-h3-movie.sh --dry-run        # Validate workflow JSON & control video without GPU run
#   ./gen-pi-h3-movie.sh --steps 2        # Fast 2-step draft render
#   ./gen-pi-h3-movie.sh --upscale-1080p  # Enable SeedVR2 3B 1080p cinema upscaling

set -euo pipefail

MINIMAX_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHOT_NAME="yongxing_gangnam_martial_1024_30s"
SHOT_DIR="${MINIMAX_DIR}/shots/${SHOT_NAME}"
OUT_DIR="${MINIMAX_DIR}/outputs/${SHOT_NAME}"

if [[ ! -f "${SHOT_DIR}/shot.json" ]]; then
  echo "❌ Missing exported Stage 1 shot package at: ${SHOT_DIR}" >&2
  echo "   Re-export from Blender with:" >&2
  echo "   /Applications/Blender.app/Contents/MacOS/blender -b --python /Users/user/vdisk/qa-pair/labs/blender/scripts/export_for_pih3.py" >&2
  exit 1
fi

IS_DRY_RUN=0
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    IS_DRY_RUN=1
  fi
done

echo "🎬 Launching MiniMax pi-H3 + Fun ControlNet 2.0 (1024x576 | 30s / 729f @ 24fps)"
echo "   Shot guide : ${SHOT_DIR}/stage1/{depth.mp4,pose.mp4,pose_tracks.json}"
echo "   Export dir : ${OUT_DIR}"

"${MINIMAX_DIR}/stage2-render.sh" \
  --shot "${SHOT_NAME}" \
  --lighting "golden_hour" \
  --lens "50mm_natural" \
  --control-mode "depth+pose" \
  --strength 0.75 \
  --end-percent 0.78 \
  --size "1024x576" \
  --seconds 30 \
  --steps 4 \
  --seed 2026 \
  --scene-detail "authentic retro Taiwanese red-brick old street storefront with arched qilou arcade pillars, weathered wooden shuttered windows, cream carved parapet, traditional calligraphy wooden signboard reading 永興商號, warm golden late-afternoon sunlight casting crisp natural shadows across open stone street pavement, sharp architectural details" \
  --char-detail "energetic stylish young East Asian woman in her mid-20s with sharp detailed facial features, clear expressive eyes, lively high ponytail, bright joyful smile, crisp natural bare hands and fingers, wearing a fitted white cropped casual jacket, denim shorts, and white sneakers, dancing a playful energetic K-pop street dance with rhythmic crossed wrists bouncing in front of her chest and one bare empty hand waving and circling freely in the clear air above her head" \
  --char-detail "athletic focused East Asian male martial artist in his late 20s with sharp detailed facial features, intense focused eyes, short black hair, crisp well-defined fists and hands, wearing a traditional fitted dark indigo cotton Wing Chun Kung Fu jacket, loose black martial arts trousers, and cloth shoes, performing a fast continuous Chinese Wing Chun Kung Fu form with crisp centerline punches, forearm blocks, sweeping low stances, and an explosive flying leap" \
  --segment-prompt "Act 1 (0-10s): Medium-full closer shot in front of the sunlit red-brick 永興商號 archway as the 360-degree camera begins smoothly orbiting — sharp facial expressions and crisp empty-handed dance gestures as the woman on the left launches into the joyful bouncy K-pop dance with crossed forearms bouncing rhythmically while the martial artist on the right drops into a crisp low stance firing rapid centerline punches and sharp forearm blocks" \
  --segment-prompt "Act 2 (10-20s): The smooth 360-degree orbiting camera glides around the side and back of both performers at close medium-full range, capturing the woman's energetic bare-handed overhead arm circles and bouncy footwork with completely open empty hands alongside the martial artist's swift spinning strikes, sweeping low lunges, and crisp defensive blocks kicking up light golden dust" \
  --segment-prompt "Act 3 (20-30s): The orbiting camera sweeps back around to frame the grand 永興商號 signboard behind them for the climactic finale — crisp detailed faces and empty bare hands in vibrant K-pop dance grooves on the left paired with the martial artist's dramatic mid-air flying kung fu jump and powerful grounded finishing stance on the right" \
  --audio "upbeat energetic K-pop street dance beat and rhythmic sneaker steps on stone pavement blended with crisp kung fu cloth snapping, sharp fist air whooshes, solid martial arts foot stomps, and warm lively Taiwanese old-street afternoon ambiance" \
  "$@"

if [[ "${IS_DRY_RUN}" -eq 0 && -e "${SHOT_DIR}/stage2/latest.mp4" ]]; then
  TS="$(date +%Y%m%d_%H%M%S)"
  FINAL_OUT="${MINIMAX_DIR}/outputs/pih3_${SHOT_NAME}_${TS}.mp4"
  REAL_MP4="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${SHOT_DIR}/stage2/latest.mp4")"
  mv -f "${REAL_MP4}" "${FINAL_OUT}"
  rm -f "${SHOT_DIR}/stage2/latest.mp4" "${SHOT_DIR}/stage2"/final_pih3_*.mp4
  echo "✅ Final 30s 1024x576 pi-H3 movie (single file): ${FINAL_OUT}"
fi
