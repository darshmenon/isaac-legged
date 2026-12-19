#!/bin/bash
# Train an Isaac Lab task with rsl_rl, play the policy back with video, and write MP4 + GIF.
# usage: scripts/train_play_record.sh NAME TRAIN_TASK PLAY_TASK NUM_ENVS ITERATIONS   (run from the Isaac Lab clone, Isaac env active)
# optional env: OUT=output dir, TRAIN_TIMEOUT=seconds (default 3600, kills a hung run), PLAY_TIMEOUT=seconds (default 900)
# example: scripts/train_play_record.sh anymal_d Isaac-Velocity-Flat-Anymal-D-v0 Isaac-Velocity-Flat-Anymal-D-Play-v0 2048 250
set -e
NAME=$1; TT=$2; PT=$3; ENVS=${4:-2048}; ITERS=${5:-300}; OUT=${OUT:-$HOME/isaac_demos}; mkdir -p "$OUT"
TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-3600}; PLAY_TIMEOUT=${PLAY_TIMEOUT:-900}
START=$(date +%s)
export OMNI_KIT_ACCEPT_EULA=YES TERM=xterm PYTHONUNBUFFERED=1
timeout -k 60 "$TRAIN_TIMEOUT" python scripts/reinforcement_learning/rsl_rl/train.py --task "$TT" --headless --num_envs "$ENVS" --max_iterations "$ITERS" --seed 1 | tee "$OUT/${NAME}_train.log" | grep -E "Mean reward" | tail -1
# only accept a run folder created by this script, so a failed start cannot record an old policy
RUN=$(ls -dt logs/rsl_rl/*/*/ 2>/dev/null | head -1)
[ -n "$RUN" ] && [ "$(stat -c %Y "$RUN")" -ge "$START" ] || { echo "no new training run found, nothing to record" >&2; exit 1; }
CK=$(ls -t ${RUN}model_*.pt 2>/dev/null | head -1)
[ -n "$CK" ] || { echo "no checkpoint in $RUN" >&2; exit 1; }
timeout -k 60 "$PLAY_TIMEOUT" python scripts/reinforcement_learning/rsl_rl/play.py --task "$PT" --num_envs 16 --headless --enable_cameras --video --video_length 450 --checkpoint "$PWD/$CK"
V=$(ls -t ${RUN}videos/play/*.mp4 2>/dev/null | head -1)
[ -n "$V" ] || { echo "no video was written (run folder kept: $RUN)" >&2; exit 1; }
cp "$V" "$OUT/$NAME.mp4"
ffmpeg -y -loglevel error -i "$V" -vf "fps=10,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse" "$OUT/$NAME.gif"
echo "wrote $OUT/$NAME.mp4 and .gif"
