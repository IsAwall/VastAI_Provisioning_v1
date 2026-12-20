#!/bin/bash
# =============================================================================
# ai-dock / ComfyUI provisioning for vast.ai -- MiniMax H3 (Hailuo 3.0) Ref2VA -- v4
# TI2V v12 machinery + v13 xet watchdog + Ref2V v3 fixes, ref2va manifest.
#
# USE
#   Host this file as raw text and set PROVISIONING_SCRIPT=<raw-url> on the
#   instance. It runs on every boot. Default pull ~126 GB: 180 GB volume minimum.
#   Text encoder and both VAEs are the same files TI2V v12 uses, so a volume
#   that already ran v12 only fetches the ref2va DiT + the turbo LoRA (~68 GB).
#   Nothing fl2va is deleted: the volume can stay shared with TI2V.
#
# ENV
#   HF_TOKEN=<token>             recommended (never put the token in this file)
#   CIVITAI_TOKEN=<token>        only needed if CIVITAI_FILES has entries
#   COMFY_UPDATE=1               update ComfyUI core                  (default 1)
#   COMFY_TRACK=release|master   what "latest" means for core       (default release)
#   COMFY_PIN=<tag|sha>          hold core at this ref (overrides COMFY_TRACK)
#   NODE_UPDATE=1                update custom nodes                 (default 1)
#   GIT_FORCE_RESET=1            discard local edits/commits that block an update
#   RESTART_COMFY_ON_UPDATE=1    restart comfyui when code moved     (default 1)
#   FORCE_DEPS=1                 reinstall pip requirements even if unchanged
#
#   DIFF_VARIANT=bf16            ref2va DiT: bf16 | int8_convrot | pruned_bf16 |
#                                pruned_int8_convrot | pruned_fp8_scaled | pruned_w6a8
#   TE_VARIANT=bf16              encoder: bf16 | int8_convrot | nvfp4_awq
#
#   ACCEL_LIGHTX2V=1             lightx2v ref2v turbo 8-step v1.1 768p   (default 1)
#   ACCEL_LIGHTX2V_AB=0          also fetch ref2v 8-step v1.0 768p, 4-step v1.0 768p
#                                and 4-step v0.1 for A/B               (+5.9 GB)
#   ACCEL_FUSION=0|lite|full     lightx2v Turbo Fusion (ref2v)          (default 0)
#   FUSION_STEPS=8|4|both        which Fusion step count(s)            (default 8)
#   ACCEL_PDD=0                  Alibaba PAI Ref2VA Acc-8Step, core loader (default 0)
#   ACCEL_PDD_NODEPACK=0         Jalen-Brunson PDD pack + original file (A/B only)
#
#   WANT_CONTEXT_LOOP=0          ethanfel Context-Loop pack (fl2va extension tool)
#   WANT_LATENT_GUIDE=1          Add Guide for MiniMax H3 (Latent): continuation
#                                guide sliced from the previous clip's latent,
#                                no VAE round trip                    (default 1)
#   WANT_SEEDVR2=1               fetch SeedVR2 restore weights (+15 GB)
#   PURGE_LEGACY_SEEDVR2=1       delete the old third-party SeedVR2 pack + weights
#   FIX_FLASH_ATTN=0             skip the half-installed flash-attn guard
#   INSTALL_SAGE=1               install SageAttention (drafts only)
#
#   HF_DL_BACKEND=auto|xet|aria2 HF download path (default auto: xet, falling
#                                back to 16-connection aria2 if xet fails/stalls/crawls)
#   HF_STALL_SECS=120 HF_MIN_MIBS=100 HF_GRACE_SECS=180 HF_MAX_SHRINKS=2
#                                auto-fallback thresholds (see dl_xet)
#   HF_PROGRESS_SECS=30          [progress] line interval
#   XET_HIGH_PERF=auto|0|1       HF_XET_HIGH_PERFORMANCE (auto = on if RAM >= 64 GB)
#
# v4 CHANGES (vs TI2V v12)
#   - Diffusion model is ref2va (DIFF_VARIANT picks precision). fl2va and ref2va
#     are different weights; the core reference node needs ref2va.
#   - fl2v turbo LoRAs and the HardGravy Civitai merge removed: fl2va-trained,
#     they load onto ref2va without error but mismatch the adaLN branch.
#   - Default turbo: lightx2v ref2v 8-step v1.1 768p. Older ref2v files, Turbo
#     Fusion and PDD Acc-8Step are opt-in A/B axes. WANT_TURBO (Larryvrh pack)
#     dropped: it served an fl2va LoRA.
#   - MIN core 0.35.0 (native PDD head-bank loading).
#   - Context-Loop pack is opt-in (WANT_CONTEXT_LOOP=1).
#   - Xet watchdog from v13: progress counted against the high-water mark,
#     discarded-data detection (HF_MAX_SHRINKS), XET_HIGH_PERF switch.
#   - From Ref2V v3: requirements marker written only after a SUCCESSFUL pip
#     install (v12 marked before installing, so a failed install was never
#     retried); core requirements reinstall when their hash changes; every
#     exact comfy* pin in requirements.txt enforced; safe.directory set once;
#     manifest validated before downloading; layout check derives its node list
#     from NODES; fl2v-named LoRAs flagged; .hf_stage removed after a verified
#     download.
#   - remote_size really memoised now. v3's cache lived inside $(...) subshells
#     and was thrown away, so every file was still HEAD-requested twice.
# =============================================================================

set -o pipefail

mkdir -p "${WORKSPACE:-/workspace}"
exec > >(tee -a "${WORKSPACE:-/workspace}/provisioning.log") 2>&1
echo ""
echo "########## provisioning run (MiniMax H3 Ref2VA v4): $(date -u '+%Y-%m-%d %H:%M:%S UTC') ##########"

COMFY="${WORKSPACE:-/workspace}/ComfyUI"
NODES_DIR="${COMFY}/custom_nodes"

COMFY_UPDATE="${COMFY_UPDATE:-1}"
COMFY_TRACK="${COMFY_TRACK:-release}"
NODE_UPDATE="${NODE_UPDATE:-1}"
FORCE_DEPS="${FORCE_DEPS:-0}"
RESTART_COMFY_ON_UPDATE="${RESTART_COMFY_ON_UPDATE:-1}"
DIFF_VARIANT="${DIFF_VARIANT:-bf16}"
TE_VARIANT="${TE_VARIANT:-bf16}"
ACCEL_LIGHTX2V="${ACCEL_LIGHTX2V:-1}"
ACCEL_LIGHTX2V_AB="${ACCEL_LIGHTX2V_AB:-0}"
ACCEL_FUSION="${ACCEL_FUSION:-0}"
FUSION_STEPS="${FUSION_STEPS:-8}"
ACCEL_PDD="${ACCEL_PDD:-0}"
ACCEL_PDD_NODEPACK="${ACCEL_PDD_NODEPACK:-0}"
WANT_CONTEXT_LOOP="${WANT_CONTEXT_LOOP:-0}"
WANT_LATENT_GUIDE="${WANT_LATENT_GUIDE:-1}"
WANT_SEEDVR2="${WANT_SEEDVR2:-0}"
echo "[provisioning] comfy_update=${COMFY_UPDATE} track=${COMFY_TRACK} pin=${COMFY_PIN:-<none>} node_update=${NODE_UPDATE}"
echo "[provisioning] diff=${DIFF_VARIANT} te=${TE_VARIANT} lightx2v=${ACCEL_LIGHTX2V} lightx2v_ab=${ACCEL_LIGHTX2V_AB} fusion=${ACCEL_FUSION}/${FUSION_STEPS} pdd=${ACCEL_PDD} pdd_nodepack=${ACCEL_PDD_NODEPACK}"
echo "[provisioning] context_loop=${WANT_CONTEXT_LOOP} latent_guide=${WANT_LATENT_GUIDE} seedvr2=${WANT_SEEDVR2} force_deps=${FORCE_DEPS} restart=${RESTART_COMFY_ON_UPDATE} force_reset=${GIT_FORCE_RESET:-0}"

[[ -f /opt/ai-dock/etc/environment.sh ]] && source /opt/ai-dock/etc/environment.sh
[[ -f /opt/ai-dock/bin/venv-set.sh    ]] && source /opt/ai-dock/bin/venv-set.sh comfyui

# ---------------------------------------------------------------------------
# Python / pip helpers
# ---------------------------------------------------------------------------
if   [[ -n "${COMFYUI_VENV_PYTHON:-}" && -x "${COMFYUI_VENV_PYTHON}" ]]; then
    PY="$COMFYUI_VENV_PYTHON"
elif [[ -x /venv/main/bin/python ]]; then
    PY="/venv/main/bin/python"
elif [[ -x /opt/environments/python/comfyui/bin/python ]]; then
    PY="/opt/environments/python/comfyui/bin/python"
else
    PY="$(ps -eo args 2>/dev/null | grep '[m]ain.py' | grep -oE '^[^ ]*python[^ ]*' | head -1)"
    [[ -x "$PY" ]] || PY="$(command -v python3 || command -v python)"
fi
echo "[provisioning] using python: ${PY:-<none found>}"

pip_install() {
    "$PY" -m pip install "$@" && return 0
    echo "[pip] retrying with --break-system-packages"
    "$PY" -m pip install --break-system-packages "$@"
}

ensure_pkg() {
    command -v "$1" >/dev/null 2>&1 && return 0
    echo "[provisioning] '$1' missing -> installing '$2'"
    apt-get update -qq && apt-get install -y -qq "$2" \
        || echo "[provisioning] WARNING: failed to install '$2'"
}

ensure_pkg git    git
ensure_pkg curl   curl
ensure_pkg aria2c aria2

# Provisioning runs as root; the volume is often owned by another uid. Without
# this every git call fails with "dubious ownership" and updates silently no-op.
# Idempotent: added once, not appended on every boot.
if git config --global --get-all safe.directory 2>/dev/null | grep -qx '\*'; then
    echo "[git] safe.directory already configured"
else
    git config --global --add safe.directory '*' 2>/dev/null \
        && echo "[git] safe.directory configured" \
        || echo "[git] WARNING: could not set safe.directory -- git ops may fail"
fi

# ---------------------------------------------------------------------------
# flash-attn guard
# A half-installed flash_attn makes xformers take the flash path and die, which
# kills every node that imports diffusers. Nothing here needs flash-attn, so
# the fix is removal. Must run before torch pins are written.
# ---------------------------------------------------------------------------
fix_flash_attn() {
    local rc out pkgdir detail

    out="$("$PY" - <<'PYEOF'
import importlib, os, sys
try:
    import flash_attn
except Exception:
    print("ABSENT\t\t"); sys.exit(0)

paths = list(getattr(flash_attn, "__path__", []) or [])
d = paths[0] if paths else os.path.dirname(getattr(flash_attn, "__file__", "") or "")
try:
    importlib.import_module("flash_attn.flash_attn_interface")
except Exception as e:
    print("BROKEN\t%s\t%s" % (d, e)); sys.exit(7)
print("OK\t%s\t%s" % (d, getattr(flash_attn, "__version__", "?"))); sys.exit(0)
PYEOF
)"
    rc=$?
    pkgdir="$(printf '%s' "$out" | awk -F'\t' 'NR==1{print $2}')"
    detail="$(printf '%s' "$out" | awk -F'\t' 'NR==1{print $3}')"

    case "$(printf '%s' "$out" | awk -F'\t' 'NR==1{print $1}')" in
        ABSENT) echo "[flash] not installed (fine)"; return 0 ;;
        OK)     echo "[flash] healthy (${detail:-?})"; return 0 ;;
    esac
    (( rc == 7 )) || { echo "[flash] unexpected probe state, leaving alone"; return 0; }

    echo "[flash] !!! half-installed flash_attn: ${detail}"
    echo "[flash] !!! removing it (breaks every diffusers-based node otherwise)"
    "$PY" -m pip uninstall -y flash-attn flash_attn >/dev/null 2>&1 || true
    if [[ -n "$pkgdir" && "$pkgdir" == */flash_attn ]]; then
        rm -rf "$pkgdir"
        rm -rf "${pkgdir%/*}"/flash_attn-*.dist-info "${pkgdir%/*}"/flash_attn-*.egg-info
    fi
    if "$PY" -c "import xformers.ops" 2>/dev/null; then
        echo "[flash] xformers imports cleanly again"
    else
        echo "[flash] xformers still broken -> removing it too"
        "$PY" -m pip uninstall -y xformers >/dev/null 2>&1 || true
    fi
    "$PY" - <<'PYEOF'
import importlib.util as u
if u.find_spec("diffusers") is None:
    print("[flash] diffusers not installed -- nothing further to verify")
else:
    try:
        import diffusers.models.embeddings  # noqa: F401
        print("[flash] diffusers imports cleanly -- fixed")
    except Exception as e:
        print("[flash] WARNING: diffusers still fails: %s" % e)
PYEOF
}

# ---------------------------------------------------------------------------
# Torch pins
# Snapshot the installed CUDA stack into a constraints file so no requirements
# install can swap the pinned torch wheel for a generic one.
# ---------------------------------------------------------------------------
CONSTRAINTS="/tmp/torch-pins.txt"

write_torch_pins() {
    : > "$CONSTRAINTS"
    "$PY" - >> "$CONSTRAINTS" <<'PYEOF' || true
import importlib.metadata as md
import importlib.util as u
for p in ("torch", "torchvision", "torchaudio", "torchsde",
          "triton", "pytorch-triton", "xformers",
          "sageattention", "flash-attn"):
    mod = p.replace("-", "_")
    try:
        if u.find_spec(mod) is None:
            continue
    except Exception:
        continue
    try:
        print("%s==%s" % (p, md.version(p)))
    except Exception:
        pass
PYEOF
    if [[ -s "$CONSTRAINTS" ]]; then
        echo "[pins] torch stack pinned:"
        sed 's/^/[pins]   /' "$CONSTRAINTS"
    else
        echo "[pins] nothing to pin (torch not importable yet?)"
    fi
}

# pip_reqs <requirements-file> <label>
pip_reqs() {
    local req="$1" label="$2"
    [[ -f "$req" ]] || return 0
    if [[ -s "$CONSTRAINTS" ]]; then
        pip_install --no-cache-dir -c "$CONSTRAINTS" -r "$req" && return 0
        echo "[pip] ${label}: constrained install failed (something wants to move torch)"
        echo "[pip] ${label}: retrying unconstrained; CUDA is verified afterwards"
    fi
    pip_install --no-cache-dir -r "$req" || { echo "[pip] ${label}: requirements FAILED"; return 1; }
}

# reqs_changed <repo_path> <requirements_file> -> 0 when new or content changed.
# The marker is written by reqs_mark only after a SUCCESSFUL install, so a
# failed pip run is retried next boot instead of being remembered as done.
reqs_changed() {
    local path="$1" req="$2" sum old
    [[ -f "$req" ]] || return 1
    sum="$(sha256sum "$req" | awk '{print $1}')"
    old="$(cat "${path}/.prov_reqs.sha256" 2>/dev/null)"
    [[ "$sum" != "$old" ]]
}
reqs_mark() {
    local path="$1" req="$2"
    [[ -f "$req" ]] && sha256sum "$req" | awk '{printf "%s", $1}' > "${path}/.prov_reqs.sha256"
}

CHANGED_ANY=0

verify_torch() {
    "$PY" - <<'PYEOF' || true
try:
    import torch
    ok = torch.cuda.is_available()
    print("[torch] %s | cuda %s | device: %s" % (
        torch.__version__, torch.version.cuda,
        torch.cuda.get_device_name(0) if ok else "NONE"))
    if ok:
        free, total = torch.cuda.mem_get_info(0)
        print("[torch] vram: %.1f GB total" % (total / 1024**3))
    else:
        print("[torch] !!! CUDA UNAVAILABLE -- torch wheel was probably replaced.")
        print("[torch] !!! Reinstall the pinned build for your CUDA line.")
except Exception as e:
    print("[torch] not importable: %s" % e)
PYEOF
}

echo "=================== FLASH-ATTN GUARD ==================="
if [[ "${FIX_FLASH_ATTN:-1}" == "1" ]]; then fix_flash_attn; else echo "[flash] skipped (FIX_FLASH_ATTN=0)"; fi

echo "=================== TORCH PINS ==================="
write_torch_pins

# bf16 DiT (66.3 GB) + bf16 encoder (51.5 GB) only works if the evicted encoder
# can sit in system RAM. 128 GB minimum.
echo "=================== HOST MEMORY ==================="
RAM_GB="$(free -g 2>/dev/null | awk '/^Mem:/{print $2}')"
if [[ -n "$RAM_GB" ]]; then
    echo "[mem] system RAM: ${RAM_GB} GB"
    if (( RAM_GB < 128 )) && [[ "$TE_VARIANT" == "bf16" ]]; then
        echo "[mem] !!! under 128 GB with a bf16 encoder: it will be re-read from disk every"
        echo "[mem] !!! run. TE_VARIANT=int8_convrot, or more RAM."
    fi
fi

# ---------------------------------------------------------------------------
# git_sync <repo_path> <label> <mode> [pin]
#   mode: release = latest semver tag   branch = default branch, fast-forward
#   pin overrides mode.
# Returns: 0 = HEAD moved   1 = could not update   2 = already current
# ---------------------------------------------------------------------------
git_default_branch() {
    local path="$1" def
    def="$(git -C "$path" symbolic-ref --quiet --short refs/remotes/origin/HEAD 2>/dev/null | sed 's|^origin/||')"
    if [[ -z "$def" ]]; then
        git -C "$path" remote set-head origin --auto >/dev/null 2>&1
        def="$(git -C "$path" symbolic-ref --quiet --short refs/remotes/origin/HEAD 2>/dev/null | sed 's|^origin/||')"
    fi
    if [[ -z "$def" ]]; then
        local c
        for c in master main; do
            git -C "$path" show-ref --verify --quiet "refs/remotes/origin/${c}" && { def="$c"; break; }
        done
    fi
    printf '%s' "$def"
}

git_sync() {
    local path="$1" label="$2" mode="$3" pin="${4:-}"
    local before after target branch def
    [[ -d "${path}/.git" ]] || { echo "[git] ${label}: not a git checkout, skipping"; return 1; }

    before="$(git -C "$path" rev-parse --short HEAD 2>/dev/null || echo '?')"

    if [[ "$(git -C "$path" rev-parse --is-shallow-repository 2>/dev/null)" == "true" ]]; then
        echo "[git] ${label}: shallow clone -> unshallowing"
        git -C "$path" fetch --unshallow --tags --force --prune 2>/dev/null \
            || git -C "$path" fetch --depth=2147483647 --tags --force --prune 2>/dev/null \
            || echo "[git] ${label}: unshallow failed, continuing"
    fi

    # --force: a moved upstream tag otherwise fails the whole fetch.
    if ! git -C "$path" fetch --all --tags --force --prune; then
        echo "[git] ${label}: fetch FAILED (remote: $(git -C "$path" remote get-url origin 2>/dev/null || echo '?'))"
        return 1
    fi

    # A dirty tree blocks both checkout and merge.
    if [[ -n "$(git -C "$path" status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
        if [[ "${GIT_FORCE_RESET:-0}" == "1" ]]; then
            echo "[git] ${label}: dirty tree -> discarding local edits (GIT_FORCE_RESET=1)"
            git -C "$path" reset --hard HEAD >/dev/null 2>&1
        else
            echo "[git] ${label}: dirty tree (local edits) -- NOT updating. GIT_FORCE_RESET=1 to discard."
            return 1
        fi
    fi

    # --- resolve the target ---
    if [[ -n "$pin" ]]; then
        target="$pin"; mode="pin"
    elif [[ "$mode" == "release" ]]; then
        target="$(git -C "$path" tag -l | grep -E '^v?[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -1)"
        if [[ -z "$target" ]]; then
            echo "[git] ${label}: no release tags -> tracking default branch instead"
            mode="branch"
        fi
    fi

    # --- pinned / release: detached checkout of a ref ---
    if [[ "$mode" == "pin" || "$mode" == "release" ]]; then
        if ! git -C "$path" checkout --quiet --detach "$target" 2>/dev/null; then
            echo "[git] ${label}: ref not found: ${target} -- leaving HEAD as is"
            return 1
        fi
        after="$(git -C "$path" rev-parse --short HEAD 2>/dev/null || echo '?')"
        if [[ "$before" == "$after" ]]; then
            echo "[git] ${label}: already at ${target} (${after})"
            return 2
        fi
        echo "[git] ${label}: ${before} -> ${after} (${mode}: ${target})"
        return 0
    fi

    # --- branch: get onto the default branch and fast-forward ---
    branch="$(git -C "$path" symbolic-ref --quiet --short HEAD 2>/dev/null || true)"
    if [[ -z "$branch" ]] || ! git -C "$path" show-ref --verify --quiet "refs/remotes/origin/${branch}"; then
        def="$(git_default_branch "$path")"
        [[ -n "$def" ]] || { echo "[git] ${label}: cannot resolve default branch"; return 1; }
        echo "[git] ${label}: ${branch:-detached HEAD} -> checking out ${def}"
        git -C "$path" checkout -B "$def" "origin/${def}" >/dev/null 2>&1 \
            || { echo "[git] ${label}: checkout ${def} FAILED"; return 1; }
        branch="$def"
    fi

    if ! git -C "$path" merge --ff-only "origin/${branch}" >/dev/null 2>&1; then
        if [[ "${GIT_FORCE_RESET:-0}" == "1" ]]; then
            echo "[git] ${label}: fast-forward blocked -> hard reset to origin/${branch}"
            git -C "$path" reset --hard "origin/${branch}" >/dev/null 2>&1 || return 1
        else
            echo "[git] ${label}: fast-forward blocked (local commits). GIT_FORCE_RESET=1 to discard."
            return 1
        fi
    fi

    after="$(git -C "$path" rev-parse --short HEAD 2>/dev/null || echo '?')"
    if [[ "$before" == "$after" ]]; then
        echo "[git] ${label}: already current (${branch} @ ${after})"
        return 2
    fi
    echo "[git] ${label}: ${before} -> ${after} (${branch})"
    return 0
}

# ---------------------------------------------------------------------------
# ComfyUI core update. Native PDD head-bank loading needs >= 0.35.0.
# ---------------------------------------------------------------------------
comfy_version() {
    local v=""
    [[ -f "${COMFY}/comfyui_version.py" ]] && \
        v="$(grep -oE '[0-9]+\.[0-9]+\.[0-9]+' "${COMFY}/comfyui_version.py" | head -1)"
    [[ -z "$v" && -d "${COMFY}/.git" ]] && \
        v="$(git -C "$COMFY" describe --tags --abbrev=0 2>/dev/null | tr -d 'v')"
    printf '%s' "$v"
}

# Enforce every exact comfy* pin in core requirements.txt (frontend, workflow
# templates, embedded docs, comfy-kitchen, aimdo, ...). Discovered from the
# file rather than hardcoded, so pins added in future releases are covered.
# Frontend/backend skew produces phantom link errors and stale templates.
sync_comfy_pins() {
    local req="${COMFY}/requirements.txt" spec pkg want have n=0
    [[ -f "$req" ]] || { echo "[deps] no core requirements.txt"; return 0; }
    while IFS= read -r spec; do
        [[ -n "$spec" ]] || continue
        pkg="${spec%%==*}"; want="${spec##*==}"; n=$((n+1))
        have="$("$PY" -c "import importlib.metadata as m; print(m.version('${pkg}'))" 2>/dev/null || echo "")"
        if [[ "$have" == "$want" ]]; then
            echo "[deps] ${pkg}: ${have} OK"
        else
            echo "[deps] ${pkg}: ${have:-<absent>} -> ${want}"
            pip_install --no-cache-dir -c "$CONSTRAINTS" "$spec" \
                || pip_install --no-cache-dir "$spec" \
                || echo "[deps] WARNING: failed to sync ${spec}"
        fi
    done < <(grep -iE '^[[:space:]]*comfy[a-z0-9_.-]*[[:space:]]*==' "$req" | sed -e 's/#.*$//' -e 's/;.*$//' | tr -d ' \t\r')
    (( n == 0 )) && echo "[deps] no exact comfy* pins found in requirements.txt"
}

echo "=================== COMFYUI UPDATE ==================="
if [[ -d "${COMFY}/.git" ]]; then
    _head="$(git -C "$COMFY" rev-parse --short HEAD 2>/dev/null)"
    _br="$(git -C "$COMFY" symbolic-ref --short -q HEAD 2>/dev/null || echo '(detached)')"
    _tag="$(git -C "$COMFY" describe --tags --abbrev=0 2>/dev/null)"
    echo "[comfy] git: ${_head} on ${_br}; nearest tag ${_tag:-none}; remote $(git -C "$COMFY" remote get-url origin 2>/dev/null || echo '?')"
else
    echo "[comfy] !!! ${COMFY} is not a git checkout -- core cannot be updated by this script"
fi

echo "[comfy] before: $(comfy_version)"
if [[ "$COMFY_UPDATE" == "1" ]]; then
    _mode="release"; [[ "$COMFY_TRACK" == "master" || "$COMFY_TRACK" == "branch" ]] && _mode="branch"
    git_sync "$COMFY" "ComfyUI" "$_mode" "${COMFY_PIN:-}"; rc=$?
    if (( rc == 0 )); then
        CHANGED_ANY=1
        echo "[comfy] source moved"
    elif (( rc == 2 )); then
        echo "[comfy] source unchanged"
    else
        echo "[comfy] !!! update did not complete -- see the [git] lines above"
    fi
    # Reinstall core requirements when HEAD moved, the file changed since the
    # last SUCCESSFUL install, or forced. Independent of rc so a failed pip on
    # an earlier boot is retried.
    if (( rc == 0 )) || [[ "$FORCE_DEPS" == "1" ]] || reqs_changed "$COMFY" "${COMFY}/requirements.txt"; then
        echo "[comfy] reinstalling core requirements (torch pinned)"
        pip_reqs "${COMFY}/requirements.txt" "ComfyUI" && reqs_mark "$COMFY" "${COMFY}/requirements.txt"
    else
        echo "[comfy] core requirements unchanged"
    fi
    sync_comfy_pins
else
    echo "[comfy] COMFY_UPDATE=0 -> skipping"
fi

CV="$(comfy_version)"
MIN_CV="0.35.0"
echo "[comfy] after: ${CV:-<undetectable>}"
if [[ -z "$CV" ]]; then
    echo "[comfy] version undetectable -- verify >= ${MIN_CV} manually"
elif [[ "$(printf '%s\n%s\n' "$MIN_CV" "$CV" | sort -V | head -1)" == "$MIN_CV" ]]; then
    echo "[comfy] OK -- native H3 reference nodes and core PDD head-bank loading present"
else
    echo "[comfy] !!! ${CV} is BELOW ${MIN_CV}. Core cannot read the PDD head bank: the"
    echo "[comfy] !!! Acc-8Step file will load with dropped keys and the distill is lost."
    echo "[comfy] !!! Read the [git] lines, or use ACCEL_PDD_NODEPACK=1 as a stopgap."
fi

# ---------------------------------------------------------------------------
# Custom nodes.  Entry: <git-url>[|<dir-name>][@<pin>]
# All track their default branch on every boot unless pinned.
# The reference node, sigma shift, PDD loading and SeedVR2 are all core.
# ---------------------------------------------------------------------------
NODES=(
    "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite"      # VHS_LoadVideo for ref_video_N
    "https://github.com/kijai/ComfyUI-KJNodes"
    "https://github.com/o-l-l-i/ComfyUI-Olm-DragCrop"              # reference framing
    "https://github.com/huchukato/ComfyUI-RIFE-TensorRT-Auto"
)
[[ "$WANT_CONTEXT_LOOP"  == "1" ]] && NODES+=( "https://github.com/ethanfel/ComfyUI-MiniMaxH3-Contex-Loop" )
[[ "$ACCEL_PDD_NODEPACK" == "1" ]] && NODES+=( "https://github.com/Jalen-Brunson/ComfyUI-MiniMax-H3-PDD-Acc" )
# Latent continuation guide. Depends on core's minimax_keyframes format; the
# node self-checks at startup and refuses to register if core changed it.
LG_NAME="H3-Context-Guide-Latent"
[[ "$WANT_LATENT_GUIDE"  == "1" ]] && NODES+=( "https://github.com/IsAwall/${LG_NAME}" )

node_dir_name() {
    local spec="$1" url
    [[ "$spec" == *"@"* && "$spec" != *"@"*"/"* ]] && spec="${spec%@*}"
    url="${spec%%|*}"
    if [[ "$spec" == *"|"* ]]; then printf '%s' "${spec##*|}"; else basename "$url" .git; fi
}

install_node() {
    local spec="$1" url name path pin rc fresh=0
    if [[ "$spec" == *"@"* && "$spec" != *"@"*"/"* ]]; then
        pin="${spec##*@}"; spec="${spec%@*}"
    else
        pin=""
    fi
    url="${spec%%|*}"
    name="$(node_dir_name "$spec")"
    path="${NODES_DIR}/${name}"

    if [[ -d "$path" ]]; then
        if [[ "$NODE_UPDATE" == "1" ]]; then
            git_sync "$path" "$name" branch "$pin"; rc=$?
            (( rc == 0 )) && CHANGED_ANY=1
        else
            echo "[node] $name present (NODE_UPDATE=0)"
        fi
    else
        echo "[node] cloning $name"
        git clone --recursive "$url" "$path" || { echo "[node] CLONE FAILED: $name"; return 0; }
        [[ -n "$pin" ]] && git -C "$path" checkout --quiet "$pin" 2>/dev/null
        fresh=1; CHANGED_ANY=1
    fi

    local req="${path}/requirements.txt"
    if [[ -f "$req" ]]; then
        if (( fresh )) || [[ "$FORCE_DEPS" == "1" ]] || reqs_changed "$path" "$req"; then
            pip_reqs "$req" "$name" && reqs_mark "$path" "$req"
        else
            echo "[node] $name: requirements unchanged"
        fi
    fi
    if [[ -f "${path}/install.py" ]] && { (( fresh )) || [[ "$FORCE_DEPS" == "1" ]]; }; then
        ( cd "$path" && "$PY" install.py ) || echo "[node] install.py FAILED: $name"
    fi
}

echo "=================== CUSTOM NODES ==================="
mkdir -p "$NODES_DIR"
for n in "${NODES[@]}"; do install_node "$n"; done

# Latent Add Guide pre-flight: the node's own self-check, run against core the
# way the node runs it at startup. FAIL = the node will not register.
if [[ "$WANT_LATENT_GUIDE" == "1" && -f "${NODES_DIR}/${LG_NAME}/__init__.py" ]]; then
    echo "=================== LATENT GUIDE PRE-FLIGHT ==================="
    out="$(cd "$COMFY" && LG_INIT="${NODES_DIR}/${LG_NAME}/__init__.py" timeout 300 "$PY" - 2>&1 <<'PYEOF'
import importlib.util, os, sys
sys.path.insert(0, os.getcwd())
try:
    import comfy.model_base, comfy.ldm.minimax.model  # noqa: F401  (environment, not the contract)
    spec = importlib.util.spec_from_file_location("h3_latent_guide", os.environ["LG_INIT"])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
except Exception as e:
    print("LG_SKIP: %s: %s" % (type(e).__name__, e)); sys.exit(0)
try:
    problem = m._self_check()
except Exception as e:
    problem = "%s: %s" % (type(e).__name__, e)
print("LG_FAIL: %s" % problem if problem else "LG_PASS")
PYEOF
)"
    if grep -q '^LG_PASS' <<< "$out"; then
        echo "[lg] self-check: PASS -- guides land where the node puts them"
    elif grep -q '^LG_FAIL' <<< "$out"; then
        echo "[lg] !!! self-check: FAIL -- the node will NOT register on this core:"
        grep '^LG_FAIL' <<< "$out" | sed 's/^LG_FAIL: /[lg] !!!   /'
        echo "[lg] !!! COMFY_PIN to the last good core, or update the node."
    else
        echo "[lg] self-check could not run outside ComfyUI (the node still checks at startup):"
        { grep '^LG_SKIP' <<< "$out" || tail -3 <<< "$out"; } | sed 's/^LG_SKIP: //; s/^/[lg]   /'
    fi
fi

# Packs switched off here but left on disk still load at startup. Say so;
# never delete them (a shared TI2V volume may rely on them).
if [[ "$ACCEL_PDD_NODEPACK" != "1" && -d "${NODES_DIR}/ComfyUI-MiniMax-H3-PDD-Acc" ]]; then
    echo "[node] NOTE: ComfyUI-MiniMax-H3-PDD-Acc is installed but ACCEL_PDD_NODEPACK=0."
    echo "[node]       It still loads and object-patches final_layer. Remove it for core-only PDD."
fi
for _n in ComfyUI-MiniMaxH3-Contex-Loop ComfyUI-MiniMax-H3-Turbo; do
    [[ -d "${NODES_DIR}/${_n}" ]] || continue
    [[ "$_n" == "ComfyUI-MiniMaxH3-Contex-Loop" && "$WANT_CONTEXT_LOOP" == "1" ]] && continue
    echo "[node] NOTE: ${_n} is on disk (from another build) and still loads; not updated by this script."
done

# Legacy third-party SeedVR2 pack (superseded by core nodes).
LEGACY_NODE="${NODES_DIR}/seedvr2_videoupscaler"
LEGACY_MODELS="${COMFY}/models/SEEDVR2"
if [[ -d "$LEGACY_NODE" || -d "$LEGACY_MODELS" ]]; then
    echo "=================== LEGACY SEEDVR2 ==================="
    if [[ "${PURGE_LEGACY_SEEDVR2:-0}" == "1" ]]; then
        [[ -d "$LEGACY_NODE"   ]] && { echo "[legacy] removing ${LEGACY_NODE}";   rm -rf "$LEGACY_NODE"; }
        [[ -d "$LEGACY_MODELS" ]] && { echo "[legacy] removing ${LEGACY_MODELS}"; rm -rf "$LEGACY_MODELS"; }
    else
        echo "[legacy] old SeedVR2 pack/weights present. PURGE_LEGACY_SEEDVR2=1 to delete."
    fi
fi

echo "[provisioning] reconciling cuda-python to the CUDA-12 line"
pip_install "cuda-python<13"

# SageAttention: approximate attention, ~2x throughput. Drafts only.
# Launch with --use-sage-attention (no KJNodes patch node needed).
if [[ "${INSTALL_SAGE:-0}" == "1" ]]; then
    echo "=================== SAGEATTENTION ==================="
    if "$PY" -c "import sageattention" 2>/dev/null; then
        echo "[sage] already installed"
    else
        pip_install --no-cache-dir sageattention \
            || echo "[sage] FAILED -- get a wheel from github.com/woct0rdho/SageAttention/releases"
    fi
fi

echo "=================== TORCH VERIFY ==================="
verify_torch

# ===========================================================================
# DOWNLOADS -- HF via hf_xet (aria2 fallback), Civitai via aria2
# ===========================================================================
"$PY" -c "import huggingface_hub" 2>/dev/null || pip_install huggingface_hub
# Always refresh hf_xet: the image's copy is otherwise frozen at whatever it
# shipped with, including releases with known download stalls. Major version
# held so it stays compatible with the installed huggingface_hub.
pip_install -U --no-cache-dir "hf_xet<2" || echo "[provisioning] WARNING: hf_xet upgrade failed"
"$PY" - <<'PYEOF'
import importlib.metadata as m
for p in ("huggingface_hub", "hf_xet"):
    try:    print("[hf] %s %s" % (p, m.version(p)))
    except Exception: print("[hf] %s absent" % p)
PYEOF
# HF_DL_BACKEND=auto (default) | xet | aria2
#   auto  = xet under a watchdog; falls back to aria2 if xet fails, stalls for
#           HF_STALL_SECS (120) without passing its previous best, discards data
#           HF_MAX_SHRINKS (2) times, or nets < HF_MIN_MIBS (100) after HF_GRACE_SECS (180)
#   xet   = xet only, never falls back       aria2 = skip xet entirely
HF_DL_BACKEND="${HF_DL_BACKEND:-auto}"
echo "[hf] download backend: ${HF_DL_BACKEND}"

export HF_HOME="${WORKSPACE:-/workspace}/.cache/huggingface"
export HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p "$HF_HOME"
mem_gb="$(free -g 2>/dev/null | awk '/^Mem:/{print $2}')"
case "${XET_HIGH_PERF:-auto}" in
    1) export HF_XET_HIGH_PERFORMANCE=1 ;;
    0) unset HF_XET_HIGH_PERFORMANCE ;;
    *) [[ -n "$mem_gb" ]] && (( mem_gb >= 64 )) && export HF_XET_HIGH_PERFORMANCE=1 ;;
esac
echo "[hf] xet high-performance mode: ${HF_XET_HIGH_PERFORMANCE:-off}"

CURL_AUTH=(); ARIA_AUTH=()
[[ -n "${HF_TOKEN:-}" ]] && { CURL_AUTH=(-H "Authorization: Bearer ${HF_TOKEN}")
                              ARIA_AUTH=("--header=Authorization: Bearer ${HF_TOKEN}")
                              echo "[provisioning] HF_TOKEN detected"; }

map_url() {
    local u="$1"
    [[ -n "${HF_ENDPOINT:-}" ]] && u="${u/https:\/\/huggingface.co/${HF_ENDPOINT%/}}"
    printf '%s' "$u"
}
hf_resolve_url() { map_url "https://huggingface.co/${1}/resolve/main/${2}"; }

# remote_size <url> -> sets SIZE (bytes, or empty if unknown).
# Called directly, NOT inside $(...): a command substitution is a subshell,
# so a cache filled there is discarded. One HEAD request per URL per boot.
declare -A _SIZE_CACHE
SIZE=""
remote_size() {
    local url; url="$(map_url "$1")"
    if [[ -n "${_SIZE_CACHE[$url]+x}" ]]; then SIZE="${_SIZE_CACHE[$url]}"; return 0; fi
    local headers val=""
    headers="$(curl -sIL --connect-timeout 15 --max-time 60 "${CURL_AUTH[@]}" "$url" 2>/dev/null)" || headers=""
    val="$(printf '%s' "$headers" | tr -d '\r' | awk -F': ' 'tolower($1)=="x-linked-size"{v=$2} END{if(v!="")print v}')"
    [[ -z "$val" ]] && val="$(printf '%s' "$headers" | tr -d '\r' | awk -F': ' 'tolower($1)=="content-length"{v=$2} END{if(v!="")print v}')"
    val="${val//[^0-9]/}"
    _SIZE_CACHE[$url]="$val"
    SIZE="$val"
}

HF_GET="/tmp/hf_get.py"
cat > "$HF_GET" <<'PYEOF'
import sys, os, shutil, traceback
try:
    from huggingface_hub import hf_hub_download
except Exception as e:
    sys.stderr.write("huggingface_hub import failed: %s\n" % e); sys.exit(3)

def main():
    if len(sys.argv) < 4:
        sys.stderr.write("usage: hf_get.py <repo_id> <repo_path> <dest_file>\n"); return 2
    repo, path, dest = sys.argv[1], sys.argv[2], sys.argv[3]
    token = os.environ.get("HF_TOKEN") or None
    dest_dir = os.path.dirname(dest) or "."
    stage = os.path.join(dest_dir, ".hf_stage")
    os.makedirs(stage, exist_ok=True)
    os.makedirs(dest_dir, exist_ok=True)
    # Writes flat to dest: no repo subdirectory prefix leaks into the
    # loader dropdowns (the `loras/loras/...` duplicate problem).
    got = hf_hub_download(repo_id=repo, filename=path, local_dir=stage, token=token)
    shutil.move(got, dest)
    print(dest)
    return 0

try:
    sys.exit(main())
except Exception:
    traceback.print_exc(); sys.exit(1)
PYEOF

# Bytes allocated under a dir (blocks, not apparent size: sparse files can't fake it).
dir_bytes() { local n; n="$(du -sB1 "$1" 2>/dev/null | awk '{print $1}')"; printf '%s' "${n:-0}"; }
hsize()     { numfmt --to=iec "$1" 2>/dev/null || printf '%s' "$1"; }

# dl_aria2 <dir> <name> <url>
dl_aria2() {
    aria2c -x 16 -s 16 -k 10M --file-allocation=none --summary-interval=30 \
           --continue=true --auto-file-renaming=false --allow-overwrite=true \
           --max-tries=5 --retry-wait=5 --connect-timeout=30 --timeout=600 \
           "${ARIA_AUTH[@]}" -d "$1" -o "$2" "$3"
}

# dl_xet <dir> <name> <repo> <rpath> <dest> <want>
# Runs hf_hub_download under a watchdog. Returns 0 ok, 1 failed, 3 aborted (slow/stalled).
dl_xet() {
    local dir="$1" name="$2" repo="$3" rpath="$4" dest="$5" want="$6"
    local stage="${dir}/.hf_stage" flag="/tmp/xet_abort.$$"
    local step="${HF_PROGRESS_SECS:-30}" stall_max="${HF_STALL_SECS:-120}"
    local grace="${HF_GRACE_SECS:-180}" min_mibs="${HF_MIN_MIBS:-100}"
    local max_shrinks="${HF_MAX_SHRINKS:-2}"
    local base pid mon rc
    rm -f "$flag"; mkdir -p "$stage"
    base="$(dir_bytes "$stage")"

    HF_HUB_DISABLE_PROGRESS_BARS=1 "$PY" "$HF_GET" "$repo" "$rpath" "$dest" & pid=$!

    # Watchdog. Progress is measured against the HIGH-WATER MARK (most bytes
    # ever seen), not the last sample: when xet throws data away and
    # re-downloads it, the regrowth up to the old mark does not count as
    # progress, so bursty refetch loops can't keep resetting the stall timer.
    (
        local prev="$base" hw="$base" now rate eta t=0 since_hw=0 avg shrinks=0
        while kill -0 "$pid" 2>/dev/null; do
            sleep "$step"; t=$(( t + step ))
            kill -0 "$pid" 2>/dev/null || break
            now="$(dir_bytes "$stage")"
            if (( now < prev )); then
                shrinks=$(( shrinks + 1 ))
                echo "[progress] ${name}  stage SHRANK $(hsize "$prev") -> $(hsize "$now") (#${shrinks}: data discarded)"
            fi
            rate=$(( now > prev ? (now - prev) / step / 1048576 : 0 ))
            if (( now > hw )); then hw="$now"; since_hw=0; else since_hw=$(( since_hw + step )); fi
            avg=$(( (hw - base) / t / 1048576 ))
            eta="?"
            [[ -n "$want" ]] && (( avg > 0 && want > hw )) && eta="$(( (want - hw) / (avg * 1048576) / 60 ))m"
            echo "[progress] ${name}  $(hsize "$now") (best $(hsize "$hw")) / $( [[ -n "$want" ]] && hsize "$want" || echo '?')  now ~${rate} MiB/s  net avg ~${avg} MiB/s  eta ${eta}"
            prev="$now"
            if [[ "$HF_DL_BACKEND" == "auto" ]]; then
                if (( shrinks >= max_shrinks )); then
                    echo "${shrinks} shrinks -- xet is discarding and refetching data" > "$flag"
                elif (( since_hw >= stall_max )); then
                    echo "no new data for ${since_hw}s" > "$flag"
                elif (( t >= grace && avg < min_mibs )); then
                    echo "net avg ${avg} MiB/s < ${min_mibs} after ${t}s" > "$flag"
                fi
                if [[ -f "$flag" ]]; then
                    echo "[progress] ${name}  xet unhealthy ($(cat "$flag")) -> aborting, switching to aria2"
                    kill "$pid" 2>/dev/null; sleep 3; kill -9 "$pid" 2>/dev/null
                    break
                fi
            fi
        done
    ) & mon=$!

    wait "$pid"; rc=$?
    kill "$mon" 2>/dev/null; wait "$mon" 2>/dev/null
    if [[ -f "$flag" ]]; then rm -f "$flag"; return 3; fi
    (( rc == 0 )) && return 0 || return 1
}

# dl_hf <dest_dir> <dest_filename> <repo_id> <repo_path>
dl_hf() {
    local dir="$1" name="$2" repo="$3" rpath="$4"
    local dest="${dir}/${name}"
    local check_url; check_url="$(hf_resolve_url "$repo" "$rpath")"
    mkdir -p "$dir"

    local want have=0
    remote_size "$check_url"; want="$SIZE"
    [[ -f "$dest" ]] && have="$(stat -c%s "$dest" 2>/dev/null || echo 0)"
    if [[ -f "$dest" && ! -f "${dest}.aria2" ]]; then
        if [[ -n "$want" ]] && (( have == want )); then
            echo "[model] $name complete, skipping"; return 0
        elif [[ -n "$want" ]]; then
            echo "[model] $name size mismatch (${have} != ${want}) -> re-fetching"
            rm -f "$dest"
        else
            echo "[model] $name present, size unverifiable, assuming complete"; return 0
        fi
    fi

    local t0=$SECONDS ok=0 used="$HF_DL_BACKEND" rc
    if [[ "$HF_DL_BACKEND" == "aria2" || -f "${dest}.aria2" ]]; then
        # forced aria2, or an aria2 partial from an earlier boot -> resume it
        used="aria2"
        echo "[model] downloading $name (${repo}) via aria2"
        dl_aria2 "$dir" "$name" "$check_url" && ok=1
    else
        echo "[model] downloading $name (${repo}) via xet (backend=${HF_DL_BACKEND})"
        dl_xet "$dir" "$name" "$repo" "$rpath" "$dest" "$want"; rc=$?
        if (( rc == 0 )); then
            ok=1; used="xet"
        elif [[ "$HF_DL_BACKEND" == "auto" ]]; then
            (( rc == 3 )) || echo "[model] $name: xet FAILED -> falling back"
            echo "[model] $name: switching to aria2 (discarding xet partial)"
            rm -rf "${dir}/.hf_stage"; rm -f "$dest"
            used="xet->aria2"
            dl_aria2 "$dir" "$name" "$check_url" && ok=1
        fi
    fi

    if (( ok )); then
        have=0; [[ -f "$dest" ]] && have="$(stat -c%s "$dest" 2>/dev/null || echo 0)"
        local secs=$(( SECONDS - t0 )); (( secs > 0 )) || secs=1
        if [[ -n "$want" ]] && (( have != want )); then
            echo "[model] WARNING: $name size ${have} != expected ${want} (stage kept for resume)"
        else
            echo "[model] $name OK (${have} bytes, ${secs}s, ~$(( have / secs / 1048576 )) MiB/s, ${used})"
            # Verified: clear the scratch dir (empty subdirs + hf metadata).
            rm -rf "${dir}/.hf_stage"
        fi
    else
        echo "[model] DOWNLOAD FAILED: $name via ${used} (retries next boot)"
    fi
}

CIVITAI_RESERVE_GB="${CIVITAI_RESERVE_GB:-20}"

# dl_civitai <dest_dir> <dest_filename> <full_url>
dl_civitai() {
    local dir="$1" name="$2" url="$3"
    local dest="${dir}/${name}"
    mkdir -p "$dir"

    if [[ -f "$dest" && ! -f "${dest}.aria2" ]]; then
        echo "[civitai] $name present, skipping"; return 0
    fi
    [[ -n "${CIVITAI_TOKEN:-}" ]] || { echo "[civitai] SKIP $name -- CIVITAI_TOKEN unset"; return 0; }

    local common=(-x 16 -s 16 -k 1M --file-allocation=none --summary-interval=15
                  --continue=true --auto-file-renaming=false --allow-overwrite=true
                  --max-tries=5 --retry-wait=5 --connect-timeout=30 --timeout=600
                  --max-file-not-found=2)

    echo "[civitai] downloading $name"
    if ! aria2c "${common[@]}" --header="Authorization: Bearer ${CIVITAI_TOKEN}" -d "$dir" -o "$name" "$url"; then
        echo "[civitai] header auth failed -> retrying with query-string token (lands in provisioning.log; rotate if shared)"
        local sep="?"; [[ "$url" == *\?* ]] && sep="&"
        aria2c "${common[@]}" -d "$dir" -o "$name" "${url}${sep}token=${CIVITAI_TOKEN}" \
            || { echo "[civitai] DOWNLOAD FAILED: $name"; return 0; }
    fi

    local sz; sz="$(stat -c%s "$dest" 2>/dev/null || echo 0)"
    if (( sz < 1048576 )); then
        echo "[civitai] WARNING: $name is ${sz} bytes -- an error page, not a model. Removing."
        rm -f "$dest"; return 0
    fi
    echo "[civitai] $name OK (${sz} bytes)"
}

# ---------------------------------------------------------------------------
# Manifest  (default ~126 GB)
# ---------------------------------------------------------------------------
DIFF="${COMFY}/models/diffusion_models"
LORA="${COMFY}/models/loras"
TE="${COMFY}/models/text_encoders"
VAE="${COMFY}/models/vae"
PDD_DIR="${COMFY}/models/pdd_acc"

# --- variant resolution -----------------------------------------------------
case "$DIFF_VARIANT" in
    bf16|int8_convrot|pruned_bf16|pruned_int8_convrot|pruned_fp8_scaled|pruned_w6a8) ;;
    *) echo "[provisioning] !!! unknown DIFF_VARIANT='${DIFF_VARIANT}' -> using bf16"; DIFF_VARIANT="bf16" ;;
esac
case "$TE_VARIANT" in
    bf16|int8_convrot|nvfp4_awq) ;;
    *) echo "[provisioning] !!! unknown TE_VARIANT='${TE_VARIANT}' -> using bf16"; TE_VARIANT="bf16" ;;
esac
case "$ACCEL_FUSION" in
    0|lite|full) ;;
    1) ACCEL_FUSION="lite" ;;
    *) echo "[provisioning] !!! unknown ACCEL_FUSION='${ACCEL_FUSION}' -> off"; ACCEL_FUSION="0" ;;
esac
case "$FUSION_STEPS" in
    8|4|both) ;;
    *) echo "[provisioning] !!! unknown FUSION_STEPS='${FUSION_STEPS}' -> 8"; FUSION_STEPS="8" ;;
esac
DIFF_FILE="minimax_h3_ref2va_${DIFF_VARIANT}.safetensors"
TE_FILE="qwen3vl_32b_minimax_h3_${TE_VARIANT}.safetensors"
# Pruned DiTs replace the dense adaLN with a shared curve table; the dense PDD
# file cannot patch it. Kijai ships a rebased file for the pruned trunk.
if [[ "$DIFF_VARIANT" == pruned_* ]]; then
    PDD_FILE="MiniMax-H3-Ref2VA-Acc-8Step_pruned_comfy.safetensors"
else
    PDD_FILE="MiniMax-H3-Ref2VA-Acc-8Step_comfy.safetensors"
fi
LX_REPO="lightx2v/Minimax-h3-Turbo"
LX_DEFAULT="minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"
FUSION_REPO="lightx2v/Minimax-H3-Turbo-Fusion"

# --- Civitai:  "dest_dir|dest_filename|full_url"  (empty by default) ---
# Only ref2va-trained LoRAs belong here. fl2va LoRAs load without error but
# mismatch ~112 adaLN keys on this trunk.
CIVITAI_FILES=(
)

# --- Hugging Face:  "hf|dest_dir|dest_filename|repo_id|repo_path" ---
MODELS=(
    # Diffusion model -- ref2va. bf16 66.3 GB; int8_convrot 34.0; pruned_bf16
    # 40.2; pruned_int8_convrot / pruned_fp8_scaled 21.0; pruned_w6a8 16.0.
    "hf|$DIFF|${DIFF_FILE}|Comfy-Org/MiniMax-H3|diffusion_models/${DIFF_FILE}"

    # Text encoder -- shared with fl2va. bf16 51.5 GB; int8_convrot 27.1;
    # nvfp4_awq 15.7.
    "hf|$TE|${TE_FILE}|Comfy-Org/MiniMax-H3|text_encoders/${TE_FILE}"

    # VAEs -- both required, even for silent output. Reference VIDEOS carry
    # audio into the conditioning, so the audio path matters more here.
    "hf|$VAE|minimax_h3_video_vae_fp16.safetensors|Comfy-Org/MiniMax-H3|vae/minimax_h3_video_vae_fp16.safetensors"
    "hf|$VAE|minimax_h3_audio_vae_fp32.safetensors|Comfy-Org/MiniMax-H3|vae/minimax_h3_audio_vae_fp32.safetensors"
)

# lightx2v ref2v turbo (1.96 GB each) -- ref2va-trained, comfyui-key files.
# 8-step v1.1 768p is the default draft tier.
if [[ "$ACCEL_LIGHTX2V" == "1" ]]; then
MODELS+=(
    "hf|$LORA|${LX_DEFAULT}|${LX_REPO}|${LX_DEFAULT}"
)
fi
# Older ref2v files, for A/B only.
if [[ "$ACCEL_LIGHTX2V_AB" == "1" ]]; then
MODELS+=(
    "hf|$LORA|minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors|${LX_REPO}|minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
    "hf|$LORA|minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors|${LX_REPO}|minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
    "hf|$LORA|minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors|${LX_REPO}|minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
)
fi

# Turbo Fusion (ref2v): lightx2v distill 1.0 + Pika Ref2VA Flex 0.4 + Larry
# Turbo v4 0.4 merged into one LoRA. Lite r32 0.81 GB / Full 5.21 GB (comfyui).
# No published quality comparison against the plain lightx2v file -- A/B axis.
if [[ "$ACCEL_FUSION" != "0" ]]; then
    _fsuffix="_comfyui"; [[ "$ACCEL_FUSION" == "lite" ]] && _fsuffix="_lite_r32_comfyui"
    _fsteps=( "$FUSION_STEPS" ); [[ "$FUSION_STEPS" == "both" ]] && _fsteps=( 8 4 )
    for _s in "${_fsteps[@]}"; do
        _ff="minimax_h3_ref2v_turbo_fusion_${_s}step_v1.0${_fsuffix}.safetensors"
        MODELS+=( "hf|$LORA|${_ff}|${FUSION_REPO}|${_ff}" )
    done
fi

# PDD Acc-8Step (1.72 GB) -- Alibaba PAI, converted by Kijai to the layout core
# >= 0.35.0 reads: trunk LoRA + 32-head bank as a reshape patch. Stock
# LoraLoaderModelOnly at strength 1.0. Goes in loras/, not pdd_acc/.
if [[ "$ACCEL_PDD" == "1" ]]; then
MODELS+=(
    "hf|$LORA|${PDD_FILE}|Kijai/MiniMax-H3-experimental|loras/${PDD_FILE}"
)
fi

# Optional custom-pack path: original Alibaba file (1.4 GB) into pdd_acc/,
# loaded by MiniMaxH3PDDAccApply. Only for A/B against the core path.
if [[ "$ACCEL_PDD_NODEPACK" == "1" ]]; then
MODELS+=(
    "hf|$PDD_DIR|MiniMax-H3-Ref2VA-Acc-8Step.safetensors|alibaba-pai/MiniMax-H3-Acc-LoRAs|MiniMax-H3-Ref2VA-Acc-8Step.safetensors"
)
fi

# SeedVR2 restore weights (~15 GB) -- native Comfy-Org conversions. 7B fp16,
# not sharp: you want texture re-synthesised, not sharpened.
if [[ "$WANT_SEEDVR2" == "1" ]]; then
MODELS+=(
    "hf|$DIFF|seedvr2_7b_fp16.safetensors|Comfy-Org/SeedVR2|diffusion_models/seedvr2_7b_fp16.safetensors"
    "hf|$VAE|seedvr2_ema_vae_fp16.safetensors|Comfy-Org/SeedVR2|vae/seedvr2_ema_vae_fp16.safetensors"
)
fi

# ---------------------------------------------------------------------------
# Manifest validation -- a malformed entry fails loudly here instead of
# silently downloading to the wrong place.
# ---------------------------------------------------------------------------
MANIFEST_OK=1
for entry in "${MODELS[@]}"; do
    nf="$(awk -F'|' '{print NF}' <<< "$entry")"
    if (( nf != 5 )); then echo "[manifest] !!! ${nf} fields (want 5): ${entry}"; MANIFEST_OK=0; fi
done
for entry in "${CIVITAI_FILES[@]}"; do
    nf="$(awk -F'|' '{print NF}' <<< "$entry")"
    if (( nf != 3 )); then echo "[manifest] !!! ${nf} fields (want 3): ${entry}"; MANIFEST_OK=0; fi
done
(( MANIFEST_OK )) && echo "[manifest] ${#MODELS[@]} HF + ${#CIVITAI_FILES[@]} Civitai entries OK"

# ---------------------------------------------------------------------------
# Disk pre-flight
# ---------------------------------------------------------------------------
preflight_disk() {
    local need=0 kind a b c d url dest have want entry
    for entry in "${MODELS[@]}"; do
        IFS='|' read -r kind a b c d <<< "$entry"
        [[ "$kind" == "hf" ]] || continue
        url="$(hf_resolve_url "$c" "$d")"; dest="${a}/${b}"
        have=0; [[ -f "$dest" ]] && have="$(stat -c%s "$dest" 2>/dev/null || echo 0)"
        remote_size "$url"; want="$SIZE"
        [[ -z "$want" ]] && { echo "[preflight] size unknown: ${b} (gated, renamed, or network)"; continue; }
        (( want > have )) && need=$(( need + want - have ))
    done

    local cdir cname curl_ pending=0
    for entry in "${CIVITAI_FILES[@]}"; do
        IFS='|' read -r cdir cname curl_ <<< "$entry"
        [[ -f "${cdir}/${cname}" && ! -f "${cdir}/${cname}.aria2" ]] || (( pending++ ))
    done
    (( pending > 0 )) && need=$(( need + pending * CIVITAI_RESERVE_GB * 1024*1024*1024 ))

    mkdir -p "$DIFF"
    local avail; avail="$(df -PB1 "$DIFF" | awk 'NR==2{print $4}')"
    local margin=$(( 15 * 1024*1024*1024 ))
    local h_need h_avail
    h_need="$(numfmt --to=iec "$need"  2>/dev/null || echo "${need} B")"
    h_avail="$(numfmt --to=iec "$avail" 2>/dev/null || echo "${avail} B")"
    echo "[provisioning] to fetch: ${h_need}   free: ${h_avail}"

    if (( need + margin > avail )); then
        echo "[provisioning] !!! INSUFFICIENT DISK: need ~${h_need} + 15 GiB headroom, have ${h_avail}"
        echo "[provisioning] !!! Give-backs: TE_VARIANT=int8_convrot (-24 GB), DIFF_VARIANT=int8_convrot (-32 GB),"
        echo "[provisioning] !!!            DIFF_VARIANT=pruned_int8_convrot (-45 GB), WANT_SEEDVR2=0 (-15 GB),"
        echo "[provisioning] !!!            PURGE_LEGACY_SEEDVR2=1, or delete the fl2va DiT if this volume is Ref2V-only"
        return 1
    fi
    return 0
}

# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------
[[ "$ACCEL_PDD_NODEPACK" == "1" ]] && mkdir -p "$PDD_DIR"   # the PDD pack expects it

if (( ${#CIVITAI_FILES[@]} > 0 )); then
    echo "=================== CIVITAI ==================="
    if [[ -z "${CIVITAI_TOKEN:-}" ]]; then
        echo "[civitai] CIVITAI_TOKEN unset -- skipping all civitai downloads"
    else
        for entry in "${CIVITAI_FILES[@]}"; do
            IFS='|' read -r cdir cname curl_ <<< "$entry"
            dl_civitai "$cdir" "$cname" "$curl_"
        done
    fi
fi

echo "=================== HUGGING FACE ==================="
if (( ! MANIFEST_OK )); then
    echo "[provisioning] HF model phase skipped (manifest errors above)"
elif preflight_disk; then
    for entry in "${MODELS[@]}"; do
        IFS='|' read -r kind a b c d <<< "$entry"
        case "$kind" in
            hf) dl_hf "$a" "$b" "$c" "$d" ;;
            *)  echo "[model] unknown manifest kind '$kind' in: $entry" ;;
        esac
    done
else
    echo "[provisioning] HF model phase skipped (disk)"
fi

# ---------------------------------------------------------------------------
# Layout check
# ---------------------------------------------------------------------------
echo "=================== LAYOUT CHECK ==================="
for entry in "${CIVITAI_FILES[@]}"; do
    IFS='|' read -r cdir cname curl_ <<< "$entry"
    if [[ -f "${cdir}/${cname}" ]]; then
        echo "[layout] OK      ${cdir#"${COMFY}"/}/${cname}  ($(numfmt --to=iec "$(stat -c%s "${cdir}/${cname}")" 2>/dev/null))"
    else
        echo "[layout] MISSING ${cdir#"${COMFY}"/}/${cname}"
    fi
done
for entry in "${MODELS[@]}"; do
    IFS='|' read -r kind a b c d <<< "$entry"
    [[ "$kind" == "hf" ]] || continue
    if [[ -f "${a}/${b}" ]]; then
        echo "[layout] OK      ${a#"${COMFY}"/}/${b}  ($(numfmt --to=iec "$(stat -c%s "${a}/${b}")" 2>/dev/null))"
    else
        echo "[layout] MISSING ${a#"${COMFY}"/}/${b}"
    fi
done
for n in "${NODES[@]}"; do
    nd="$(node_dir_name "$n")"
    if [[ -d "${NODES_DIR}/${nd}" ]]; then
        echo "[layout] OK      custom_nodes/${nd} @ $(git -C "${NODES_DIR}/${nd}" rev-parse --short HEAD 2>/dev/null || echo '?')"
    else
        echo "[layout] absent  custom_nodes/${nd}"
    fi
done
# Wrong-trunk LoRAs on a shared volume: visible in the dropdown, silently wrong.
shopt -s nullglob nocaseglob
_fl2v=( "$LORA"/*fl2v*.safetensors "$LORA"/*HardGravy*.safetensors )
shopt -u nullglob nocaseglob
if (( ${#_fl2v[@]} > 0 )); then
    echo "[layout] NOTE: fl2va-trained LoRAs in loras/ (do not use on ref2va):"
    printf '%s\n' "${_fl2v[@]}" | sort -u | sed "s|^${LORA}/|[layout]   |"
fi

# ===========================================================================
# FINALISE -- log discovery, health check, restart
# ===========================================================================
echo "=================== FINALISE ==================="

# Read the comfyui log path and launch command out of the supervisor block.
COMFY_LOG=""; COMFY_CMD=""
for d in /etc/supervisor/conf.d /etc/supervisor/supervisord/conf.d /etc/supervisord.d /etc/supervisor; do
    [[ -d "$d" ]] || continue
    for f in "$d"/*.conf "$d"/*.ini; do
        [[ -f "$f" ]] || continue
        grep -q '^\[program:comfyui\]' "$f" 2>/dev/null || continue
        [[ -z "$COMFY_LOG" ]] && COMFY_LOG="$(awk '/^\[program:comfyui\]/{p=1;next} /^\[/{p=0} p&&/^[[:space:]]*stdout_logfile[[:space:]]*=/{sub(/^[^=]*=[[:space:]]*/,"");print;exit}' "$f")"
        [[ -z "$COMFY_CMD" ]] && COMFY_CMD="$(awk '/^\[program:comfyui\]/{p=1;next} /^\[/{p=0} p&&/^[[:space:]]*command[[:space:]]*=/{sub(/^[^=]*=[[:space:]]*/,"");print;exit}' "$f")"
    done
done
if [[ -z "$COMFY_LOG" ]]; then
    for c in /var/log/portal/comfyui.log /var/log/supervisor/comfyui.log /var/log/comfyui.log; do
        [[ -f "$c" ]] && { COMFY_LOG="$c"; break; }
    done
fi
[[ -n "$COMFY_LOG" ]] && echo "[provisioning] comfyui log: ${COMFY_LOG}" \
                      || echo "[provisioning] comfyui log: not found (ls /var/log/portal /var/log/supervisor)"

# Sample the pid twice: supervisor says RUNNING after 5 s even in a crash-loop.
comfy_pid() { supervisorctl status comfyui 2>/dev/null | grep -oE 'pid [0-9]+' | awk '{print $2}'; }
COMFY_STATE="unknown"
if command -v supervisorctl >/dev/null 2>&1; then
    _p1="$(comfy_pid)"; sleep 12; _p2="$(comfy_pid)"
    _st="$(supervisorctl status comfyui 2>/dev/null | awk '{print $2}')"
    if [[ -n "$_p1" && -n "$_p2" && "$_p1" != "$_p2" ]]; then
        COMFY_STATE="flapping"
        echo "[provisioning] !!! comfyui is CRASH-LOOPING (pid ${_p1} -> ${_p2} in 12 s)"
        echo "[provisioning] !!! supervisorctl stop comfyui, then run it in the foreground:"
        [[ -n "$COMFY_CMD" ]] && echo "[provisioning] !!!   cd ${COMFY} && ${COMFY_CMD}" \
                              || echo "[provisioning] !!!   cd ${COMFY} && ${PY} main.py"
    elif [[ "$_st" == "RUNNING" && -n "$_p2" ]]; then
        COMFY_STATE="stable"; echo "[provisioning] comfyui stable (pid ${_p2})"
    else
        COMFY_STATE="${_st:-absent}"; echo "[provisioning] comfyui state: ${COMFY_STATE}"
    fi
fi

if (( CHANGED_ANY )); then
    if [[ "$RESTART_COMFY_ON_UPDATE" != "1" ]]; then
        echo "[provisioning] code changed. Restart to load it:  supervisorctl restart comfyui"
    elif [[ "$COMFY_STATE" == "flapping" ]]; then
        echo "[provisioning] code changed but comfyui is flapping -> NOT restarting; fix the crash first"
    elif command -v supervisorctl >/dev/null 2>&1; then
        echo "[provisioning] code changed -> restarting comfyui"
        supervisorctl restart comfyui || echo "[provisioning] restart FAILED -- bounce it manually"
    fi
else
    echo "[provisioning] nothing changed this boot"
fi

# ---------------------------------------------------------------------------
# Operating notes
# ---------------------------------------------------------------------------
cat <<NOTES

=================== THIS BUILD ===================
  diffusion     ${DIFF_FILE}
  text encoder  ${TE_FILE}
  vae           minimax_h3_video_vae_fp16 + minimax_h3_audio_vae_fp32 (both wired)
  turbo         $([[ "$ACCEL_LIGHTX2V" == "1" ]] && echo "${LX_DEFAULT}" || echo "lightx2v off")
  fusion        $([[ "$ACCEL_FUSION" != "0" ]] && echo "${ACCEL_FUSION}, ${FUSION_STEPS}-step" || echo "off")
  pdd adapter   $([[ "$ACCEL_PDD" == "1" ]] && echo "${PDD_FILE}" || echo "off")
NOTES

cat <<'NOTES'

=================== GRAPH -- REF2VA ===================
  UNETLoader (ref2va) -> [LoRA tier, below] -> MiniMaxH3SigmaShift 12 / 3
  CLIPLoader (qwen3vl) + references -> MiniMaxH3ReferenceToVideo
    ref_image_N   IMAGE
    ref_video_N   IMAGE batch, not VIDEO: VHS_LoadVideo force_rate=24
    ref_audio_N   use these; ref_video_audio_N errors on some frontends
  Tags <Picture N>/<Video N>/<Audio N> are 1-based per type and bound by
  SOCKET POSITION, not wiring order. Gaps collapse.

=================== FINAL RENDER -- base, no distill ===================
  sampler       res_multistep + simple, 25-30 steps (50 if a LoRA misbehaves)
  guidance      BasicGuider, cfg 1.0
  shift         12 (video) / 3 (audio). Fixed by training, not dials.
  canvas        768 short edge is the FLOOR. Above it is valid and visibly
                sharper (1280x1280 ~4.7x the time of 768x768).
  frames        17k+5 at 24 fps: 124 = 5 s, 362 = 15 s.

=================== DRAFT TIER -- lightx2v ref2v 8-step v1.1 (default) ===================
  load          LoraLoaderModelOnly, strength 1.0, between UNETLoader and shift
  sampler       euler, simple, cfg 1.0 (BasicGuider), 8 steps nominal; you
                usually double turbo steps -- A/B 8 vs 16
  shift         12/3 by default. UNVERIFIED: the fl2v v1.0 768p files were
                distilled at 6/3. If v1.1 looks soft or over-smoothed at 12/3,
                test 6/3 at the same seed before blaming the LoRA.
  audio refs    reported: Ref2V turbo + image ref + AUDIO ref recast identity
                (different person); image-only kept it. Check identity on any
                run that wires ref_audio_N.
  A/B files     ACCEL_LIGHTX2V_AB=1: 8-step v1.0 768p, 4-step v1.0 768p, 4-step v0.1.

=================== OPTIONAL -- Turbo Fusion (ACCEL_FUSION=lite|full) ===================
  what          one merged LoRA: lightx2v ref2v distill 1.0 + Pika Ref2VA Flex 0.4
                + Larry Turbo v4 0.4. No benchmarks vs plain lightx2v.
  load          LoraLoaderModelOnly 1.0 (comfyui file fuses Q/K/V; core loader
                expected to suffice -- check console for unmatched keys)
  sampler       euler, 4 or 8 steps matching the file, cfg 1.0, shift 12/3
  rule          use it ALONE: its components are already inside it.
  lite vs full  lite r32 is an SVD approximation of full; A/B before trusting it.

=================== OPTIONAL -- PDD Acc-8Step (ACCEL_PDD=1, core loader) ===================
  load          LoraLoaderModelOnly, strength 1.0 EXACTLY. The head bank is a
                pad-and-add patch; partial strength half-fills the head rows.
  sigmas        BasicScheduler simple, 8 steps (lands on the 32-grid with 12/3).
                4/16 steps and beta drift off-grid.
  sampler       euler, BasicGuider cfg 1.0
  check         no unmatched-key warnings for final_layer, or core < 0.35.0.
  pruned DiT    script picks the *_pruned_comfy file from DIFF_VARIANT.

  Distills don't stack: one of {lightx2v, Fusion, PDD} at a time.
  Seeds do not transfer between tiers or to the base render.
  Pruned DiTs: lightx2v/Fusion files target the dense trunk. Watch the console
  for unmatched adaLN keys before judging output.

=================== REF2VA PRACTICE ===================
  One high-quality FULL-BODY image beats several headshots, even for
  head-only output. Hairstyle must match across a multi-image set; lighting
  and expression variation helps.
  Motion transfer: abstract the motion into a <Subject N> with
  attribute_transfer, mark the video weak_reference or partially_preserved,
  supply an appearance image. Binding <Video N> straight to the task invokes
  the edit prior and returns the source clip.
  Replacement: don't name the original subject in text -- at cfg 1 there is
  no negative path, so naming it reinforces it. Re-describe the new subject
  per shot.
  retention_analysis is ref-schema only. LoRA trigger words at the FRONT.
  Fill the audio fields even for muted output (joint AV attention).
  fl2va LoRAs on ref2va: blur, jitter, identity blending (adaLN mismatch).
  Same failure across three seeds = schema bug, not variance.

=================== CONTINUATION -- Add Guide for MiniMax H3 (Latent) ===================
  replaces      Add Guide + Get Image from Batch + Trim Audio Duration
  context       previous clip's SAMPLER OUTPUT latent (not VAE Decode). Same W x H.
  guide_frames  73 (3.04 s). Snaps down to 17k+5. frame_idx 0. include_audio on.
  mapping       new frame k == previous frame (prev_frames - guide_frames) + k
  core Add Guide crops an image batch FROM THE FRONT to 17k+5: a 72-frame tail
  anchors only its first 56 frames; the previous clip's last 16 are unguided.
  startup       console "[H3 Latent Guide] self-check passed"; NOT REGISTERED =
                core changed the guide format (see the [lg] pre-flight line).

=================== RESTORE -- native SeedVR2 (WANT_SEEDVR2=1) ===================
  VAEDecode (H3) -> [VRAM flush] -> Resize lanczos -> Pre-Process SeedVR2 Input
    -> VAEEncodeTiled (SeedVR2 VAE, 512/128) -> [Split SeedVR2 Latent, overlap 3]
    -> KSampler 1 step, cfg 1, euler, simple, denoise 1 -> [Merge SeedVR2 Latents]
    -> VAEDecodeTiled -> Post-Process SeedVR2 Output -> RIFE -> CreateVideo
  resolution targets the SHORT edge. Build it as a separate graph loading
  frames from disk. Audio bypasses the chain straight into CreateVideo.

=================== INTERPOLATION (RIFE TensorRT) ===================
  Order: generate -> SeedVR2 -> RIFE -> encode. 24 -> 48/60 fps.
  Set CreateVideo fps to match or the video plays at half speed.
  First run compiles the TRT engine (slow, not a hang; per GPU architecture).

=================== TROUBLESHOOTING ===================
  Core/nodes not updating: read the [git] lines in provisioning.log.
    "fetch FAILED"          network or remote URL problem
    "dirty tree"            local edits; GIT_FORCE_RESET=1
    "fast-forward blocked"  local commits; GIT_FORCE_RESET=1
    "ref not found"         bad COMFY_PIN or @pin
    "not a git checkout"    the image installed ComfyUI without git; reclone
    If none of those appear and version still stays old: something else is
    checking core back out before this runs -- grep the supervisor scripts:
      grep -rn 'checkout\|COMFYUI_REF' /etc/supervisor /opt/supervisor-scripts 2>/dev/null
  Version in the UI is the frontend package, not core. Core: comfyui_version.py.
  [deps] lines show every comfy* pin; a mismatch there is frontend skew.
  Downloads: [progress] lines; "xet unhealthy" means it fell back to aria2.
    HF_DL_BACKEND=aria2 skips xet; XET_HIGH_PERF=0 if xet keeps discarding data.
  Phantom links on autogrow reference sockets: delete and re-add the node.
  Slow start: check the last [provisioning] comfyui line for CRASH-LOOPING.
  Node import failures: read the LAST traceback line. flash_attn errors are
    handled by the [flash] block near the top of this log.
  Pathologically slow model load: launch with --disable-pinned-memory.
  CUDA gone after an update: torch was replaced; reinstall the pinned build.

NOTES

echo "=================== PROVISIONING COMPLETE ==================="
