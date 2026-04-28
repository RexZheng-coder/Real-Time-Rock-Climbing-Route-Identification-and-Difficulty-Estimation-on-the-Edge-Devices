#!/usr/bin/env bash
# Jetson Nano disk cleanup. Run ON THE NANO when storage is tight.
#
# Conservative by default: shows what would be freed, asks before destructive
# operations. Pass --yes to skip prompts (CI / scripted use).
#
# Usage:
#   bash scripts/jetson_cleanup.sh         # interactive
#   bash scripts/jetson_cleanup.sh --yes   # auto-confirm everything
#
# Typical Nano frees ~3-5 GB by running this.

set -e

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
ok()   { printf "${GREEN}[OK]${NC} %s\n" "$*"; }
warn() { printf "${YELLOW}[!]${NC} %s\n" "$*"; }
step() { printf "\n${CYAN}==>${NC} %s\n" "$*"; }

AUTO_YES=0
if [[ "${1:-}" == "--yes" || "${1:-}" == "-y" ]]; then AUTO_YES=1; fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

confirm() {
    local prompt="$1"
    if (( AUTO_YES == 1 )); then return 0; fi
    read -p "$prompt [y/N] " -n 1 ans; echo
    [[ "$ans" =~ [yY] ]]
}

show_disk() {
    df -h / | awk 'NR==2 {printf "  Root: %s used / %s total (%s free)\n", $3, $2, $4}'
    free -h | awk '/^Mem:/  {printf "  RAM:  %s used / %s total\n", $3, $2}'
    free -h | awk '/^Swap:/ {printf "  Swap: %s used / %s total\n", $3, $2}'
}

step "Before cleanup"
show_disk

# ----------------------------------------------------------------------------
# 1. APT cache (safe, always recoverable)
# ----------------------------------------------------------------------------
step "1. APT cache"
APT_SIZE=$(du -sh /var/cache/apt/archives 2>/dev/null | cut -f1)
echo "  apt archives: $APT_SIZE"
if confirm "  Clean apt cache + remove orphan packages?"; then
    sudo apt-get clean
    sudo apt-get autoremove -y
    ok "apt cleaned"
fi

# ----------------------------------------------------------------------------
# 2. pip / Jupyter caches
# ----------------------------------------------------------------------------
step "2. Python caches"
for p in ~/.cache/pip ~/.cache/matplotlib ~/.jupyter/lab/staging; do
    if [[ -d "$p" ]]; then
        sz=$(du -sh "$p" 2>/dev/null | cut -f1)
        echo "  $p: $sz"
    fi
done
if confirm "  Wipe pip + matplotlib caches?"; then
    rm -rf ~/.cache/pip ~/.cache/matplotlib 2>/dev/null || true
    ok "Python caches cleaned"
fi

# ----------------------------------------------------------------------------
# 3. systemd journal logs (often >1GB on long-running Nanos)
# ----------------------------------------------------------------------------
step "3. systemd journal"
JOURNAL_SIZE=$(sudo journalctl --disk-usage 2>&1 | grep -oP '\d+\.?\d*\s*[KMGT]B' | head -1)
echo "  journal: $JOURNAL_SIZE"
if confirm "  Trim journal to 100MB?"; then
    sudo journalctl --vacuum-size=100M
    ok "journal trimmed"
fi

# ----------------------------------------------------------------------------
# 4. Auto-regenerated project artefacts. ONLY items that are reproducible from
#    code (caches, ultralytics auto-downloaded base weights). NEVER touches
#    data/, datasets/, runs/, outputs/, or any trained .pt/.onnx checkpoint.
# ----------------------------------------------------------------------------
step "4. Auto-regenerated caches"
declare -a SAFE_GLOBS=(
    "yolov8m.pt"          # ultralytics base weights, re-downloaded on demand
    "yolov8s.pt"          # ditto
    "__pycache__"
    "scripts/__pycache__"
    ".pytest_cache"
)

TOTAL_KB=0
EXISTS=()
for p in "${SAFE_GLOBS[@]}"; do
    if [[ -e "$p" ]]; then
        kb=$(du -sk "$p" 2>/dev/null | cut -f1)
        TOTAL_KB=$((TOTAL_KB + kb))
        sz=$(du -sh "$p" 2>/dev/null | cut -f1)
        echo "  $p: $sz"
        EXISTS+=("$p")
    fi
done
TOTAL_MB=$((TOTAL_KB / 1024))
echo "  ${YELLOW}Reclaimable: ${TOTAL_MB}MB${NC}"

if (( ${#EXISTS[@]} > 0 )) && confirm "  Delete these auto-regenerated files?"; then
    for p in "${EXISTS[@]}"; do
        rm -rf "$p"
    done
    ok "auto-regenerated caches cleaned"
fi

# ----------------------------------------------------------------------------
# 4b. Show large items but DO NOT auto-delete. User decides each individually.
# ----------------------------------------------------------------------------
step "4b. Large items in this project (manual review only — NOT deleted)"
echo "  These contain your data / training artefacts / models. Review and decide"
echo "  per-item with rm if you need the space. Listed largest-first:"
echo
du -sh data datasets runs outputs venv weights 2>/dev/null | sort -hr | head -10 | \
    awk '{printf "    %s  %s\n", $1, $2}'
echo
echo "  Hints if any look unneeded on a Nano:"
echo "    - runs/        : training output, not needed for inference"
echo "    - venv/        : Mac venv, won't work on Nano anyway"
echo "    - datasets/    : training images, not needed for inference"
echo "    - weights/best_*_m.pt and _s.pt : medium/small models, slow on Nano"
echo "    - The Nano only NEEDS: weights/jetson/*.onnx + config/ + scripts/"
echo "  Delete manually with 'rm -rf <path>' if you're sure."

# ----------------------------------------------------------------------------
# 5. Optional: bulky preinstalled apps. Only if user confirms each one.
# ----------------------------------------------------------------------------
step "5. Bulky preinstalled apps (optional)"
for pkg in libreoffice-core thunderbird; do
    if dpkg -l "$pkg" 2>/dev/null | grep -q "^ii"; then
        sz=$(dpkg-query -W -f='${Installed-Size}\n' "${pkg%-core}*" 2>/dev/null | awk '{s+=$1} END {print s/1024 " MB"}')
        echo "  $pkg installed (~${sz})"
        if confirm "    Remove $pkg and all related packages?"; then
            sudo apt-get purge -y "${pkg%-core}*"
        fi
    fi
done

# ----------------------------------------------------------------------------
# 6. Docker (if installed and user has unused images)
# ----------------------------------------------------------------------------
if command -v docker >/dev/null 2>&1; then
    step "6. Docker"
    docker system df 2>&1 | head -5 || true
    if confirm "  Run 'docker system prune -af' to remove unused images/containers?"; then
        sudo docker system prune -af
        ok "Docker pruned"
    fi
fi

step "After cleanup"
show_disk

echo
echo "${GREEN}Done.${NC} If swap is still <8GB and RAM is tight, add a swapfile:"
echo "  sudo fallocate -l 16G /swapfile && sudo chmod 600 /swapfile"
echo "  sudo mkswap /swapfile && sudo swapon /swapfile"
echo "  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab"
