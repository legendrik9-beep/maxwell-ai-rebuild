#!/usr/bin/env bash
# Installationsplan für maxwell-llm (Ubuntu 24.04 LTS, Quadro K620 sm_50)
# NICHT eigenmächtig ausführen — erst nach Hardware-Check (lspci) und Supervisor-Freigabe!
set -euo pipefail

echo "=== [1/5] Hardware-Voraussetzung prüfen ==="
if ! lspci | grep -qiE "nvidia|quadro"; then
    echo "FEHLER: Keine NVIDIA-GPU in lspci gefunden. Bitte PCIe-Slot/BIOS prüfen!"
    exit 1
fi

echo "=== [2/5] Build-Abhängigkeiten & Kernel-Header installieren ==="
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    pkg-config \
    git \
    ca-certificates \
    curl \
    wget \
    "linux-headers-$(uname -r)"

echo "=== [3/5] Proprietären NVIDIA-Treiber R580 Headless (NICHT -open) installieren ==="
# Hinweis: nvidia-headless-580 nutzt nvidia-dkms-580 (proprietäres Kernel-Modul ohne X11/Wayland-Ballast).
sudo apt-get install -y nvidia-headless-580 nvidia-utils-580

echo "=== [4/5] CUDA Toolkit 12.8 (NICHT CUDA 13.x, NICHT 'cuda' Metapaket) installieren ==="
TMP_DEB="/tmp/cuda-keyring_1.1-1_all.deb"
wget -qO "$TMP_DEB" "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb"
sudo dpkg -i "$TMP_DEB"
rm -f "$TMP_DEB"
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-8

echo "=== [5/5] CUDA-Symlink, /etc/profile.d/cuda.sh & PATH konfigurieren ==="
sudo ln -sfn /usr/local/cuda-12.8 /usr/local/cuda

sudo tee /etc/profile.d/cuda.sh > /dev/null <<'EOF'
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=/usr/local/cuda-12.8/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
EOF
sudo chmod 644 /etc/profile.d/cuda.sh

if ! grep -q '/usr/local/cuda-12.8/bin' "$HOME/.bashrc"; then
    {
        echo ''
        echo '# CUDA 12.8 (maxwell-llm)'
        echo 'export PATH=/usr/local/cuda-12.8/bin${PATH:+:${PATH}}'
        echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}'
    } >> "$HOME/.bashrc"
fi

echo "Installation abgeschlossen. Bitte System neu starten (sudo reboot), dann prüfen:"
echo "  nvidia-smi"
echo "  /usr/local/cuda/bin/nvcc --version"
