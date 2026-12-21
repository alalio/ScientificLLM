import os
os.environ.setdefault("GITHUB_REMOTE", "https://github.com/alalio/ScientificLLM.git")
os.environ.setdefault("GITHUB_TOKEN",  "#FIXME")
!pip install  torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
!wget -c --show-progress \
  https://data.brainchip.com/dataset-mirror/cifar100/cifar-100-python.tar.gz \
  -O cifar-100-python.tar.gz
!cd /kaggle/working/ScientificLLM/Runtime && rm -rf lab/master
!cd ScientificLLM && git remote set-url origin https://github.com/alalio/ScientificLLM.git && git pull 
#!git clone https://github.com/alalio/ScientificLLM.git
os.environ.setdefault("HARNESS_ENGINE",  "qwen")
os.environ.setdefault("PRESET",  "qwen3.8")
os.environ.setdefault("CTX",  "32768")

!bash /kaggle/working/ScientificLLM/run.sh
