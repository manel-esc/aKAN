# Physical Analogue Kolmogorov-Arnold Networks based on Reconfigurable Nonlinear-Processing Units

This is the github repository for the work to study the use of RNPUs as tunable nonlinearities processors in Kolmogorov-Arnold Networks.

## 📄 Paper
- arXiv: https://arxiv.org/abs/2602.07518

## 🚀 Overview
An analogue Kolmogorov-Arnold Network (aKAN) realizes its learnable edge functions in materia with reconfigurable nonlinear-processing units (RNPUs), nanoscale silicon devices whose nonlinear input-output response is tuned by control voltages. Several RNPUs, each with its own input gain, bias and output gain, form one edge processor. The networks are trained off-chip on differentiable surrogate models of the devices, including a model of their output noise, and verified in hardware by time-multiplexing a single RNPU.

This repository contains the code to
 
- measure the RNPUs and collect the surrogate training data;
- train the surrogate models and the output-noise model;
- train aKANs in simulation and run them on the hardware;
- train the software baselines (ReLU- and tanh-MLPs, spline KANs) and the digital 16-bit fixed-point MLP;
- run the network-size studies, the sparsification and pruning procedure and the robustness analysis;
- estimate the system-level energy, latency and area of the aKAN and of the digital and AIMC baselines;
- build the source data of the figures.

## 📦 Code
aKAN: Kolmogorov-Arnold networks whose edges are RNPUs. The code covers the measurements, the surrogate model, the
aKAN (simulation and hardware) and software baselines (MLP, spline KAN of Liu et al.), all on the same tasks.
 
Run the scripts from the `akan` folder. Most of the scripts expect a config yaml file containing multiple settings.
 
- **Paths:** every runnable script adds the `akan` folder to the Python path itself.
- **Results:** they are stored at `results/<script_name>/<date_time>/`.
- **Configs:** most scripts read `configs/<name>.yaml` (`CONFIG_PATH` at the top of the script) to load different settings.

## System requirements

- **Python:** 3.10.
- **Packages:** listed in `requirements.txt`, with the versions tested. PyTorch ≥ 2.0 (tested with 2.14).
- **GPU:** optional. Training runs on the CPU; a CUDA GPU speeds up the large datasets.
- **Hardware experiments only** (`measurements/`, `surrogate/surrogate_data_collection.py`, `akan/akan_hardware_inference.py`):
  - an RNPU device with the measurement setup (National Instruments DAQ cards and a transimpedance amplifier),
  - the NI-DAQmx driver,
  - brains-py (`brainspy`) to drive NI-DAQ modules.

## Installation guide
 
1. **Create and activate the environment.**
   ```
   conda create -n rnpu python=3.10
   conda activate rnpu
   ```
2. **Install PyTorch first**, in the variant for your machine, the command is listed at https://pytorch.org/get-started/locally/. For example:
   ```
   pip install torch --index-url https://download.pytorch.org/whl/cpu       # no NVIDIA GPU (CPU only)
   pip install torch --index-url https://download.pytorch.org/whl/cu126     # NVIDIA GPU, CUDA 12.6 build
   ```
   With `device: auto` in the configs, the scripts use a GPU when one is found
   and the CPU otherwise. Models trained on a GPU load on a CPU-only machine and vice versa.
   For a GPU, run `nvidia-smi` first. It shows the highest CUDA version your driver supports (top right). Pick a
   CUDA build on the PyTorch page that is not higher than that. The wheel brings its own CUDA runtime, so no separate
   CUDA toolkit is needed.
3. **Install the other packages** from the `akan` folder.
   ```
   pip install -r requirements.txt
   ```
4. **Hardware only:** install the NI-DAQmx driver (from National Instruments), then brains-py in the same environment.
   brains-py uses old versions (PyTorch 1.x, test tools), so install it without its dependencies and add the ones
   it needs at run time:
   ```
   git clone https://github.com/BraiNEdarwin/brains-py.git
   pip install --no-deps -e brains-py
   pip install "nidaqmx~=0.6" pywin32 tensorboard
   ```
   <!-- edit: the brains-py commit / version you used -->
   Check that the driver and brains-py are found:
   ```
   python -c "import nidaqmx; print(nidaqmx.system.System.local().driver_version)"
   python -c "import brainspy; from brainspy.utils.manager import get_driver; print('ok')"
   ```
5. **Check the installation:**
   ```
   python -c "import torch, numpy, scipy, yaml, kan, ucimlrepo; print('ok', torch.__version__)"
   ```

## 📚 Citation
```bibtex
@article{arXiv:2602.07518,
  title={Physical Analogue Kolmogorov-Arnold Networks based on Reconfigurable Nonlinear-Processing Units},
  author={M. Escudero, M. Zolghafarinejad, S. van den Belt, N. Alachiotis, W. G. van der Wiel},
  year={2026}
}
