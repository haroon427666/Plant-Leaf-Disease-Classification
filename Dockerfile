# Derived training image for CSC-342(L) Final Project (Plant Leaf Disease Classification)
#
# The official tensorflow/tensorflow:2.18.0-gpu image is built on CUDA 12.3 /
# cuDNN 8, while TensorFlow 2.18 binaries need CUDA 12.5-era libraries and
# cuDNN 9. This Dockerfile layers the NVIDIA CUDA 12.x / cuDNN 9 Python wheels
# into /opt/cuda_pip and installs the evaluation packages used by the project.
#
# Build:
#   docker build -t tf-plant:2.18-gpu .
#
# Run (both configurations, project mounted at /app):
#   docker run --rm --gpus all -v "${PWD}:/app" -w /app tf-plant:2.18-gpu python -m src.train --config both

FROM tensorflow/tensorflow:2.18.0-gpu

RUN pip install --no-cache-dir --target /opt/cuda_pip \
        "nvidia-cudnn-cu12>=9,<10" \
        "nvidia-cublas-cu12>=12.5,<13" \
        "nvidia-cuda-runtime-cu12>=12.5,<13" \
        "nvidia-cuda-nvrtc-cu12>=12.5,<13" \
        "nvidia-cuda-cupti-cu12>=12.5,<13" \
        "nvidia-cuda-nvcc-cu12>=12.5,<13" \
        "nvidia-cufft-cu12>=11.2,<12" \
        "nvidia-curand-cu12>=10.3,<11" \
        "nvidia-cusolver-cu12>=11.6,<12" \
        "nvidia-cusparse-cu12>=12.5,<13" \
        "nvidia-nccl-cu12>=2.21,<3" \
        "nvidia-nvjitlink-cu12>=12.5,<13" \
    && pip install --no-cache-dir \
        "pandas==2.2.3" \
        "scikit-learn==1.6.0" \
        "matplotlib==3.9.2" \
        "seaborn==0.13.2" \
        "Pillow==10.4.0"

ENV LD_LIBRARY_PATH=/opt/cuda_pip/nvidia/cudnn/lib:/opt/cuda_pip/nvidia/cublas/lib:/opt/cuda_pip/nvidia/cuda_runtime/lib:/opt/cuda_pip/nvidia/cuda_nvrtc/lib:/opt/cuda_pip/nvidia/cuda_cupti/lib:/opt/cuda_pip/nvidia/cuda_nvcc/lib:/opt/cuda_pip/nvidia/cufft/lib:/opt/cuda_pip/nvidia/curand/lib:/opt/cuda_pip/nvidia/cusolver/lib:/opt/cuda_pip/nvidia/cusparse/lib:/opt/cuda_pip/nvidia/nccl/lib:/opt/cuda_pip/nvidia/nvjitlink/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib64
ENV TF_CPP_MIN_LOG_LEVEL=2
