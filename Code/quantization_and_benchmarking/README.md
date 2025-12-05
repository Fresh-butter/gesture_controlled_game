# Complete Guide: Model Quantization and Benchmarking for Qualcomm NPU

## Overview

This project demonstrates a complete workflow for converting, quantizing, and benchmarking a TensorFlow Keras gesture recognition model for deployment on Qualcomm Neural Processing SDK (SNPE/QAIRT). The workflow includes model freezing, quantization to different precisions, and comprehensive performance and accuracy benchmarking across multiple hardware backends (CPU, GPU, NPU).

## Project Structure

```
quantization_and_benchmarking/
├── freeze_model.py              # Converts .keras model to frozen .pb graph
├── inspect_frozen_graph.py      # Inspects frozen graph for input/output nodes
├── convert_csv_to_raw.py        # Converts CSV data to binary .raw format
├── execute_models.sh            # Runs inference on target device (Android)
├── benchmark_performance.sh     # Generates performance report from logs
├── benchmark_accuracy.py        # Analyzes prediction accuracy across backends
├── mymodel.keras                # Original Keras model
├── mymodel_labels.npy           # Label mapping for gestures
├── gestures_train.csv           # Training dataset (for quantization)
├── gestures_test.csv            # Test dataset (for validation)
├── requirements.txt             # Python dependencies
├── README.md                    # Complete setup and usage guide
├── accuracy_report.txt          # Accuracy benchmark results
├── performance_report.md        # Performance benchmark results
├── frozen_model/
│   └── frozen_graph.pb          # Frozen TensorFlow graph
├── gestures_test_raw/           # Binary test data
│   ├── input_list.txt           # List of input files
│   └── sample_*.raw             # Individual test samples (654 files)
├── gestures_train_raw/          # Binary training data for quantization
│   ├── input_list.txt           # List of input files
│   └── sample_*.raw             # Individual training samples
├── quantized_models/            # Quantized DLC model files
│   ├── mymodel_float32.dlc      # Float32 DLC model
│   ├── mymodel_quantized_int8.dlc    # INT8 quantized model
│   └── mymodel_quantized_w8a16.dlc   # W8A16 quantized model
└── android_dir/                 # Inference results from Android device
    ├── output_cpu_fp32/         # CPU FP32 inference results
    ├── output_gpu_fp32/         # GPU FP32 inference results
    ├── output_gpu_fp16/         # GPU FP16 inference results
    ├── output_npu_int8/         # NPU INT8 inference results
    └── output_npu_w8a16/        # NPU W8A16 inference results
```

## Workflow Overview

The complete workflow consists of three main phases:

### Phase 1: Model Preparation (Host Machine)
1. **Freeze Model**: Convert Keras model to TensorFlow frozen graph
2. **Inspect Graph**: Verify input/output node names
3. **Convert to DLC**: Build the initial float32 DLC file
4. **Prepare Data**: Convert CSV datasets to binary .raw format
5. **Quantize Models**: Create INT8 and W8A16 quantized versions

### Phase 2: Inference Execution (Target Device - Android)
1. **Transfer Files**: Push models and data to Android device
2. **Execute Benchmarks**: Run inference on CPU, GPU, and NPU
3. **Collect Results**: Retrieve output predictions and performance logs

### Phase 3: Analysis (Host Machine)
1. **Accuracy Benchmarking**: Compare predictions across all backends
2. **Performance Analysis**: Extract timing and latency metrics

---

## Detailed Setup Instructions

### Prerequisites

#### Software Requirements
- **Docker**: For running Qualcomm Neural Processing SDK container
- **Qualcomm Neural Processing SDK**: Version 2.37.0.250724 or compatible
- **Android NDK**: r26c or compatible
- **TensorFlow**: 2.x  or compatiable (for model freezing and conversion)
- **Python**: 3.10 or compatible
- **ADB**: Android Debug Bridge for device communication

#### Hardware Requirements
- **Development Machine**: Linux host with Docker support
- **Target Device**: Qualcomm-based Android device with NPU support (e.g., QIDK)

### Environment Setup

#### 1. Start Docker Container

```bash
sudo docker start snpe_qnn_container
sudo docker exec -it snpe_qnn_container /bin/bash
```

#### 2. Set Environment Variables

```bash
export QNN_SDK_ROOT=/local/
export ANDROID_NDK_ROOT=/usr/android-ndk-r26c
export PATH="${ANDROID_NDK_ROOT}:${PATH}"
export TENSORFLOW_HOME=/local/2.37.0.250724/bin/venv/lib/python3.10/site-packages/tensorflow
source /local/2.37.0.250724/bin/envsetup.sh
export HOST_MACHINE_ARCH="x86_64-linux-clang"
```

#### 3. Activate Python Virtual Environment

```bash
source /local/2.37.0.250724/bin/venv/bin/activate
```

#### 4. Navigate to Work Directory

```bash
cd /local/2.37.0.250724/examples/Models/work-dir/
```

---

## Step-by-Step Guide

### Step 1: Freeze the Keras Model

Convert the `.keras` model to a frozen TensorFlow graph (`.pb` format):

```bash
python3 freeze_model.py
# When prompted, enter: mymodel.keras
```

**Output**: `frozen_model/frozen_graph.pb`

**What it does**:
- Loads the Keras model
- Converts variables to constants
- Saves as a single protobuf file
- Essential for SNPE/QAIRT conversion

### Step 2: Inspect the Frozen Graph

Identify input and output node names for the conversion:

```bash
python3 inspect_frozen_graph.py
# When prompted, enter: frozen_model/frozen_graph.pb
```

**Key Information**:
- Input node: `x` with shape `(1, 126)`
- Output node: `sequential_1/dense_2_1/Softmax`

### Step 3: Convert to DLC Format

Build the initial float32 DLC (Deep Learning Container) file:

```bash
qairt-converter \
  --input_network frozen_model/frozen_graph.pb \
  --source_model_input_shape 'x' 1,126 \
  --out_tensor_node 'sequential_1/dense_2_1/Softmax' \
  --output_path mymodel_float32.dlc
```

**Output**: `mymodel_float32.dlc`

### Step 4: Prepare Binary Data

Convert CSV datasets to binary `.raw` format:

```bash
# Convert test data
python3 convert_csv_to_raw.py
# Enter: gestures_test.csv
# Enter: gestures_test_raw

# Convert training data (for quantization)
python3 convert_csv_to_raw.py
# Enter: gestures_train.csv
# Enter: gestures_train_raw
```

**Output**:
- `gestures_test_raw/` directory with `sample_*.raw` files
- `gestures_train_raw/` directory with `sample_*.raw` files
- `input_list.txt` in each directory

### Step 5: Quantize the Model

Create INT8 and W8A16 quantized versions:

```bash
# INT8 Quantization (8-bit weights and activations)
qairt-quantizer \
  --input_dlc mymodel_float32.dlc \
  --input_list gestures_train_raw/input_list.txt \
  --output_dlc mymodel_quantized_int8.dlc

# W8A16 Quantization (8-bit weights, 16-bit activations)
qairt-quantizer \
  --input_dlc mymodel_float32.dlc \
  --input_list gestures_train_raw/input_list.txt \
  --weights_bitwidth 8 \
  --act_bitwidth 16 \
  --output_dlc mymodel_quantized_w8a16.dlc
```

**Output**:
- `mymodel_quantized_int8.dlc`
- `mymodel_quantized_w8a16.dlc`

---

## Target Device Deployment

### Step 6: Connect to Target Device

In a **new terminal session** (outside Docker):

```bash
adb shell
```

### Step 7: Setup Target Device Environment and android_dir

On the target device:

```bash
mkdir -p /data/local/tmp/android_dir
export DESTINATION="/data/local/tmp/android_dir"
export PATH=$PATH:${DESTINATION}
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:${DESTINATION}
export ADSP_LIBRARY_PATH="${DESTINATION};/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"
```

### Step 8: Transfer Files from Host

On the **host machine** (outside Android shell):

```bash
# Set environment variables
export DESTINATION="/data/local/tmp/android_dir"
export TARGET_DEVICE_ARCH="aarch64-android"
export HEXAGON_VERSION="75"
export HEXAGON_ARCH="hexagon-v${HEXAGON_VERSION}"
export SNPE_ROOT=/local/2.37.0.250724

# Transfer models and data
adb push "${SNPE_ROOT}/examples/Models/work-dir/mymodel_float32.dlc" "${DESTINATION}"
adb push "${SNPE_ROOT}/examples/Models/work-dir/mymodel_quantized_int8.dlc" "${DESTINATION}"
adb push "${SNPE_ROOT}/examples/Models/work-dir/mymodel_quantized_w8a16.dlc" "${DESTINATION}"
adb push "${SNPE_ROOT}/examples/Models/work-dir/gestures_test_raw" "${DESTINATION}"
adb push "${SNPE_ROOT}/examples/Models/work-dir/execute_models.sh" "${DESTINATION}"

# Transfer runtimes
adb push "$SNPE_ROOT/lib/${TARGET_DEVICE_ARCH}/libSNPE.so" "${DESTINATION}"
adb push "$SNPE_ROOT/bin/$TARGET_DEVICE_ARCH/snpe-net-run" "${DESTINATION}"

# Transfer DSP runtimes
adb push "$SNPE_ROOT/lib/${HEXAGON_ARCH}/unsigned/libSnpeHtpV${HEXAGON_VERSION}Skel.so" "${DESTINATION}"
adb push "$SNPE_ROOT/lib/${TARGET_DEVICE_ARCH}/libSnpeHtpV${HEXAGON_VERSION}Stub.so" "${DESTINATION}"
adb push "$SNPE_ROOT/lib/${TARGET_DEVICE_ARCH}/libSnpeHtpPrepare.so" "${DESTINATION}"
```

### Step 9: Execute Benchmarks

On the **target device**:

```bash
cd /data/local/tmp/android_dir
chmod +x execute_models.sh
./execute_models.sh
```

This script runs 5 inference benchmarks:
1. **CPU (float32)**: Baseline CPU performance
2. **GPU (float32)**: GPU with full precision
3. **GPU (float16)**: GPU with half precision
4. **NPU (int8)**: NPU with INT8 quantization
5. **NPU (w8a16)**: NPU with 8-bit weights, 16-bit activations

**Output**: 5 directories (`output_*`) with predictions and performance logs

### Step 10: Retrieve Results

On the **host machine**:

```bash
# Create the base directory
mkdir -p ./android_dir

# Pull each output directory separately
adb pull /data/local/tmp/android_dir/output_cpu_fp32 ./android_dir/
adb pull /data/local/tmp/android_dir/output_gpu_fp32 ./android_dir/
adb pull /data/local/tmp/android_dir/output_gpu_fp16 ./android_dir/
adb pull /data/local/tmp/android_dir/output_npu_int8 ./android_dir/
adb pull /data/local/tmp/android_dir/output_npu_w8a16 ./android_dir/
```

---

## Analysis and Reporting

### Step 11: Generate Accuracy Report

```bash
python3 benchmark_accuracy.py > accuracy_report.txt
```

**What it does**:
- Loads ground truth labels from test CSV
- Reads predictions from all 5 output directories
- Compares predictions across backends
- Reports accuracy for each configuration
- Identifies any prediction mismatches


### Step 12: Generate Performance Report

```bash
./benchmark_performance.sh
```

**What it does**:
- Processes `SNPEDiag_0.log` from each output directory
- Extracts timing and latency metrics
- Generates a consolidated Markdown report

---

## File Descriptions

### Python Scripts

#### `freeze_model.py`
Converts a Keras model to a frozen TensorFlow graph.

**Usage**:
```bash
python3 freeze_model.py
```

**Input**: `.keras` model file  
**Output**: `frozen_model/frozen_graph.pb`

#### `inspect_frozen_graph.py`
Inspects a frozen graph to identify input/output nodes.

**Usage**:
```bash
python3 inspect_frozen_graph.py
```

**Input**: `frozen_graph.pb`  
**Output**: Console output with node information

#### `convert_csv_to_raw.py`
Converts CSV gesture data to binary `.raw` format for SNPE.

**Usage**:
```bash
python3 convert_csv_to_raw.py
```

**Input**: CSV file with gesture data  
**Output**: Directory with `.raw` files and `input_list.txt`

#### `benchmark_accuracy.py`
Analyzes prediction accuracy across all backends.

**Usage**:
```bash
python3 benchmark_accuracy.py
```

**Input**: 
- `gestures_test.csv`
- `mymodel_labels.npy`
- `android_dir/output_*/` directories

**Output**: Accuracy report with mismatch detection

### Shell Scripts

#### `execute_models.sh`
Executes inference on all hardware backends.

**Runs on**: Target Android device  
**Output**: 5 directories with predictions and logs

#### `benchmark_performance.sh`
Generates performance report from SNPE diagnostic logs.

**Runs on**: Host machine  
**Requires**: `snpe-diagview` utility  
**Output**: `performance_report.md`

### Data Files

#### `mymodel.keras`
Original TensorFlow/Keras gesture recognition model.

#### `mymodel_labels.npy`
NumPy dictionary mapping gesture names to integer labels.

#### `gestures_train.csv`
Training dataset used for quantization calibration.

**Format**: `[gesture_name, feature_1, feature_2, ..., feature_126]`

#### `gestures_test.csv`
Test dataset for validation and benchmarking.

**Format**: Same as training dataset

---


## References

- [Qualcomm Neural Processing SDK Documentation](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-2/overview.html?product=1601111740010412)
---


**Last Updated**: December 4, 2025
