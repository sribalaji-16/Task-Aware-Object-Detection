
---

# Task-Aware Object Detection for FPGA Edge Deployment

**Team:** Breaking Bad
**Track:** Edge AI & FPGA Implementation  
**Subject:** Comparative Analysis of GGNN, Software Baseline, and Deterministic Hardware Grid Models

## 1. Executive Summary

Deploying Human-Object Interaction (HOI) and task-aware detection models on edge devices presents a severe architectural conflict. Academic research heavily relies on dynamic graph structures to map visual relationships, which fundamentally clash with the deterministic, static-memory requirements of Field Programmable Gate Arrays (FPGAs).

This report outlines the architectural evolution of our DVCon submission across three phases: dissecting the original research baseline, validating a mathematically sound Software Golden Model, and ultimately synthesizing a fully constrained, deterministic Hardware Grid Model. We present the necessary architectural replacements, optimization techniques, and the ultimate trade-off between raw theoretical accuracy and physical hardware synthesizability.

---

## 2. Phase 1: The Research Baseline (GGNN Implementation)

State-of-the-art research for task-aware detection frequently utilizes **Gated Graph Neural Networks (GGNNs)** or similar dynamic graph-based architectures.

* **The Approach:** These models operate by first running a standard object detector (like Faster R-CNN) to find all items in a scene. These objects become "nodes," and their geometric/semantic relationships become "edges" in a graph. Message-passing algorithms then flow through the graph to determine if an interaction (e.g., "cut food") is occurring.
* **The Hardware Failure Point:** GGNNs are fundamentally incompatible with edge FPGAs. The number of nodes and edges changes dynamically for every single image. This requires dynamic memory allocation, unpredictable memory access patterns (pointer chasing), and non-deterministic latency.
* **The Goal:** To replace the dynamic graph methodology with a static, continuous mathematical filtering system.

---

## 3. Phase 2: The Software Golden Model (Stage 2A)

To bridge the gap between academic research and hardware deployment, we developed the Software Golden Model. This phase proved that we could eliminate the GGNN entirely by utilizing dynamic feature modulation.

* **Architectural Replacements:**
* **Graph Networks replaced by FiLM:** Instead of building a graph of objects, the user's task query is converted into a 16-dimensional embedding. This is injected directly into a MobileNetV2 backbone using Feature-wise Linear Modulation (FiLM). The network acts as an active filter, mathematically turning convolutional channels "on" or "off" to suppress background noise and highlight only the queried interaction.
* **Spatial Pyramid Pooling (SPP) & CBAM:** Added to capture global context and apply spatial attention without relying on message-passing algorithms.


* **Inference Mechanism:** Utilized a Dense Anchor Sliding Window with Non-Maximum Suppression (NMS).
* **Validation Accuracy:** Achieved exceptional performance, with F1 scores peaking at **0.715** (Task 7) and **0.713** (Task 14) at a highly confident 0.30 activation threshold.
* **Remaining Hardware Bottleneck:** While the GGNN was successfully eliminated, the sliding window and NMS algorithms still required sorting floating-point numbers and handling dynamic lists of bounding boxes, which consumes excessive DSP slices and stalls FPGA pipelines.

### Result of software grid model 
##### View our [software model](https://colab.research.google.com/drive/1qtxN6vubcvluBUxaKVf5_ELaC-vzIOV4?usp=sharing) implementation.

<img width="1366" height="768" alt="software model evaluation box" src="https://github.com/user-attachments/assets/bbb8f094-ff48-4bae-8722-255e1181f5f5" />

---

## 4. Phase 3: The FPGA Hardware Grid Model (Stage 2B)

To achieve true physical deployment, the architecture was aggressively constrained to guarantee predictable dataflow. The dynamic software pipeline was transformed into a strict Single-Shot Detector (SSD) tuned for High-Level Synthesis (HLS).

* **Architectural Replacements:**
* **MobileNetV2 replaced by ResNet-18:** Depthwise-separable convolutions (used in MobileNet) often map poorly to standard FPGA DSP48E slices. We replaced the backbone with ResNet-18, whose standard residual blocks provide highly predictable logic utilization and synthesis mapping.
* **Sliding Windows replaced by a 14x14 Static Grid:** All regional proposals and NMS sorting were stripped out. The network forces the image into a rigid 196-cell grid, outputting a static 14x14x5 tensor (Confidence, X, Y, W, H).
* **Loss Function Overhaul:** Because 195 cells contain background and only 1 cell contains the target, standard loss functions failed. We implemented a custom **Normalized Focal Loss** across a Distributed Data Parallel (DDP) pipeline to stabilize training over 30 epochs.


* **Hardware Viability:** The model now guarantees O(1) constant runtime latency. The data streams through a fixed pipeline of 196 memory addresses per frame, mapping perfectly to on-chip BRAM with zero dynamic memory allocation.

### Result of hardware grid model  

##### View our [Hardware model](https://www.kaggle.com/code/aagashjoe625/dvcon-task-awareness-object-detection) Implementation

<img width="1366" height="768" alt="hardware model evaluation box" src="https://github.com/user-attachments/assets/a7afa45e-b185-4c7c-baf8-263cd77bca1c" />


---

## 5. Comparative Matrix & Trade-Off Analysis

Results are attached in this [results directory.](https://github.com/sribalaji-16/Task-Aware-Object-Detection/tree/main/Results)

| Feature | Research Baseline (GGNN) | Software Golden Model | FPGA Hardware Grid Model |
| --- | --- | --- | --- |
| **Backbone** | Faster R-CNN (Heavy) | MobileNetV2 | ResNet-18 |
| **Interaction Logic** | Graph Message Passing | FiLM Modulation + CBAM | FiLM Modulation |
| **Inference Pipeline** | Two-Stage RoI Pooling | Dense Anchor + NMS | Single-Shot 14x14 Grid |
| **Memory Allocation** | Highly Dynamic | Semi-Dynamic | **Strictly Static (14x14x5)** |
| **Latency** | Unpredictable | Variable | **Deterministic O(1)** |
| **Peak F1 Score** | ~0.75 - 0.80+ | **0.715** | **0.278** |
| **Optimal Threshold** | N/A | 0.30 - 0.80 | 0.15 - 0.25 |

### 5.1. The Accuracy vs. Determinism Trade-Off

The defining conclusion of this project is the explicit engineering trade-off required for edge deployment.

Transitioning from the Software Model to the FPGA Grid Model resulted in a significant degradation of raw accuracy, with peak F1 scores dropping from ~0.71 to ~0.27. However, this is not a failure of the network; it is the mathematical reality of severe spatial quantization. Forcing varied, complex human-object interactions into a rigid 196-cell uniform grid inherently suppresses confidence distributions.

By accepting this lower absolute precision ceiling, the architecture successfully traded accuracy for **guaranteed hardware synthesizability**. The successful convergence of the ResNet-18 grid model proves that FiLM-based task modulation can survive extreme spatial constraints. It effectively eliminates the need for dynamic graph computation, resulting in a functionally correct, fixed-latency pipeline ready for physical FPGA bitstream generation.
