# Awesome Machine Vision

> A curated list of practical computer vision, machine vision, edge AI, object detection, datasets, annotation tools, deployment runtimes, and production resources.

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-mmaxjr-db61a2?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/mmaxjr)
[![Topics](https://img.shields.io/badge/topics-computer--vision%20%7C%20edge--ai%20%7C%20fire--detection-blue)](https://github.com/mmaxjr/awesome-machine-vision)

Machine vision is where cameras, models, sensors, infrastructure, and operations meet. This list focuses on tools that help people build real systems: fire and smoke monitoring, industrial inspection, agricultural vision, safety analytics, security cameras, traffic analytics, robotics, and edge AI deployments.

I maintain this list as part of my work with DevOps, infrastructure automation, monitoring, and production computer vision, including a real project for detecting smoke and fire on farms in Brazil.

## Contents

- [Learning Paths](#learning-paths)
- [Practical Selection Guide](#practical-selection-guide)
- [Model Evaluation Scorecard](#model-evaluation-scorecard)
- [Core Libraries](#core-libraries)
- [Camera Calibration and Image Quality](#camera-calibration-and-image-quality)
- [Recent Developments](#recent-developments)
- [Object Detection](#object-detection)
- [Segmentation](#segmentation)
- [Tracking](#tracking)
- [OCR and Document Vision](#ocr-and-document-vision)
- [Pose, Face, and Human Analysis](#pose-face-and-human-analysis)
- [Fire and Smoke Detection](#fire-and-smoke-detection)
- [Agriculture, Environment, and Remote Monitoring](#agriculture-environment-and-remote-monitoring)
- [Industrial Machine Vision](#industrial-machine-vision)
- [3D Vision and Robotics](#3d-vision-and-robotics)
- [Visual Anomaly Detection](#visual-anomaly-detection)
- [Datasets](#datasets)
- [Synthetic Data and Simulation](#synthetic-data-and-simulation)
- [Annotation Tools](#annotation-tools)
- [Dataset Management and Data Quality](#dataset-management-and-data-quality)
- [Reproducible Vision Experiments](#reproducible-vision-experiments)
- [Training Frameworks](#training-frameworks)
- [Experiment Tracking and MLOps](#experiment-tracking-and-mlops)
- [Model Evaluation](#model-evaluation)
- [Model Formats and Conversion](#model-formats-and-conversion)
- [Inference Runtimes](#inference-runtimes)
- [Edge AI Hardware](#edge-ai-hardware)
- [Video Analytics and Streaming](#video-analytics-and-streaming)
- [Temporal Event Reasoning](#temporal-event-reasoning)
- [Deployment Patterns](#deployment-patterns)
- [Edge Deployment Decision Guide](#edge-deployment-decision-guide)
- [Production Readiness Checklist](#production-readiness-checklist)
- [Monitoring Production Vision Systems](#monitoring-production-vision-systems)
- [Security, Privacy, and Responsible AI](#security-privacy-and-responsible-ai)
- [Useful Awesome Lists](#useful-awesome-lists)
- [Contributing](#contributing)

## Learning Paths

- [OpenCV University](https://opencv.org/university/) - Courses and articles for computer vision and OpenCV.
- [CS231n: Deep Learning for Computer Vision](https://cs231n.stanford.edu/) - Classic Stanford course for image classification, CNNs, detection, and visual recognition.
- [PyImageSearch](https://pyimagesearch.com/) - Tutorials covering OpenCV, object detection, OCR, and deployment.
- [LearnOpenCV](https://learnopencv.com/) - Practical OpenCV and deep learning computer vision tutorials.
- [Roboflow Blog](https://blog.roboflow.com/) - Applied guides for datasets, annotation, YOLO, deployment, and evaluation.
- [Ultralytics Docs](https://docs.ultralytics.com/) - YOLO training, prediction, export, tracking, and deployment docs.
- [OpenMMLab Docs](https://openmmlab.com/) - Documentation and projects for detection, segmentation, pose, tracking, and deployment.

## Practical Selection Guide

Use this quick map when choosing tools for a real project:

| Scenario | Start with | Add when needed |
| --- | --- | --- |
| Fast object detection prototype | Ultralytics YOLO, Roboflow, OpenCV | SAHI for small objects, FiftyOne for error analysis |
| Industrial inspection | OpenCV, HALCON, camera SDKs | calibration, controlled lighting, PLC or alert integration |
| Fire and smoke monitoring | fire/smoke datasets, YOLO, video pipelines | temporal smoothing, weather-aware thresholds, human review |
| Farm or rural camera deployment | RTSP, edge device, local queue | offline sync, camera health metrics, solar/power monitoring |
| Large dataset cleanup | CVAT, Label Studio, FiftyOne | Cleanlab, DVC, active learning workflows |
| Edge inference | ONNX Runtime, OpenVINO, TensorRT | model quantization, runtime benchmarks, watchdog monitoring |
| Production monitoring | Prometheus, Grafana, Zabbix | drift checks, false positive review, alert fatigue metrics |

Before moving from a notebook to production, validate:

- camera placement, lens condition, frame rate, and night/day behavior
- latency on the target hardware, not only on a development machine
- false positives and false negatives by scene, camera, and time of day
- recovery behavior after network, power, or RTSP stream failures
- model version, dataset version, thresholds, and alert rules

## Model Evaluation Scorecard

Use the same scorecard when comparing models or deciding whether a model is
ready for a new camera. Report the hardware, input resolution, batch size,
runtime, and dataset split together with each result.

| Area | What to record | Why it matters |
| --- | --- | --- |
| Detection quality | precision, recall, F1, mAP, and per-class results | A single average can hide a weak smoke or fire class. |
| Alert behavior | false alerts per camera-hour, missed events, time to alert | Safety workflows depend on event behavior, not only frame accuracy. |
| Performance | p50/p95 latency, FPS, cold-start time, and queue depth | A model must keep up with the camera stream under real load. |
| Resource use | peak RAM/VRAM, CPU/GPU use, disk growth, and power draw | Edge devices have fixed thermal, memory, and energy budgets. |
| Robustness | day/night, weather, glare, occlusion, blur, camera movement, and compression | Production conditions differ from a clean validation set. |
| Operations | model version, threshold configuration, rollback path, and alert delivery status | Results need to be reproducible and recoverable. |

Good evaluation practices:

- Split data by camera, location, or time window when possible; random frame
  splits can leak nearly identical video frames into training and validation.
- Keep a fixed holdout set that is not used for threshold tuning.
- Report confidence thresholds and class definitions with the metrics.
- Review false positives and false negatives by scenario, not only in aggregate.
- Benchmark the exported artifact (ONNX, OpenVINO, TensorRT, or another
  runtime), not just the training framework's in-memory model.
- Re-run a small representative benchmark after every model, runtime, or
  camera change.

## Core Libraries

- [OpenCV](https://github.com/opencv/opencv) - The standard computer vision library for image processing, camera I/O, calibration, tracking, and classical CV.
- [scikit-image](https://github.com/scikit-image/scikit-image) - Image processing algorithms for Python.
- [Pillow](https://github.com/python-pillow/Pillow) - Python Imaging Library fork for basic image handling.
- [Kornia](https://github.com/kornia/kornia) - Differentiable computer vision library for PyTorch.
- [Albumentations](https://github.com/albumentations-team/albumentations) - Fast image augmentation library widely used for detection and segmentation. Repository is archived.
- [imgaug](https://github.com/aleju/imgaug) - Image augmentation for machine learning experiments. No longer actively maintained.
- [TorchVision](https://github.com/pytorch/vision) - PyTorch datasets, transforms, models, and vision utilities.
- [TensorFlow Image](https://www.tensorflow.org/api_docs/python/tf/image) - TensorFlow image operations.
- [JAX Image](https://docs.jax.dev/en/latest/jax.image.html) - Image utilities for JAX workflows.

## Camera Calibration and Image Quality

Model quality depends on the quality and consistency of the image reaching the
inference pipeline. Calibrate the camera and monitor the signal before tuning
confidence thresholds or changing models.

- [OpenCV Camera Calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html) - Intrinsic and extrinsic calibration, distortion correction, and pose estimation.
- [OpenCV ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) - Fiducial markers for camera pose, scale, and repeatable scene references.
- [libcamera](https://libcamera.org/) - Camera support library for Linux systems and embedded devices.
- [GStreamer Camera Pipelines](https://gstreamer.freedesktop.org/documentation/) - Composable capture, conversion, buffering, and streaming pipelines.

Image-quality checks worth collecting per camera:

- exposure, brightness, contrast, blur, focus, and saturation rate;
- dropped frames, decode errors, reconnects, and timestamp gaps;
- resolution, aspect ratio, frame rate, codec, and keyframe interval;
- lens obstruction, camera movement, scene change, and night/day state;
- a small diagnostic frame or quality summary attached to camera-health alerts.

For calibrated scenes, store the calibration version and camera pose with the
deployment. Re-run calibration after moving the camera, changing the lens, or
changing the region of interest.

## Recent Developments

Resources reviewed on 2027-01-02 for current model and deployment directions:

- [VGGT](https://github.com/facebookresearch/vggt) - Feed-forward estimation of camera parameters, depth, point maps, and 3D point tracks from images, with training code and COLMAP export. Check the license of the selected model checkpoint.
- [MapAnything](https://github.com/facebookresearch/map-anything) - Metric 3D reconstruction from images and optional calibration, poses, or depth, with training tools and COLMAP export. Check the separate licenses for the pretrained model variants.
- [MoGe-3](https://github.com/microsoft/MoGe) - Microsoft's monocular geometry model for metric point maps, depth, surface normals, and camera field of view, with pretrained weights and inference tools. MoGe-3 does not currently support macOS.
- [FoundationStereo](https://github.com/NVlabs/FoundationStereo) - NVIDIA's zero-shot stereo depth estimation with pretrained weights, point-cloud demos, and ONNX/TensorRT and Jetson instructions. Review the separate commercial-use options before deployment.
- [FreqFusion](https://github.com/Linwei-Chen/FreqFusion) - Frequency-aware feature fusion for dense image prediction, with a PyPI package released in December 2026.
- [Zero-Shot Vision Learners](https://github.com/liuwei1206/zeroshot-VL) - Evaluation code for depth estimation and segmentation using frozen image-editing models.
- [Metric6D](https://github.com/gaoxiang12/Metric6D) - CAD-conditioned 6D object pose estimation and video tracking for industrial and tabletop scenes.
- [VisualNeedle](https://github.com/Tencent-Hunyuan/VisualNeedle) - Benchmark and evaluation harness for finding visual evidence in information-dense images.
- [Plain Mask Transformer](https://github.com/tue-mps/pmt) - Official image and video segmentation code using a lightweight decoder with frozen vision encoders.
- [H2-DETR](https://github.com/Intellindust-AI-Lab/H2-DETR) - Real-time object detector using a hierarchical hybrid vision transformer, with an emphasis on small objects.
- [ZipDepth](https://github.com/fabiotosi92/ZipDepth) - Official ECCV 2026 implementation of lightweight zero-shot monocular depth estimation for edge devices and GPUs.
- [DIRA](https://github.com/microsoft/DIRA) - Microsoft research framework combining satellite imagery, vision-language agents, and active learning for Earth mapping.
- [ViTTT](https://github.com/LeapLabTHU/ViTTT) - Official CVPR 2026 repository for Vision Test-Time Training, targeting adaptable visual models with linear-complexity updates.
- [DepthART](https://github.com/xuefeng-cvr/DepthART) - Official ACMMM 2026 code for compact monocular depth estimation models designed for practical deployment.
- [Sparrow](https://github.com/Solenvo/sparrow) - Lightweight Apache 2.0 model for real-time object detection and instance segmentation with a 2.72M-parameter footprint.
- [VideoPkg](https://github.com/HKU-MMLab/VideoPkg) - Official implementation for small video agents that combine code-as-action, evidence grounding, and long-video understanding.
- [WeMM-Video](https://github.com/Tencent/WeMM-Video) - Official Tencent WeChat Vision repository for omni-modal video understanding and reasoning across audio, image, and text.
- [RemovalForcing](https://github.com/showlab/RemovalForcing) - Official AAAI 2027 implementation for video object and effect erasing using privileged on-policy distillation.
- [Edit2Perceive](https://github.com/showlab/Edit2Perceive) - Official CVPR 2026 implementation using image-editing diffusion models for dense perception tasks such as depth, surface normals, and interactive matting.
- [OpenCV 2026 Technical Committee](https://github.com/opencv/opencv/wiki/2026) - Official engineering notes covering OpenCV 5.1, ONNX coverage, backend work, hardware acceleration, and current computer-vision development priorities.
- [Xiaomi-Lens-0](https://github.com/xiaomi-research/xiaomi-lens-0) - Compact 4B multimodal model for pixel-level grounding, referring and reasoning segmentation, with released training code, weights, and LensBench evaluation data.
- [OpenEmbed](https://github.com/UCSC-VLAA/OpenEmbed) - Open multimodal embedding models for images, document pages, and image-text retrieval, with public training data, code, weights, and evaluation tools.
- [YOLO26 model documentation](https://docs.ultralytics.com/models/) - Current Ultralytics model family covering detection, segmentation, semantic segmentation, depth, classification, pose, and oriented bounding boxes, with export paths for edge deployment.
- [SAM 3](https://github.com/facebookresearch/sam3) - Promptable concept segmentation for images and video using text or visual examples. Check the repository license and access requirements before using it in a product.
- [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) - Image-to-3D reconstruction of object shape, texture, and layout, useful for inspection, simulation, and 3D asset workflows.
- [sam3.cpp](https://github.com/PABannier/sam3.cpp) - Portable C++ inference for SAM 2, SAM 3, and EdgeTAM with CPU and Apple Metal paths, quantized models, and video tracking.
- [RT-DETRv4](https://github.com/chengruchou/RT-DETRv4) - Real-time detection research direction using vision foundation models for distillation and improved detector performance.
- [D-FINE](https://github.com/Peterande/D-FINE) - Real-time DETR detector based on fine-grained distribution refinement, with an emphasis on localization quality without additional inference cost.
- [RF-DETR](https://github.com/roboflow/rf-detr) - Real-time transformer detector with training and deployment workflows for custom datasets. Review the model and weight licenses separately.
- [Open Edge Platform Geti](https://github.com/open-edge-platform/geti) - Local platform for creating, training, optimizing, and deploying computer vision models, including OpenVINO-based export and video pipelines.
- [GLEE](https://github.com/FoundationVision/GLEE) - General object foundation model for image and video tasks, including open-world detection, tracking, and segmentation.
- [MoE-ViE](https://github.com/facebookresearch/moe_vie) - Mixture-of-Experts vision encoder for efficient image and video understanding, with zero-shot classification and image/video-text retrieval evaluation.
- [Perception Models](https://github.com/facebookresearch/perception_models) - Open image, video, audio, and multimodal encoders, including spatial models for detection, depth estimation, and tracking.
- [MVLM](https://github.com/inha-vllab/MVLM) - Template-free video tracking guided by natural-language descriptions, with confidence-aware re-localization and CPU inference support.
- [CPUBone](https://github.com/altair199797/CPUBone) - CPU-efficient vision backbones designed for low-parallelism devices, with transfer to object detection and semantic segmentation.
- [Live Vision Cosmos Demo](https://github.com/NVIDIA-AI-IOT/live-vision-cosmos-demo) - NVIDIA Jetson demo for running compact vision-language models locally in real time, useful for evaluating practical edge-vision pipelines.
- [Computer Vision Engineering](https://github.com/usamahz/computer-vision-engineering) - Open learning path covering image formation, datasets, evaluation, detection, segmentation, video, 3D vision, VLMs, deployment, and robustness.
- [cosmo-edge](https://github.com/cosmo-wander-ai/cosmo-edge) - C++ edge AI engine for real-time video analytics and on-device vision-language models across Rockchip, Sophon, and x86 hardware, with reproducible benchmarks.
- [YOLO-Master](https://github.com/Tencent/YOLO-Master) - Official CVPR 2026 implementation combining mixture-of-experts and specialized Transformers for enhanced real-time object detection.
- [Computer Vision Skills](https://github.com/roboflow/computer-vision-skills) - Agent-ready skills for computer vision workflows, useful for connecting model, dataset, annotation, and inference operations to automated development tooling.
- [Ultralytics Inference](https://github.com/ultralytics/inference) - Native Rust inference runtime with OpenVINO IR support for detection, segmentation, pose, depth, classification, and oriented bounding boxes on Intel CPU, GPU, and NPU devices.
- [WeVisOne-VL](https://github.com/tencent/WeVisOne-VL) - Tencent vision-language model unifying detection, localization, counting, pointing, OCR, referring segmentation, and alpha matting with released weights and evaluation tools.
- [SeC](https://github.com/OpenIXCLab/SeC) - Concept-driven framework for complex video object segmentation, using progressive concept construction and vision-language representations.
- [VIRST](https://github.com/AIDASLab/VIRST) - Video-instructed reasoning assistant for spatiotemporal segmentation, with training and evaluation code for video-guided visual understanding.
- [QViC-MF](https://github.com/FujitsuResearch/QViC-MF) - Question-guided visual compression with memory feedback for preserving relevant information during long-term video understanding.
- [VidEoMT / LVMT](https://github.com/tue-mps/videomt) - Lightweight encoder-only transformers for online and long-term video segmentation built on frozen vision foundation model features.
- [VideoPrism](https://github.com/google-deepmind/videoprism) - Foundational visual encoder for video understanding, with released checkpoints and JAX/Flax utilities for adapting video representations to downstream tasks.
- [VOSR](https://github.com/cswry/VOSR) - Vision-only generative model for image super-resolution, with released training and inference code, pretrained checkpoints, and the ScreenSR benchmark.
- [SenseNova-Vision](https://github.com/OpenSenseNova/SenseNova-Vision) - Unified multimodal generation approach for computer vision, with released model resources and the SenseNova-Vision-Corpus-50M dataset for training and evaluation.
- [DriveVA](https://github.com/xiaomi-mlab/DriveVA) - Video action model for zero-shot driving, using motion and physical priors from video-generation backbones for unified video-trajectory prediction and longer rollouts.
- [SWIM](https://github.com/HumanMLLM/SWIM) - Vision-language model for fine-grained object understanding in video, with released research code for aligning visual and language representations.
- [SolarWM](https://github.com/Junchao-cs/SolarWM) - Open video world-model project for long-horizon scene generation, with releases focused on interactive generation, camera control, and preserving visual consistency over time.
- [NanoVSR](https://github.com/filippawlicki/nanovsr) - Real-time video super-resolution implementation for edge devices, with released PyTorch code and pretrained models for improving detail in constrained deployment pipelines.
- [Mage](https://github.com/microsoft/Mage) - Microsoft vision-language project for image and video understanding, including the Mage-VL model and the standalone Mage-ViT visual encoder.
- [Tempo](https://github.com/FeiElysia/Tempo) - Compact vision-language model for long-video understanding that uses query-aware cross-modal distillation to reduce the visual token budget, with released weights and training code.
- [World-from-Motion](https://github.com/GradientSpaces/World-from-Motion) - Dynamic 3D Gaussian reconstruction from monocular videos, combining motion-aware scene generation with view synthesis for reconstructing changing environments.
- [VITRA](https://github.com/microsoft/VITRA) - Vision-language-action model research for robotic manipulation, with video demonstrations, teleoperation data, and zero-shot 3D human hand action prediction.
- [HiSpatial](https://github.com/microsoft/HiSpatial) - Vision-language model for hierarchical 3D spatial understanding, with a released implementation and checkpoint for reasoning about spatial relationships in images.
- [CanViT](https://github.com/m2b3/CanViT) - Active-vision foundation model with reference code for pretraining, task specialization, and evaluation, plus a PyPI package and Apple Silicon inference support.
- [Wan-Alpha](https://github.com/WeChatCV/Wan-Alpha) - Video generation research project focused on high-quality transparent video, including released RGBA checkpoints and image-to-video support for compositing workflows.
- [Eagle](https://github.com/NVlabs/Eagle) - NVIDIA vision-language model family using data-centric training strategies, with released visual grounding work including LocateAnything.
- [TIPS](https://github.com/google-deepmind/tips) - Image-text encoders with spatially aware pretraining for general-purpose computer vision and multimodal applications, including the TIPSv2 release.
- [LagerNVS](https://github.com/facebookresearch/lagernvs) - Latent-geometry approach for fully neural, real-time novel-view synthesis from video, with released code and checkpoints for reconstructing and rendering dynamic scenes.
- [MetaDepth](https://github.com/facebookresearch/metadepth) - Official monocular-geometry foundation models for metric depth, 3D point maps, and surface normals, including the high-resolution HyDen model and checkpoints.
- [Click3R](https://github.com/UVA-Computer-Vision-Lab/click3r) - Interactive stereo 3D reconstruction that lets sparse correspondence clicks correct a feed-forward prediction, with released training code, weights, benchmark data, and demo.
- [VLM³](https://github.com/facebookresearch/VLM3) - Vision-language model research showing how standard VLMs can support metric depth, pixel correspondence, camera-pose estimation, and object-level 3D understanding without extra encoders.
- [WorldCrafter](https://github.com/TencentARC/WorldCrafter) - Camera-controlled video world model with implicit 3D-aware memory for consistent scene exploration across viewpoints and long horizons.
- [VFlash](https://github.com/NVlabs/Eagle) - NVIDIA's fast visual-planning release using Flash Primitive Decoding, extending the Eagle project toward efficient vision-language action planning.
- [WePocketModel](https://github.com/Tencent/WePocketModel) - Compact unified vision-language models for on-device multimodal applications, with 2B and 4B releases in Transformers and GGUF formats.
- [UniADet](https://github.com/gaobb/UniADet) - Language-free universal vision anomaly detection with released training, evaluation code, documentation, and pretrained weights for industrial inspection scenarios.
- [SANA-Robot](https://github.com/NVlabs/Sana) - Open robotics world-action model release connecting visual world modeling, controllable rendering, and action-oriented interaction for embodied systems.
- [Valen-Decision](https://github.com/Valen-Team/Valen) - Open multimodal decision models that answer visual questions with candidate probabilities and bounding boxes, with ONNX, GGUF, vLLM, and SGLang deployment paths.
- [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive) - Interactive 3D segmentation framework supporting points, scribbles, boxes, and lasso prompts across more than 120 diverse datasets.
- [PureDocBench](https://github.com/zhihengli-casia/PureDocBench) - Source-traceable benchmark for document parsing across clean, degraded, and real-world images, with refreshed ground truth and bounding-box corrections.
- [CodingDINO](https://github.com/Skywalker-yqz/CodingDINO) - Vision representation framework using code-based reconstruction and agentic reinforcement learning across 2D and 3D images and videos, with released source code.
- [ZoomLynx](https://github.com/Skywalker-yqz/ZoomLynx) - High-resolution visual reasoning agent with released inference, training, and evaluation code, using learned zoom decisions and evidence regions.
- [EmbodiVerse](https://github.com/MirroS-Lab/EmbodiVerse) - Open-world embodied AI benchmark with real-to-sim visual tasks, a released evaluation client, and physics-verified rollouts across diverse robot embodiments.
- [VLA Evaluation Harness](https://github.com/allenai/vla-evaluation-harness) - Reproducible framework for evaluating vision-language-action models across robot simulation benchmarks, with Docker-based runs and a rebuilt comparison leaderboard.
- [RadGB](https://github.com/RadGB/RadGB) - Joint radar-RGB driving video generation project with camera-radar alignment, scene conditioning, and evaluation for adverse weather and low-visibility perception.
- [docling.rs](https://github.com/docling-project/docling.rs) - Rust document-vision pipeline for PDFs, scans, Office files, OCR, layout analysis, and table extraction, with local static-binary and Python bindings.
- [Vision-Language Models for Edge Networks](https://arxiv.org/abs/2502.07855) - Survey of compression, quantization, distillation, hardware, privacy, and deployment constraints for VLMs at the edge.

When evaluating a new model, compare more than benchmark accuracy: measure latency on the target hardware, memory use, power draw, licensing, export stability, calibration, false-alert rate, and behavior under the actual camera conditions.

For a stronger shortlist, record the date reviewed, upstream repository, license,
supported hardware, model size, input resolution, and whether the project has a
working inference example. Treat benchmark numbers as directional until they
are reproduced on the target camera and hardware.

## Object Detection

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) - Popular YOLO package for object detection, segmentation, pose, classification, tracking, and export.
- [YOLOv5](https://github.com/ultralytics/yolov5) - Widely used YOLO implementation with a large ecosystem.
- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) - Anchor-free YOLO detector.
- [MMDetection](https://github.com/open-mmlab/mmdetection) - OpenMMLab object detection toolbox with many model families.
- [Detectron2](https://github.com/facebookresearch/detectron2) - Meta AI object detection and segmentation framework.
- [TensorFlow Object Detection API](https://github.com/tensorflow/models/tree/master/research/object_detection) - TensorFlow model zoo and detection training pipeline.
- [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection) - Detection toolbox from PaddlePaddle.
- [RT-DETR](https://github.com/lyuwenyu/RT-DETR) - Real-time detection transformer.
- [D-FINE](https://github.com/Peterande/D-FINE) - Detection foundation model for real-time object detection.
- [DETR](https://github.com/facebookresearch/detr) - End-to-end object detection with transformers. Repository is archived; still the reference implementation.
- [RF-DETR](https://github.com/roboflow/rf-detr) - Real-time detection transformer from Roboflow with a DINOv2 backbone.
- [YOLO-World](https://github.com/AILab-CVC/YOLO-World) - Real-time open-vocabulary detection based on YOLO.
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) - Open-set object detection with language prompts.
- [OWLv2](https://huggingface.co/docs/transformers/model_doc/owlv2) - Open-vocabulary object detection model in Transformers.
- [SAHI](https://github.com/obss/sahi) - Slicing aided hyper inference for small object detection in large images.
- [Roboflow Inference](https://github.com/roboflow/inference) - Self-hostable inference server and pipelines for vision models and streams.
- [Supervision](https://github.com/roboflow/supervision) - Reusable utilities for detections, annotations, tracking, zones, and counting.

## Segmentation

- [Segment Anything](https://github.com/facebookresearch/segment-anything) - Promptable image segmentation model.
- [Segment Anything 2](https://github.com/facebookresearch/sam2) - Segment Anything for images and videos.
- [Segment Anything 3](https://github.com/facebookresearch/sam3) - Promptable concept segmentation and tracking in images and videos.
- [DINOv2](https://github.com/facebookresearch/dinov2) - Self-supervised vision backbone for features, retrieval, and segmentation.
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) - Monocular depth estimation.
- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) - OpenMMLab semantic segmentation toolbox.
- [Detectron2](https://github.com/facebookresearch/detectron2) - Instance segmentation and panoptic segmentation.
- [Segmentation Models PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch) - PyTorch segmentation models with common encoders.
- [U-Net](https://arxiv.org/abs/1505.04597) - Foundational biomedical segmentation architecture.
- [Mask R-CNN](https://arxiv.org/abs/1703.06870) - Classic instance segmentation architecture.
- [YOLO segmentation](https://docs.ultralytics.com/tasks/segment/) - Instance segmentation using Ultralytics models.

## Tracking

- [ByteTrack](https://github.com/ifzhang/ByteTrack) - Multi-object tracking by associating almost every detection box.
- [BoT-SORT](https://github.com/NirAharon/BoT-SORT) - Robust multi-object tracker.
- [Deep SORT](https://github.com/nwojke/deep_sort) - Tracking-by-detection with deep appearance descriptors.
- [Norfair](https://github.com/tryolabs/norfair) - Lightweight Python multi-object tracking library.
- [MMTracking](https://github.com/open-mmlab/mmtracking) - OpenMMLab video perception and tracking toolbox.
- [OpenCV Tracking](https://docs.opencv.org/4.x/d9/df8/group__tracking.html) - Classical tracking algorithms in OpenCV.

## OCR and Document Vision

- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) - Open source OCR engine.
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) - Multilingual OCR toolkit.
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) - Ready-to-use OCR in Python.
- [docTR](https://github.com/mindee/doctr) - Document text detection and recognition.
- [TrOCR](https://huggingface.co/docs/transformers/model_doc/trocr) - Transformer OCR models.
- [LayoutParser](https://github.com/Layout-Parser/layout-parser) - Toolkit for document image analysis.
- [Donut](https://github.com/clovaai/donut) - OCR-free document understanding transformer.

## Pose, Face, and Human Analysis

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) - Cross-platform perception pipelines for pose, hands, face, and more.
- [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) - Real-time multi-person keypoint detection.
- [MMPose](https://github.com/open-mmlab/mmpose) - OpenMMLab pose estimation toolbox.
- [InsightFace](https://github.com/deepinsight/insightface) - 2D and 3D face analysis.
- [DeepFace](https://github.com/serengil/deepface) - Face recognition and facial attribute analysis.
- [face_recognition](https://github.com/ageitgey/face_recognition) - Simple face recognition API built on dlib.
- [YOLO pose](https://docs.ultralytics.com/tasks/pose/) - Pose estimation with Ultralytics models.

## Fire and Smoke Detection

Resources for wildfire detection, farm monitoring, environmental risk, cameras in rural areas, and early warning systems.

- [D-Fire Dataset](https://github.com/gaia-solutions-on-demand/DFireDataset) - Image dataset for fire and smoke object detection with more than 21,000 images.
- [FireNet](https://github.com/arpit-jadon/FireNet-LightWeight-Network-for-Fire-Detection) - Lightweight fire detection network.
- [YOLOv8 Fire and Smoke Detection](https://github.com/Abonia1/YOLOv8-Fire-and-Smoke-Detection) - Fire and smoke tracking and detection using YOLOv8.
- [Fire Detection topic on GitHub](https://github.com/topics/fire-detection) - Repositories tagged with fire detection.
- [Smoke Detection topic on GitHub](https://github.com/topics/smoke-detection) - Repositories tagged with smoke detection.
- [Forest Fire Detection topic on GitHub](https://github.com/topics/forest-fire-detection) - Repositories tagged with forest fire detection.
- [Wildfire Detection topic on GitHub](https://github.com/topics/wildfire-detection) - Repositories tagged with wildfire detection.
- [Fire-Smoke-Dataset](https://github.com/DeepQuestAI/Fire-Smoke-Dataset) - Image dataset for training fire and smoke detection models.
- [HPWREN Cameras](https://hpwren.ucsd.edu/cameras/) - Public camera network used in wildfire research and monitoring.
- [AlertWildfire](https://www.alertwildfire.org/) - Wildfire camera network and situational awareness system.

Practical notes for fire and smoke systems:

- Use video clips, not only still images. Smoke evolves over time.
- Include negative samples: clouds, fog, dust, sunlight, soil, shadows, machinery, and camera glare.
- Separate `fire`, `smoke`, and `smoke-like` labels when possible.
- Track false positives by camera, time of day, weather, crop type, and lens condition.
- Add confidence thresholds by zone. A camera pointed at a road needs different thresholds from a camera pointed at dry pasture.
- Keep human review in the loop for alarms that trigger operational response.

## Agriculture, Environment, and Remote Monitoring

- [PlantCV](https://github.com/danforthcenter/plantcv) - Image analysis software for plant phenotyping.
- [AgML](https://github.com/Project-AgML/AgML) - Agricultural machine learning datasets and tools.
- [DeepForest](https://github.com/weecology/DeepForest) - Tree crown detection from aerial imagery.
- [TorchGeo](https://github.com/microsoft/torchgeo) - Geospatial datasets and models for PyTorch.
- [Raster Vision](https://github.com/azavea/raster-vision) - Framework for deep learning on satellite and aerial imagery.
- [GeoPandas](https://github.com/geopandas/geopandas) - Geospatial data analysis in Python.
- [QGIS](https://github.com/qgis/QGIS) - Open source geographic information system.
- [OpenDroneMap](https://github.com/OpenDroneMap/ODM) - Drone mapping and photogrammetry.
- [Sentinel Hub](https://www.sentinel-hub.com/) - Satellite imagery API and tooling.
- [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) - Fire Information for Resource Management System.

## Industrial Machine Vision

- [HALCON](https://www.mvtec.com/products/halcon) - Commercial machine vision software for industrial inspection.
- [Cognex VisionPro](https://www.cognex.com/products/machine-vision/vision-software/visionpro-software) - Industrial vision software.
- [Basler pylon SDK](https://www.baslerweb.com/en/software/pylon/) - Camera SDK for Basler industrial cameras.
- [FLIR Spinnaker SDK](https://www.flir.com/products/spinnaker-sdk/) - Camera SDK for FLIR/Teledyne cameras.
- [GenICam](https://www.emva.org/standards-technology/genicam/) - Generic programming interface for machine vision cameras.
- [Aravis](https://github.com/AravisProject/aravis) - Vision library for GenICam cameras.
- [OpenPnP](https://github.com/openpnp/openpnp) - Open source SMT pick-and-place software with machine vision components.
- [Anomalib](https://github.com/open-edge-platform/anomalib) - Anomaly detection library for visual inspection when defect samples are scarce.
- [Open3D](https://github.com/isl-org/Open3D) - 3D data processing for point clouds, meshes, and RGB-D.
- [PCL](https://github.com/PointCloudLibrary/pcl) - Point Cloud Library for 3D perception.
- [OpenCV Calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html) - Camera calibration basics.

## 3D Vision and Robotics

Use 3D tools when image appearance alone is not enough, such as for depth,
object pose, spatial measurement, manipulation, and robot perception.

- [Open3D](https://github.com/isl-org/Open3D) - Modern library for point clouds, RGB-D data, 3D reconstruction, registration, visualization, and geometry processing.
- [PyTorch3D](https://github.com/facebookresearch/pytorch3d) - Reusable PyTorch components for 3D data, differentiable rendering, meshes, point clouds, and camera geometry.
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) - Framework for robot learning with physics simulation, synthetic perception data, and GPU-accelerated environments.

Practical 3D evaluation notes:

- Record the depth sensor, calibration version, coordinate frame, and units with every result.
- Validate depth quality under reflective, transparent, low-light, and outdoor conditions.
- Measure pose or reconstruction error separately from 2D detection accuracy.
- Test synchronization between RGB, depth, IMU, and robot state before tuning the model.
- Compare simulation results with real sensor data and keep a real-world holdout set.

## Visual Anomaly Detection

Visual anomaly detection is useful when defective examples are rare, expensive,
or constantly changing. In many inspection systems, training mostly on normal
examples can be more practical than maintaining a complete defect taxonomy.

- [Anomalib](https://github.com/open-edge-platform/anomalib) - Open source library for anomaly detection with experiment management, modern algorithms, and edge inference support.
- [PatchCore Inspection](https://github.com/amazon-science/patchcore-inspection) - Reference implementation of PatchCore for industrial anomaly detection and localization.
- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) - Industrial anomaly detection benchmark with normal and defective images, pixel-level annotations, and multiple object and texture categories.
- [SPot-the-Difference](https://github.com/amazon-science/spot-diff) - Self-supervised pre-training and anomaly detection research for image-level and pixel-level industrial inspection.

Practical evaluation notes:

- Separate image-level detection from pixel-level localization; report both when the system guides inspection.
- Keep a defect-free validation split and a real-world holdout containing lighting, camera, material, and pose changes.
- Measure false alarms per inspected item or camera-hour, not only AUROC.
- Test whether the model detects the defect itself instead of shortcuts such as background, fixture, or illumination.
- Set an escalation policy for uncertain samples so operators can review new defect types and feed them back into the dataset.

## Datasets

- [COCO](https://cocodataset.org/) - Common Objects in Context dataset for detection, segmentation, and captioning.
- [Open Images](https://storage.googleapis.com/openimages/web/index.html) - Large-scale image dataset with labels, boxes, and segmentation masks.
- [ImageNet](https://www.image-net.org/) - Large-scale image classification dataset.
- [Visual Genome](https://homes.cs.washington.edu/~ranjay/visualgenome/) - Dense annotations for objects, attributes, and relationships.
- [KITTI](https://www.cvlibs.net/datasets/kitti/) - Autonomous driving vision benchmark.
- [Cityscapes](https://www.cityscapes-dataset.com/) - Urban scene understanding dataset.
- [BDD100K](https://www.bdd100k.com/) - Driving dataset with images, video, detection, lane, and segmentation labels.
- [Mapillary Vistas](https://www.mapillary.com/dataset/vistas) - Street-level semantic segmentation dataset.
- [Roboflow Universe](https://universe.roboflow.com/) - Public computer vision datasets across many domains.
- [Kaggle Datasets](https://www.kaggle.com/datasets) - Public datasets for image classification, detection, and segmentation.
- [Hugging Face Datasets](https://huggingface.co/datasets?modality=modality:image) - Image datasets hosted on Hugging Face.
- [Papers With Code Datasets](https://paperswithcode.com/datasets) - Dataset index connected to papers and benchmarks.

## Synthetic Data and Simulation

Synthetic data is useful for rare, dangerous, expensive, or difficult-to-label
scenarios. It should complement real images rather than replace validation on
the cameras and environments where the model will operate.

- [BlenderProc](https://github.com/DLR-RM/BlenderProc) - Procedural Blender pipeline for photorealistic training images, depth, normals, segmentation, and COCO or BOP annotations.
- [Kubric](https://github.com/google-research/kubric) - Python framework for synthetic image and video datasets with ground truth such as instance segmentation, optical flow, and depth.
- [Omniverse Replicator](https://docs.omniverse.nvidia.com/kit/docs/omni_replicator/latest/index.html) - NVIDIA framework for custom synthetic-data pipelines with randomizers, annotators, writers, and physically based scenes.
- [Isaac Sim](https://github.com/isaac-sim/IsaacSim) - Robotics simulation platform that can use Replicator for synthetic perception data and testing.

Practical synthetic-data workflow:

1. Identify a real-world gap, such as smoke at night, glare, occlusion, or a
   rare industrial defect.
2. Generate varied scenes and annotations, changing lighting, camera pose,
   materials, weather, scale, and background.
3. Mix synthetic and real samples while keeping a real-only holdout set.
4. Compare performance by scenario and inspect whether synthetic artifacts
   are being used as shortcuts by the model.
5. Validate the final exported model on real footage before deployment.

## Annotation Tools

- [CVAT](https://github.com/cvat-ai/cvat) - Open source annotation tool for images and videos.
- [Label Studio](https://github.com/HumanSignal/label-studio) - Multi-modal data labeling platform.
- [LabelImg](https://github.com/HumanSignal/labelImg) - Simple graphical image annotation tool. Archived; Label Studio is the suggested successor.
- [Labelme](https://github.com/wkentaro/labelme) - Polygon annotation tool.
- [Roboflow Annotate](https://roboflow.com/annotate) - Hosted annotation and dataset workflow.
- [VGG Image Annotator](https://www.robots.ox.ac.uk/~vgg/software/via/) - Lightweight browser-based annotation tool.
- [makesense.ai](https://www.makesense.ai/) - Free online image annotation tool.
- [Supervisely](https://supervisely.com/) - Computer vision platform for annotation, training, and deployment.
- [Encord](https://encord.com/) - Data platform for annotation and model evaluation.
- [Dataloop](https://dataloop.ai/) - Data management and annotation platform.

## Dataset Management and Data Quality

- [FiftyOne](https://github.com/voxel51/fiftyone) - Dataset visualization, curation, evaluation, and error analysis.
- [Cleanlab](https://github.com/cleanlab/cleanlab) - Find label errors and improve dataset quality.
- [Lightly](https://github.com/lightly-ai/lightly) - Data curation and active learning for computer vision.
- [DVC](https://github.com/iterative/dvc) - Version control for data and ML pipelines; also usable for pipeline versioning.
- [LakeFS](https://github.com/treeverse/lakeFS) - Data lake version control.
- [Datumaro](https://github.com/open-edge-platform/datumaro) - Dataset management, conversion, and transformation.
- [FiftyOne Brain](https://docs.voxel51.com/user_guide/brain.html) - Similarity, uniqueness, and mistake analysis.
- [Roboflow](https://roboflow.com/) - Dataset hosting, conversion, augmentation, and deployment workflows.

## Reproducible Vision Experiments

Vision results are difficult to compare when the data split, preprocessing,
runtime, or threshold changes silently. Keep a small experiment manifest with
every training, evaluation, and deployment candidate.

Record at least:

- dataset name, version, split strategy, class definitions, and label policy;
- source-camera or location groups used for train, validation, and holdout;
- model repository, commit or release, checkpoint hash, and export format;
- image size, preprocessing, augmentation, confidence threshold, and NMS settings;
- Python, CUDA, driver, runtime, and hardware versions;
- random seeds, batch size, precision, number of workers, and evaluation command;
- quality metrics, latency metrics, resource use, and known failure scenarios;
- reviewer, date, approval status, and the artifact location.

A useful minimum artifact set is:

```text
experiments/<name>/
  manifest.yaml
  metrics.json
  confusion-matrix.png
  examples/false-positive-*.jpg
  examples/false-negative-*.jpg
  model.sha256
```

Never compare two models only from screenshots or a single aggregate score.
Keep the holdout data unchanged, publish the exact evaluation command, and
include representative failure examples so another person can reproduce the
decision.

## Training Frameworks

- [PyTorch](https://github.com/pytorch/pytorch) - Deep learning framework widely used in research and production.
- [TensorFlow](https://github.com/tensorflow/tensorflow) - Deep learning framework with training and deployment ecosystem.
- [Keras](https://github.com/keras-team/keras) - High-level deep learning API.
- [PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning) - Structured PyTorch training.
- [Hugging Face Transformers](https://github.com/huggingface/transformers) - Vision transformers, multimodal models, and training utilities.
- [Hugging Face Accelerate](https://github.com/huggingface/accelerate) - Distributed and mixed-precision training.
- [OpenMMLab](https://github.com/open-mmlab) - Ecosystem for detection, segmentation, pose, tracking, and deployment.
- [Ultralytics](https://github.com/ultralytics/ultralytics) - End-to-end YOLO training, validation, prediction, export, and tracking.
- [timm](https://github.com/huggingface/pytorch-image-models) - Large collection of PyTorch image models.
- [NVIDIA TAO Toolkit](https://developer.nvidia.com/tao-toolkit) - Transfer learning toolkit for vision models.

## Experiment Tracking and MLOps

- [MLflow](https://github.com/mlflow/mlflow) - Experiment tracking, model registry, and deployment workflows.
- [Weights & Biases](https://wandb.ai/) - Experiment tracking and model monitoring.
- [ClearML](https://github.com/clearml/clearml) - Experiment management, orchestration, and data management.
- [Kubeflow](https://github.com/kubeflow/kubeflow) - ML workflows on Kubernetes.
- [Metaflow](https://github.com/Netflix/metaflow) - Human-friendly ML workflows.
- [ZenML](https://github.com/zenml-io/zenml) - MLOps framework for pipelines.
- [BentoML](https://github.com/bentoml/BentoML) - Model serving framework.
- [Seldon Core](https://github.com/SeldonIO/seldon-core) - Model deployment on Kubernetes.
- [KServe](https://github.com/kserve/kserve) - Kubernetes model serving.

## Model Evaluation

- [COCO API](https://github.com/cocodataset/cocoapi) - Standard metrics for detection and segmentation.
- [TorchMetrics](https://github.com/Lightning-AI/torchmetrics) - Metrics for PyTorch and Lightning.
- [FiftyOne Evaluation](https://docs.voxel51.com/user_guide/evaluation.html) - Visual model evaluation and failure analysis.
- [Supervision Metrics](https://supervision.roboflow.com/) - Utilities for detections and analysis.
- [pycocotools](https://github.com/ppwwyyxx/cocoapi) - Maintained COCO API fork.
- [mean-average-precision](https://github.com/bes-dev/mean_average_precision) - mAP implementation for object detection.

Production evaluation checklist:

- Track false positives and false negatives separately.
- Evaluate by camera, scene, lighting, weather, and time of day.
- Save low-confidence and high-impact examples for review.
- Use a holdout set that reflects real deployment cameras.
- Measure latency, throughput, memory, and dropped frames, not only mAP.

## Model Formats and Conversion

- [ONNX](https://github.com/onnx/onnx) - Open Neural Network Exchange model format.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) - Cross-platform inference runtime for ONNX models.
- [TensorRT](https://developer.nvidia.com/tensorrt) - NVIDIA SDK for optimized deep learning inference.
- [OpenVINO](https://github.com/openvinotoolkit/openvino) - Intel toolkit for optimized model inference.
- [TensorFlow Lite](https://www.tensorflow.org/lite) - Lightweight inference for mobile and edge devices.
- [Core ML Tools](https://github.com/apple/coremltools) - Convert models for Apple platforms.
- [NCNN](https://github.com/Tencent/ncnn) - High-performance neural network inference framework for mobile.
- [MNN](https://github.com/alibaba/MNN) - Lightweight deep learning framework.
- [TVM](https://github.com/apache/tvm) - Deep learning compiler stack.
- [Open Neural Network Compiler](https://github.com/onnx/onnx-mlir) - ONNX-MLIR compiler.

## Inference Runtimes

- [Triton Inference Server](https://github.com/triton-inference-server/server) - NVIDIA inference server supporting multiple backends.
- [NVIDIA DeepStream](https://developer.nvidia.com/deepstream-sdk) - Streaming analytics SDK for video AI.
- [OpenVINO Runtime](https://docs.openvino.ai/) - Runtime for Intel CPUs, GPUs, VPUs, and edge hardware.
- [ONNX Runtime](https://onnxruntime.ai/) - ONNX inference across CPU, GPU, mobile, and edge.
- [TensorFlow Serving](https://github.com/tensorflow/serving) - Serving system for TensorFlow models.
- [TorchServe](https://github.com/pytorch/serve) - Serving PyTorch models. Repository is archived.
- [OpenCV DNN](https://docs.opencv.org/4.x/d2/d58/tutorial_table_of_content_dnn.html) - Inference using OpenCV's DNN module.
- [NVIDIA Jetson Inference](https://github.com/dusty-nv/jetson-inference) - Deep learning inference and training demos for Jetson.

## Edge AI Hardware

- [NVIDIA Jetson](https://developer.nvidia.com/embedded-computing) - Edge AI platform for accelerated vision applications.
- [Raspberry Pi](https://www.raspberrypi.com/) - Low-cost single-board computers for camera and edge experiments.
- [Google Coral](https://coral.ai/) - Edge TPU hardware for efficient inference.
- [Intel Neural Compute Stick](https://www.intel.com/content/www/us/en/developer/tools/neural-compute-stick/overview.html) - USB VPU accelerator.
- [Luxonis OAK](https://github.com/luxonis/depthai) - DepthAI cameras with onboard AI.
- [Hailo](https://hailo.ai/) - AI accelerators for edge devices.
- [Sony Spresense](https://developer.sony.com/spresense/) - Low-power board for edge sensing.
- [ESP32-CAM](https://www.espressif.com/en/products/socs/esp32) - Low-cost microcontroller camera platform.
- [Seeed Studio reComputer](https://www.seeedstudio.com/tag/nvidia.html) - Jetson-based edge AI systems.

## Video Analytics and Streaming

- [GStreamer](https://gstreamer.freedesktop.org/) - Multimedia framework for video pipelines.
- [FFmpeg](https://github.com/FFmpeg/FFmpeg) - Video processing, transcoding, and streaming.
- [MediaMTX](https://github.com/bluenviron/mediamtx) - RTSP, RTMP, WebRTC, and HLS media server.
- [Frigate](https://github.com/blakeblackshear/frigate) - NVR with real-time object detection.
- [ZoneMinder](https://github.com/ZoneMinder/zoneminder) - Open source video surveillance software.
- [Shinobi](https://gitlab.com/Shinobi-Systems/Shinobi) - CCTV and NVR platform.
- [WebRTC](https://webrtc.org/) - Real-time browser video transport.
- [RTSP](https://en.wikipedia.org/wiki/Real_Time_Streaming_Protocol) - Common IP camera streaming protocol.
- [SRS](https://github.com/ossrs/srs) - Simple Realtime Server for streaming.

## Temporal Event Reasoning

A detector produces observations per frame, but an operational system usually
needs to decide whether a sustained event happened. Temporal logic can reduce
alerts caused by one bad frame, compression artifacts, reflections, or brief
occlusions.

Useful building blocks:

- **Persistence:** require a class to be present for a minimum number of frames
  or seconds before opening an event.
- **Hysteresis:** use a higher threshold to open an alert and a lower threshold
  to close it, preventing rapid state changes near the decision boundary.
- **Temporal smoothing:** aggregate confidence with a moving average, median,
  or exponential decay instead of trusting one frame.
- **Track continuity:** associate detections with a track and require stable
  position, size, or direction before applying a rule.
- **Cooldown and deduplication:** avoid sending repeated notifications for the
  same event while preserving the full event timeline.
- **Evidence windows:** retain frames before and after the trigger so an
  operator can verify what happened.
- **State machines:** model transitions such as `clear -> suspected ->
  confirmed -> recovered` and record why each transition occurred.

For every temporal rule, document the sampling rate, minimum duration, opening
and closing thresholds, cooldown, missing-frame behavior, and test scenarios.
Test both persistent events and near-misses such as a brief smoke-like shadow,
a person crossing the scene, or a single corrupted frame.

## Deployment Patterns

- Camera to edge device to alerting API.
- RTSP camera to GStreamer or FFmpeg pipeline to inference runtime.
- Edge inference with local queue and cloud synchronization.
- Batch image processing for drone, satellite, or inspection imagery.
- Human-in-the-loop review dashboard for high-impact alerts.
- Model service behind REST or gRPC with async worker queues.
- Multi-camera deployment with per-camera thresholds and health checks.
- Kubernetes deployment for centralized inference.
- Offline-first deployment for rural areas with unstable connectivity.

## Edge Deployment Decision Guide

Choose the deployment shape from the operating constraints, not only from the
model benchmark:

| Constraint | Starting point | Important safeguards |
| --- | --- | --- |
| CPU-only or low-power device | OpenCV DNN, ONNX Runtime, or OpenVINO with a small model | Quantize, reduce input size, and measure thermal throttling. |
| NVIDIA GPU or Jetson | TensorRT or an optimized vendor runtime | Pin CUDA/runtime versions and monitor GPU memory and temperature. |
| Intel edge hardware | OpenVINO with CPU, GPU, or VPU targets | Benchmark each target and verify the exported operators. |
| Apple Silicon | Core ML, Metal, or a portable C++ runtime | Test memory pressure and sustained performance, not only a short demo. |
| Intermittent connectivity | Local inference, durable queue, and delayed synchronization | Make alerts idempotent and expose camera, queue, and disk health. |
| Many centralized cameras | Inference service behind a queue or stream gateway | Apply backpressure, per-camera limits, and graceful reconnects. |

Before choosing a runtime, answer:

- Can the model be exported without changing its predictions materially?
- What is the maximum acceptable alert delay for this use case?
- Does the device have enough storage for clips, logs, and rollback artifacts?
- What happens when the camera, network, model service, or alert provider fails?
- Can an operator inspect the input frame and model version behind every alert?

Example fire/smoke production architecture:

```text
IP cameras / rural towers
        |
        v
RTSP ingest -> frame sampler -> detection model -> temporal smoothing
        |                              |
        |                              v
        |                       event confidence
        v                              |
camera health                    alert rules
        |                              |
        v                              v
monitoring dashboard       WhatsApp/SMS/email/radio workflow
        |
        v
logs, clips, false positive review, retraining dataset
```

## Production Readiness Checklist

Use this checklist before moving a machine vision pipeline from a demo to a
production camera or edge device:

- **Define the decision:** document the classes, confidence thresholds, alert
  cooldowns, and which cases require human confirmation.
- **Validate representative data:** test day/night, rain, fog, glare, camera
  movement, occlusion, seasonal changes, and the actual camera placement.
- **Measure the pipeline:** record end-to-end latency, throughput, dropped
  frames, reconnects, and resource usage rather than model accuracy alone.
- **Handle degraded operation:** define behavior for a disconnected camera,
  full disk, unavailable model service, stale frames, and loss of upstream
  connectivity.
- **Keep evidence traceable:** retain model, dataset, configuration, and
  deployment versions with each alert and review false positives and false
  negatives regularly.
- **Test alert delivery:** verify retries, deduplication, escalation, and a
  clear recovery path before relying on the system for safety decisions.
- **Plan updates and rollback:** stage model or threshold changes, compare
  them against a fixed evaluation set, and keep the previous deployment ready
  to restore.

## Monitoring Production Vision Systems

- [Prometheus](https://github.com/prometheus/prometheus) - Metrics collection and alerting.
- [Grafana](https://github.com/grafana/grafana) - Dashboards and observability.
- [Zabbix](https://www.zabbix.com/) - Infrastructure and service monitoring.
- [OpenTelemetry](https://opentelemetry.io/) - Observability standard for traces, metrics, and logs.
- [Loki](https://github.com/grafana/loki) - Log aggregation.
- [Sentry](https://github.com/getsentry/sentry) - Error tracking.
- [Evidently AI](https://github.com/evidentlyai/evidently) - ML monitoring and data drift checks.
- [WhyLabs](https://whylabs.ai/) - ML observability platform.

Useful metrics:

- Camera online/offline state.
- Frames per second received.
- Frames per second processed.
- Inference latency p50, p95, p99.
- Model confidence distribution.
- Alert count by camera and class.
- False positive and false negative review counts.
- Dropped frames and reconnect attempts.
- Disk usage for video clips.
- Temperature, CPU, GPU, RAM, and power status on edge devices.

## Security, Privacy, and Responsible AI

- [OWASP Machine Learning Security Top 10](https://owasp.org/www-project-machine-learning-security-top-ten/) - Security risks for ML systems.
- [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework) - AI risk management guidance.
- [Model Cards](https://modelcards.withgoogle.com/about) - Documentation approach for model behavior and limits.
- [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) - Dataset documentation practice.
- [Adversarial Robustness Toolbox](https://github.com/Trusted-AI/adversarial-robustness-toolbox) - Tools for adversarial ML robustness.

Responsible deployment checklist:

- Document what the model can and cannot detect.
- Keep humans in the loop for safety-critical decisions.
- Store only the video clips needed for verification and improvement.
- Avoid face/person identification unless it is required and legally approved.
- Record model versions, dataset versions, and alert rules.
- Test under local weather, lighting, camera angle, and connectivity conditions.

## Useful Awesome Lists

- [awesome-computer-vision](https://github.com/jbhuang0604/awesome-computer-vision) - Broad computer vision resource list.
- [awesome-deep-vision](https://github.com/kjw0612/awesome-deep-vision) - Deep learning for computer vision resources.
- [awesome-object-detection](https://github.com/amusi/awesome-object-detection) - Object detection papers and resources.
- [awesome-semantic-segmentation](https://github.com/mrgloom/awesome-semantic-segmentation) - Semantic segmentation resources.
- [awesome-visual-transformer](https://github.com/dk-liang/Awesome-Visual-Transformer) - Vision transformer resources.
- [awesome-edge-ai](https://github.com/wangxb96/Awesome-EdgeAI) - Edge AI resources.
- [awesome-mlops](https://github.com/visenger/awesome-mlops) - MLOps resources.
- [awesome-production-machine-learning](https://github.com/EthicalML/awesome-production-machine-learning) - Production ML resources.
- [awesome-opencv](https://github.com/italojs/awesome-opencv) - OpenCV resources.

## Contributing

Contributions are welcome. Good additions should be useful for people building real computer vision or machine vision systems.

Before adding a link, check:

- Is the project active or still useful?
- Does it solve a real computer vision problem?
- Is the upstream link, license, and installation path still valid?
- Does the entry explain the practical use case instead of only repeating the project name?
- Were model size, hardware requirements, and access restrictions checked?
- Is the description clear and neutral?
- Is it open source, documented, or widely used?
- Would it help someone building, deploying, monitoring, or maintaining a vision system?

Suggested format:

```markdown
- [Project Name](https://example.com) - One short sentence explaining why it matters.
```

## Maintainer

Maintained by [Marcos Max](https://github.com/mmaxjr), DevOps and infrastructure engineer working with automation, monitoring, networking, Python, and production computer vision for smoke and fire detection in Brazilian farms.

If this list helps your work, consider supporting it through [GitHub Sponsors](https://github.com/sponsors/mmaxjr).
