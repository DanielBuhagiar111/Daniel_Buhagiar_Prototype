# Hybrid Gait Analysis Prototype

This repository contains the prototype implementation developed for the thesis project:

**Development and Evaluation of an Accessible Hybrid Smartphone-Sensor and Computer-Vision-Based Gait Analysis System**

The prototype combines a desktop computer-vision gait-analysis system with an Android smartphone sensor application. The system was designed to investigate whether consumer-grade hardware, specifically a standard webcam and a smartphone inertial measurement unit, can be used to support accessible gait-analysis experiments outside a specialised motion-analysis laboratory.

## Overview

The system consists of two main components:

1. A desktop application for webcam-based gait analysis, pose/keypoint processing, metric calculation, feedback generation, and Firebase communication.
2. An Android mobile application for smartphone accelerometer and gyroscope data collection during walking trials.

The desktop and mobile components communicate through Firebase Firestore. During a walking trial, the mobile app collects inertial sensor data while the desktop component processes webcam-based movement data. The outputs are then used to calculate and compare camera-based, sensor-based, and hybrid gait metrics.

The project was developed as an academic prototype for evaluating the feasibility of an accessible hybrid gait-analysis workflow.

## Program Screenshots

### Mobile Application

The Android mobile application is used to start the smartphone IMU recording once the desktop system is ready. During a walking trial, it collects accelerometer and gyroscope data and uploads the recorded sensor data to Firebase Firestore for later retrieval by the desktop application.

<img src="Program_Example_Images/Mobile_App.jpg" alt="Mobile application screenshot" width="250">

### Desktop Application

The desktop application is used to start the webcam-based recording once the phone is ready. It processes the camera data, retrieves the smartphone IMU data from Firebase Firestore, generates gait metrics and user feedback, and can display previous measurement results, as shown below.

![Desktop application screenshot](Program_Example_Images/Desktop_App.png)

## Repository Structure

```text
Prototype/
├── Gait_Analysis_Desktop_App/
│   ├── project/
│   │   ├── analysis/
│   │   ├── data/
│   │   ├── Figures/
│   │   ├── outputs/
│   │   └── pipeline/
│   ├── models/
│   ├── easy_VITPose/
│   ├── env/
│   └── serviceAccountKey.json
├── Gait_Analysis_Mobile_App/
│   ├── app/
│   ├── gradle/
│   ├── build.gradle.kts
│   ├── settings.gradle.kts
│   ├── gradlew
│   └── gradlew.bat
├── requirements-analysis.txt
├── requirements-vitpose.txt
├── README.md
└── .gitignore
```

## Setup Notes

Some files are intentionally not included in this repository because they are too large, machine-specific, private, or ethically sensitive. These files must be added locally before running the full prototype.

## Required Model Files

The following model files are not included in the repository because they are too large for GitHub:

```text
Gait_Analysis_Desktop_App/models/vitpose-b-coco_25.pth
Gait_Analysis_Desktop_App/models/yolov8s.pt
```

Both files can be downloaded from:

```text
https://huggingface.co/JunkyByte/easy_ViTPose
```

After downloading them, place them inside:

```text
Gait_Analysis_Desktop_App/models/
```

The expected structure is:

```text
Gait_Analysis_Desktop_App/
└── models/
    ├── vitpose-b-coco_25.pth
    └── yolov8s.pt
```

## Python Environment Setup

The desktop application uses two separate Python environments:

1. `analysis_env` for the result-analysis notebooks.
2. `vitpose_env` for the pose-estimation and processing pipeline.

The actual environment folders are not included in the repository because virtual environments are machine-specific. They can be recreated using the provided requirements files.

## Analysis Environment

From the `Prototype/` root folder, create and activate the analysis environment:

```bash
python -m venv Gait_Analysis_Desktop_App/env/analysis_env
Gait_Analysis_Desktop_App\env\analysis_env\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements-analysis.txt
```

This environment is used for the notebooks in:

```text
Gait_Analysis_Desktop_App/project/analysis/
```

To deactivate the environment:

```bash
deactivate
```

## ViTPose / Processing Environment

From the `Prototype/` root folder, create and activate the ViTPose processing environment:

```bash
python -m venv Gait_Analysis_Desktop_App/env/vitpose_env
Gait_Analysis_Desktop_App\env\vitpose_env\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements-vitpose.txt
```

This environment is used for the processing scripts in:

```text
Gait_Analysis_Desktop_App/project/pipeline/
```

To deactivate the environment:

```bash
deactivate
```

## Firebase Configuration Files

The Firebase configuration files are not included in this repository.

For the desktop app, add the Firebase Admin SDK service account key here:

```text
Gait_Analysis_Desktop_App/serviceAccountKey.json
```

For the Android app, add the Firebase configuration file here:

```text
Gait_Analysis_Mobile_App/app/google-services.json
```

These files must remain private and should not be uploaded to GitHub.