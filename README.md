
<div align="center">

# CueIn

### Interactive ASL Learning and Practice Assistant

**Learn. Practice. Receive Feedback. Improve.**

🏆 **FIRST PLACE — BEST SENIOR DESIGN PROJECT**

**2026 Fall CS SHOWCASE | Georgia State University**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Computer_Vision-4285F4?style=for-the-badge)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

![Status](https://img.shields.io/badge/Status-Functional_Research_Prototype-success)
![Capstone](https://img.shields.io/badge/Capstone-II_Coming_Spring_2027-blue)

An interactive American Sign Language learning platform powered by computer vision, machine learning, and webcam-based recognition.

</div>

---

## Application Preview

CueIn provides a unified learning and practice environment where users can explore beginner ASL vocabulary, access instructional resources, and practice signs through webcam-based recognition.

### Interactive Learning Dashboard

![CueIn Homepage](docs/screenshots/homepage.png)

*CueIn's learning dashboard featuring five supported beginner ASL signs.*

### Learning and Live Practice Studio

![CueIn Learning and Practice Interface](docs/screenshots/learning-interface.png)

*The interactive learning environment combines instructional resources, webcam-based practice, and AI-powered recognition feedback within a single interface.*

---

## Project Highlights

| Achievement | Result |
|---|---:|
| Hybrid Recognition Accuracy — Offline LOSO | **95.65%** |
| Balanced Accuracy — Offline LOSO | **96.67%** |
| Improvement Over KNN Baseline | **+8.70 percentage points** |
| Accuracy Among Accepted Calibration Predictions | **100%** |
| Uncertainty Rejection Coverage | **86.96%** |
| Initial Recorded Webcam Accuracy | **90.67%** |
| Team Members Involved in Webcam Testing | **6** |
| Supported ASL Signs | **5** |

*Offline results are based on exploratory evaluation of 23 signing samples from 10 unique signers. Webcam accuracy reflects 75 recorded attempts, supplemented by functional testing across all six team members.*

> CueIn received First Place for Best Senior Design Project at Georgia State University's 2026 Fall CS SHOWCASE, recognizing the team's work in developing an interactive ASL learning and practice assistant.

---

## Table of Contents

- [Application Preview](#application-preview)
- [Project Highlights](#project-highlights)
- [Overview](#overview)
- [The Problem](#the-problem)
- [Our Solution](#our-solution)
- [Key Features](#key-features)
- [How CueIn Works](#how-cuein-works)
- [Supported ASL Vocabulary](#supported-asl-vocabulary)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Research Objective](#research-objective)
- [Dataset](#dataset)
- [Landmark Preprocessing](#landmark-preprocessing)
- [Machine Learning Approach](#machine-learning-approach)
- [Evaluation Methodology](#evaluation-methodology)
- [Experimental Results](#experimental-results)
- [Research Visualizations](#research-visualizations)
- [Research Poster](#research-poster)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [API Documentation](#api-documentation)
- [Current Scope](#current-scope)
- [Capstone II Development Roadmap](#capstone-ii-development-roadmap)
- [Team](#team)
- [Acknowledgments](#acknowledgments)
- [Dataset Usage and Attribution](#dataset-usage-and-attribution)
- [References](#references)

---

## Overview

CueIn is an interactive American Sign Language (ASL) learning and practice assistant that combines computer vision, machine learning, and webcam-based recognition to support independent ASL practice.

Learning ASL involves more than memorizing vocabulary. Learners need consistent practice, visual demonstrations, and meaningful feedback to develop confidence in their signing.

CueIn brings these components together through an interactive web application that allows users to explore beginner ASL vocabulary, access instructional resources, practice signs using a standard webcam, and receive recognition-based feedback.

Developed by six Computer Science students at Georgia State University, CueIn combines full-stack software development with machine learning research to explore a more interactive and accessible approach to ASL learning.

## The Problem

Many digital ASL learning resources provide instructional videos, images, and vocabulary demonstrations. While these resources are valuable, independent learners may have limited opportunities to receive immediate feedback on their signing attempts.

A learner may understand what a sign looks like but still be uncertain whether they are performing it correctly.

Some of the challenges include:

- Limited opportunities for interactive practice.
- Difficulty evaluating signing attempts independently.
- Differences in hand positioning, movement, and signing speed.
- Limited immediate feedback in passive learning environments.
- The need for accessible practice tools that do not require specialized hardware.

## Our Solution

CueIn introduces an interactive practice environment that uses a standard webcam to capture hand and upper-body landmarks and analyze signing attempts through machine learning.

Instead of relying entirely on passive instructional content, users can actively practice signs and receive feedback based on the application's recognition results.

The current system combines:

- Computer vision for landmark detection.
- Spatial and temporal normalization for consistent feature representation.
- Wrist-relative handshape analysis.
- Dynamic Time Warping for movement comparison.
- Hybrid recognition for sign classification.
- Uncertainty rejection for ambiguous signing attempts.

CueIn is designed to complement existing ASL learning resources and instruction rather than replace qualified ASL educators.

## Key Features

### Interactive Learning

- Beginner-friendly ASL vocabulary selection.
- Access to external ASL instructional resources.
- Interactive webcam-based practice.
- Visual hand and upper-body landmark tracking.
- Recognition-based practice feedback.

### Computer Vision

- Real-time hand landmark detection.
- Upper-body pose landmark detection.
- Landmark sequence recording.
- Hand and shoulder visibility validation.
- Missing-landmark handling.
- Spatial and temporal normalization.

### Intelligent Recognition

- K-Nearest Neighbors baseline recognition.
- Support Vector Machine experimentation.
- Wrist-relative handshape analysis.
- Dynamic Time Warping for temporal movement comparison.
- Hybrid distance-based recognition.
- Uncertainty rejection for ambiguous predictions.
- Independent sign prediction with target-sign comparison.

### Full-Stack Integration

- React and TypeScript frontend.
- Python-based machine learning backend.
- FastAPI REST API integration.
- Structured request and response validation.
- Interactive API documentation.
- Recognition model configuration and health monitoring.

## How CueIn Works

The application follows a simple interactive learning workflow.

| Step | User Experience |
|---|---|
| 1. Select | Choose an ASL sign to learn and practice. |
| 2. Learn | Access instructional resources demonstrating the selected sign. |
| 3. Practice | Perform the sign in front of a standard webcam. |
| 4. Capture | Record hand and upper-body landmark sequences. |
| 5. Analyze | Preprocess the recorded landmarks and evaluate the signing attempt. |
| 6. Receive Feedback | View the recognition result and compare it with the selected target sign. |
| 7. Improve | Repeat the practice attempt to build confidence and familiarity. |

The recognition model evaluates the recorded signing attempt independently of the selected target sign. The predicted sign is then compared with the target to generate practice feedback.

This prevents the application from simply assuming that the user performed the selected sign.

## Supported ASL Vocabulary

The current prototype supports five isolated beginner ASL signs.

| Sign | Category | Status |
|---|---|---|
| Hello | Greeting | Supported |
| Thank You | Courtesy | Supported |
| Please | Courtesy | Supported |
| Yes | Response | Supported |
| No | Response | Supported |

The vocabulary is planned to expand to approximately 20 signs during Capstone II.

---

## System Architecture

```mermaid
flowchart TD
    A[React and TypeScript Interface] --> B[Webcam Capture]
    B --> C[MediaPipe Hand and Pose Detection]
    C --> D[Landmark Sequence Recording]
    D --> E[FastAPI Backend]
    E --> F[Input Validation]
    F --> G[Landmark Preprocessing]
    G --> H[Wrist-Relative Feature Analysis]
    G --> I[Dynamic Time Warping]
    H --> J[Hybrid Recognition]
    I --> J
    J --> K[Uncertainty Rejection]
    K --> L[Target-Sign Comparison]
    L --> M[Recognition-Based Feedback]
    M --> A
```

### Frontend

The frontend provides the interactive learning environment, webcam interface, landmark visualization, signing sequence recording, and feedback display.

MediaPipe performs landmark detection within the browser. The recorded numerical landmark sequences are transmitted to the backend for recognition.

### Backend

The FastAPI backend validates incoming landmark sequences, applies preprocessing, performs machine learning inference, and returns structured recognition results.

### Recognition Engine

The recognition engine combines wrist-relative handshape features with temporal movement analysis to compare signing attempts against reference examples.

### Feedback System

The predicted sign is compared with the user's selected target sign. The system returns recognition-based feedback while rejecting attempts that do not satisfy landmark quality or uncertainty requirements.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite, CSS |
| Backend | Python, FastAPI, Uvicorn |
| API Validation | Pydantic |
| Computer Vision | MediaPipe, OpenCV |
| Machine Learning | Scikit-learn, KNN, SVM |
| Hybrid Recognition | Wrist-relative features, Dynamic Time Warping |
| Numerical Computing | NumPy, SciPy |
| Data Processing | Pandas |
| Research Visualization | Matplotlib |
| Model Serialization | Joblib, NumPy |
| Development Environment | Visual Studio Code |
| Version Control | Git, GitHub |

---

## Research Objective

The primary research objective of CueIn is to develop and evaluate a hybrid ASL recognition approach that combines handshape and temporal movement analysis.

The research investigates how different feature representations and recognition techniques can improve word-level ASL classification across different signers.

The project also explores how machine learning recognition can be integrated into an interactive learning application to provide meaningful practice feedback.

### Research Questions

- How can spatial normalization reduce differences in signing position and body scale?
- How can temporal normalization accommodate variations in signing duration?
- Can wrist-relative features improve handshape representation?
- Can Dynamic Time Warping improve recognition across different signing speeds?
- Can a hybrid recognition approach outperform a traditional KNN baseline?
- How can uncertainty rejection reduce forced or ambiguous predictions?
- How can recognition results support interactive ASL practice?

## Dataset

CueIn uses the Word-Level American Sign Language (WLASL) research dataset for its initial machine learning experiments.

WLASL provides annotated video instances of isolated ASL vocabulary performed by different signers.

### Dataset Preparation

| Dataset Stage | Count |
|---|---:|
| Original WLASL annotated instances | 21,083 |
| Target vocabulary annotations | 86 |
| Videos initially obtained | 24 |
| Final experimental video samples | 23 |
| Unique signers | 10 |
| Supported signs | 5 |

The dataset was filtered to include the five selected target signs. Available videos were reviewed, validated, and processed to create the experimental dataset.

Dataset acquisition challenges included unavailable source links, video accessibility restrictions, and differences in video formats.

### Experimental Class Distribution

| Sign | Video Samples |
|---|---:|
| Hello | 2 |
| Thank You | 4 |
| Please | 5 |
| Yes | 6 |
| No | 6 |
| **Total** | **23** |

The dataset provides the foundation for the initial recognition experiments. Expanding its size, diversity, and class balance is a major objective for Capstone II.

## Landmark Preprocessing

Raw signing videos and webcam recordings contain differences in body position, signing speed, recording duration, and landmark visibility.

CueIn applies a structured preprocessing pipeline to transform these recordings into standardized numerical representations suitable for machine learning.

```mermaid
flowchart TD
    A[Raw Landmark Sequence] --> B[Input Validation]
    B --> C[Sequence Trimming]
    C --> D[Missing Landmark Interpolation]
    D --> E[Spatial Normalization]
    E --> F[Temporal Normalization]
    F --> G[Feature Construction]
    G --> H[32 x 106 Recognition Input]
```

### 1. Landmark Extraction

MediaPipe is used to extract hand and upper-body landmarks from video frames.

The system uses:

- 21 landmarks for the left hand.
- 21 landmarks for the right hand.
- Six upper-body landmarks representing the shoulders, elbows, and wrists.

### 2. Input Validation

Landmark sequences are checked for valid coordinates, timestamps, recording dimensions, and landmark presence information.

### 3. Sequence Trimming

Unnecessary frames surrounding the signing attempt are removed to reduce irrelevant movement and idle recording time.

### 4. Missing-Landmark Handling

Short internal gaps in detected hand landmarks are interpolated when suitable surrounding observations are available.

Original landmark presence and interpolation information are preserved through separate masks.

### 5. Spatial Normalization

Landmark coordinates are normalized relative to the shoulder midpoint and median shoulder width.

This reduces differences caused by body scale and positioning within the camera frame.

### 6. Temporal Normalization

Signing sequences are resampled to 32 frames using timestamp-based normalization.

This creates a consistent sequence length while preserving temporal movement information.

### 7. Feature Construction

Each raw frame contains 158 numerical features.

After preprocessing, the final representation contains 106 features per frame.

| Feature Group | Features per Frame |
|---|---:|
| Left-hand coordinates | 42 |
| Right-hand coordinates | 42 |
| Upper-body coordinates | 12 |
| Hand presence masks | 2 |
| Hand interpolation masks | 2 |
| Pose validity masks | 6 |
| **Total** | **106** |

Each signing attempt is represented as:

$$
32 \times 106 = 3392
$$

The final standardized representation contains 32 frames and 3,392 numerical values.

## Machine Learning Approach

CueIn explores multiple machine learning and feature representation techniques to investigate recognition performance.

### K-Nearest Neighbors Baseline

The initial recognition baseline uses a K-Nearest Neighbors classifier.

The saved baseline model configuration includes:

| Parameter | Configuration |
|---|---|
| Algorithm | K-Nearest Neighbors |
| Number of neighbors | K = 1 |
| Distance metric | Euclidean distance |
| Input shape | 32 × 106 |
| Flattened input size | 3,392 |

KNN provides a reference-based classification approach for comparing signing attempts with previously observed examples.

### Support Vector Machine

Support Vector Machine experiments were conducted as part of the model development process to investigate alternative classification approaches.

These experiments contributed to the exploration of different recognition methods and feature representations.

### Wrist-DTW Hybrid Recognition

Traditional distance-based classification can be affected by differences in hand positioning, signing speed, and movement timing.

To address these challenges, CueIn combines two complementary recognition techniques.

#### Wrist-Relative Feature Analysis

Finger geometry is represented relative to the wrist to emphasize handshape information and reduce dependence on absolute hand positioning.

#### Dynamic Time Warping

Dynamic Time Warping (DTW) compares temporal movement sequences while accommodating differences in signing speed and timing.

This allows signing attempts with similar movement patterns to be compared even when they are performed at different speeds.

#### Hybrid Distance

The hybrid recognition approach combines normalized wrist-relative and DTW distances.

$$
D_{\mathrm{hybrid}} =
0.5\widehat{D}_{\mathrm{wrist}} +
0.5\widehat{D}_{\mathrm{DTW}}
$$

Where:

- $D_{\mathrm{hybrid}}$ represents the combined recognition distance.
- $\widehat{D}_{\mathrm{wrist}}$ represents the normalized wrist-relative feature distance.
- $\widehat{D}_{\mathrm{DTW}}$ represents the normalized temporal movement distance.

Both components receive equal weighting.

The hybrid approach combines information about handshape and movement to improve recognition performance.

The Wrist-DTW Hybrid is the default recognition model integrated into the CueIn application.

### Uncertainty Rejection

A recognition system should not be required to produce a classification for every signing attempt.

CueIn uses uncertainty rejection to identify ambiguous attempts and avoid forcing predictions when the available evidence is insufficient.

The rejection mechanism evaluates:

- The combined recognition distance.
- The margin between competing recognition candidates.
- Hand landmark coverage.
- Shoulder landmark coverage.
- Input sequence quality.

When an attempt does not satisfy the required conditions, the application can reject the prediction and encourage the user to try again.

### Active Hybrid Model Configuration

| Parameter | Configuration |
|---|---|
| Model | Wrist-DTW Hybrid |
| Version | 2.0-experimental |
| Reference samples | 23 |
| Supported classes | 5 |
| Raw features per frame | 158 |
| Model input shape | 32 × 106 |
| Wrist-relative feature weight | 0.5 |
| Dynamic Time Warping weight | 0.5 |
| Maximum combined distance | 0.79659538 |
| Minimum recognition margin | 0.02687225 |
| Uncertainty rejection | Enabled |

The recognition thresholds were selected during calibration on the experimental dataset.

These thresholds are intended for the current research prototype and may require recalibration as the dataset and supported vocabulary expand.

---

## Evaluation Methodology

### Leave-One-Signer-Out Cross-Validation

Leave-One-Signer-Out Cross-Validation (LOSO) was used to evaluate recognition performance across different signers.

The experimental dataset contains 10 unique signers.

For each evaluation fold:

1. One signer is held out for testing.
2. The remaining nine signers provide training or reference examples.
3. The held-out signer's signing samples are evaluated.
4. The process is repeated until all ten signers have been evaluated.

This approach excludes the evaluated signer from the reference samples within each evaluation fold.

### Evaluation Metrics

#### Accuracy

Accuracy measures the proportion of correctly classified signing samples.

$$
\mathrm{Accuracy} =
\frac{\mathrm{Correct\ Predictions}}
{\mathrm{Total\ Predictions}}
\times 100
$$

#### Balanced Accuracy

Balanced accuracy calculates the average recall across all sign categories, giving each category equal importance regardless of its sample count.

#### Coverage

Coverage measures the proportion of signing attempts accepted by the uncertainty rejection mechanism.

$$
\mathrm{Coverage} =
\frac{\mathrm{Accepted\ Predictions}}
{\mathrm{Total\ Attempts}}
\times 100
$$

#### Accepted Prediction Accuracy

Accepted prediction accuracy measures recognition accuracy among the attempts that satisfy the rejection criteria.

$$
\mathrm{Accepted\ Accuracy} =
\frac{\mathrm{Correct\ Accepted\ Predictions}}
{\mathrm{Accepted\ Predictions}}
\times 100
$$

In addition to offline evaluation, functional webcam testing was conducted across all six project team members to assess the integrated application's recognition capabilities and usability.

## Experimental Results

### Offline Recognition Performance

| Evaluation Metric | KNN Baseline | Wrist-DTW Hybrid |
|---|---:|---:|
| Accuracy | 86.96% | **95.65%** |
| Balanced Accuracy | 81.67% | **96.67%** |
| Correct Predictions | 20/23 | **22/23** |

The hybrid recognition approach improved exploratory offline accuracy by approximately **8.70 percentage points** compared with the KNN baseline.

Balanced accuracy increased from **81.67% to 96.67%**, demonstrating improved average recognition performance across the five sign categories.

### Per-Class Performance

| Sign | KNN Baseline | Wrist-DTW Hybrid |
|---|---:|---:|
| Hello | 50.00% | **100.00%** |
| Thank You | 75.00% | **100.00%** |
| Please | 100.00% | **100.00%** |
| Yes | **100.00%** | 83.33% |
| No | 83.33% | **100.00%** |

The hybrid approach improved recognition performance for Hello, Thank You, and No while maintaining perfect recognition of Please within the experimental dataset.

### Uncertainty Rejection Results

| Metric | Result |
|---|---:|
| Total Experimental Samples | 23 |
| Accepted Predictions | 20 |
| Correct Accepted Predictions | 20 |
| Rejected Predictions | 3 |
| Accepted Prediction Accuracy | **100.00%** |
| Coverage | **86.96%** |

During calibration on the experimental dataset, the uncertainty rejection mechanism accepted 20 of the 23 signing samples, with all 20 accepted predictions classified correctly.

This resulted in 100% accepted prediction accuracy while maintaining 86.96% coverage.

The accepted prediction accuracy represents performance among accepted calibration samples rather than accuracy across every signing attempt.

### Webcam Testing

CueIn was tested by all six project team members to evaluate its webcam-based recognition, landmark tracking, and interactive practice functionality.

The following results represent the initial recorded evaluation of 75 signing attempts.

| Sign | Correct Attempts | Accuracy |
|---|---:|---:|
| Hello | 12/15 | 80.00% |
| Thank You | 15/15 | 100.00% |
| Please | 15/15 | 100.00% |
| Yes | 15/15 | 100.00% |
| No | 11/15 | 73.33% |
| **Overall** | **68/75** | **90.67%** |

Additional functional testing across all six team members confirmed the functionality of the interactive practice environment and demonstrated successful recognition across team members.

The recorded accuracy of 90.67% refers specifically to the 75 documented attempts. Additional team testing was conducted as functional testing rather than as part of the recorded accuracy calculation.

These results demonstrate the feasibility of integrating webcam-based ASL recognition into an interactive learning application.

### Research Summary

The experimental results demonstrate that combining wrist-relative handshape analysis with temporal movement comparison can improve recognition performance within the evaluated dataset.

The successful integration of the hybrid model into the web application establishes a foundation for continued development of interactive ASL learning and corrective feedback.

The current results are exploratory and reflect the available experimental dataset and prototype testing conditions. Broader independent evaluation and additional ASL-verified samples are planned for Capstone II.

## Research Visualizations

The following visualizations document experiments conducted throughout the development of CueIn, including baseline model comparisons, class-level recognition performance, and uncertainty rejection analysis.

### Model Performance Comparison

![Model Performance Comparison](ml/evaluation/comparison/model_comparison.png)

*Model comparison results from the experimental development process.*

### Per-Class Recognition Performance

![Per-Class Recognition Performance](ml/evaluation/comparison/per_class_comparison.png)

*Class-level recognition performance from the experimental model comparisons.*

### Uncertainty Rejection — Accuracy and Coverage

![Accuracy and Coverage Trade-off](ml/evaluation/uncertainty/accuracy_coverage_tradeoff.png)

*Exploration of the relationship between prediction accuracy and coverage when applying uncertainty rejection thresholds.*

These visualizations represent different stages of model experimentation. The final Wrist-DTW Hybrid results are reported separately in the Experimental Results section.

Additional research metrics and visualizations are organized in the `ml/evaluation/` directory.

## Research Poster

CueIn's research methodology, system architecture, experimental results, and future development objectives were presented at Georgia State University's 2026 Fall CS SHOWCASE, where the project received First Place for Best Senior Design Project.

The research poster provides an overview of:

- Project motivation and research objectives.
- Dataset acquisition and preparation.
- Landmark extraction and preprocessing.
- System architecture and application workflow.
- Hybrid recognition methodology.
- Offline and webcam evaluation results.
- Research limitations and future development.

**[View the CueIn Research Poster (PDF)](docs/research/CueIn_Poster.pdf)**

The poster documents the research and evaluation results available at the time of its preparation.

---

## Project Structure

```text
CueIn/
├── backend/
│   ├── __init__.py
│   └── main.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── App.css
│   │   ├── WebcamPractice.tsx
│   │   ├── landmarkRecorder.ts
│   │   ├── predictionApi.ts
│   │   └── main.tsx
│   ├── package.json
│   └── package-lock.json
│
├── docs/
│   ├── screenshots/
│   │   ├── homepage.png
│   │   └── learning-interface.png
│   └── research/
│       └── CueIn_Poster.pdf
│
├── ml/
│   ├── evaluation/
│   │   ├── comparison/
│   │   ├── feature_experiments/
│   │   ├── hybrid_calibration/
│   │   ├── hybrid_experiments/
│   │   ├── knn/
│   │   ├── motion_experiments/
│   │   ├── svm/
│   │   └── uncertainty/
│   │
│   ├── inference/
│   │   ├── predictor.py
│   │   ├── hybrid_predictor.py
│   │   └── preprocessor.py
│   │
│   ├── models/
│   │   ├── hybrid/
│   │   │   └── hybrid_config.json
│   │   ├── knn/
│   │   │   └── model_config.json
│   │   └── svm/
│   │       └── model_config.json
│   │
│   └── scripts/
│       ├── analyze_dataset.py
│       ├── download_videos.py
│       ├── validate_videos.py
│       ├── extract_landmarks.py
│       ├── trim_sequences.py
│       ├── handle_missing_landmarks.py
│       ├── spatial_normalization.py
│       ├── temporal_normalization.py
│       ├── prepare_training_dataset.py
│       ├── train_knn_baseline.py
│       ├── train_svm_baseline.py
│       ├── compare_motion_normalization.py
│       ├── compare_recognition_features.py
│       ├── compare_hybrid_models.py
│       ├── calibrate_hybrid_model.py
│       └── additional evaluation and testing scripts
│
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

*The directory tree highlights the primary project components and is not an exhaustive listing of every source file.*

### Directory Overview

| Directory | Purpose |
|---|---|
| `backend/` | FastAPI application and recognition endpoints |
| `frontend/` | Interactive learning and webcam practice interface |
| `docs/` | Application screenshots and research documentation |
| `ml/inference/` | Live preprocessing and prediction engines |
| `ml/scripts/` | Dataset processing, training, calibration, and experimentation |
| `ml/models/` | Recognition model configurations |
| `ml/evaluation/` | Experimental metrics and research visualizations |

---

## Getting Started

CueIn is currently a local research prototype.

The repository provides the application source code, machine learning pipeline, model configurations, research documentation, and selected evaluation results.

Raw datasets and serialized recognition reference files are intentionally excluded. Full recognition functionality requires separately prepared model data.

### Prerequisites

The application was developed using:

- Python 3.12
- Node.js 24
- npm
- Git
- A standard webcam
- A modern web browser with camera permissions

An internet connection is required when installing dependencies, accessing external instructional resources, or downloading browser-based MediaPipe assets.

### 1. Clone the Repository

```bash
git clone https://github.com/dsushmitha-12/CueIn.git
cd CueIn
```

### 2. Create a Python Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
source .venv/bin/activate
```

The primary development and testing environment for the current prototype is Windows.

### 3. Install Python Dependencies

```bash
python -m pip install -r requirements.txt
```

Verify the installed environment:

```bash
python -m pip check
```

The `requirements-lock.txt` file contains a snapshot of the Python development environment.

### 4. Install Frontend Dependencies

```bash
cd frontend
npm ci
cd ..
```

### 5. Prepare Recognition Model Files

The repository intentionally excludes raw research videos, derived landmark datasets, serialized trained models, and numerical reference data.

The default hybrid recognition backend requires:

```text
ml/models/hybrid/hybrid_config.json
ml/models/hybrid/hybrid_reference_data.npz
```

The hybrid configuration is included in the repository. The numerical reference data must be prepared separately.

The hybrid reference data and corresponding configuration are generated by the model calibration pipeline after the required dataset acquisition and preprocessing steps.

The relevant calibration script is:

```text
ml/scripts/calibrate_hybrid_model.py
```

The research pipeline includes scripts for:

1. Acquiring authorized WLASL metadata and video samples.
2. Filtering the dataset to the supported vocabulary.
3. Reviewing and validating available videos.
4. Extracting hand and upper-body landmarks.
5. Trimming signing sequences.
6. Handling missing landmark observations.
7. Applying spatial and temporal normalization.
8. Preparing standardized recognition features.
9. Evaluating baseline and hybrid recognition approaches.
10. Calibrating the hybrid recognition model and generating reference data.

The scripts are available in the `ml/scripts/` directory.

Exact reproduction of the reported experiments requires the corresponding dataset samples, preprocessing settings, and model calibration procedure. Dataset availability may affect reproduction.

The complete clean-environment model regeneration workflow has not yet been verified.

The full recognition backend requires the reference data to be generated or obtained through an authorized process before startup.

The frontend can be launched separately to explore the interface, but recognition functionality requires the configured backend.

### 6. Start the Backend

After preparing the required model files, run the following command from the project root:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Backend URL:

http://127.0.0.1:8000

Backend health check:

http://127.0.0.1:8000/health

Interactive API documentation:

http://127.0.0.1:8000/docs

A successful health response confirms that the recognition model and preprocessing engine have loaded.

### 7. Start the Frontend

Open a separate terminal from the project root.

```bash
cd frontend
npm run dev
```

Open the application at:

http://localhost:5173

Allow camera access when prompted by the browser.

The current frontend is configured to communicate with the local backend at `http://127.0.0.1:8000`.

### 8. Practice a Sign

1. Select one of the supported ASL signs.
2. Review the available instructional resource.
3. Enable the webcam.
4. Record a signing attempt.
5. Receive recognition-based feedback.
6. Repeat the attempt as needed.

### Development Verification

To verify frontend code quality and create a production build:

```bash
cd frontend
npm run lint
npm run build
```

The Capstone I implementation has successfully passed frontend linting and production build checks in the development environment.

The backend health endpoint has also confirmed successful loading of the Wrist-DTW Hybrid recognition model and preprocessing engine.

These checks verify the existing development implementation. They do not replace independent testing of the complete installation and model regeneration process.

---

## API Documentation

The CueIn backend provides REST API endpoints for application information, recognition status, supported vocabulary, and sign prediction.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Backend and recognition model status |
| GET | `/api/signs` | Supported ASL vocabulary |
| POST | `/api/predict` | Sign recognition and practice feedback |
| GET | `/docs` | Interactive Swagger API documentation |

### Prediction Request

The prediction endpoint receives:

- Schema version.
- Selected target sign.
- Recorded landmark features.
- Frame timestamps.
- Recording width.
- Recording height.

The backend validates the request, preprocesses the landmark sequence, performs recognition, and returns a structured response.

### Prediction Response

The response includes information such as:

- Recognition status.
- Predicted sign.
- Selected target sign.
- Target-sign match.
- Recognition distance.
- Practice feedback message.
- Preprocessing metadata.

The frontend uses these results to display interactive practice feedback.

### Backend Health Response

The following response was verified in the Capstone I development environment:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "preprocessor_ready": true,
  "model": "Wrist-DTW Hybrid",
  "model_version": "2.0-experimental",
  "margin_threshold": 0.02687225157775186,
  "supported_signs": [
    "hello",
    "thank you",
    "please",
    "yes",
    "no"
  ],
  "raw_features_per_frame": 158,
  "model_input_shape": [
    32,
    106
  ],
  "uncertainty_rejection": true,
  "distance_threshold": 0.7965953769161489,
  "experimental": true
}
```

## Current Scope

CueIn successfully demonstrates the integration of computer vision, machine learning, and interactive ASL practice within a functional research prototype.

The current scope includes:

- Recognition of five isolated ASL signs.
- Training and evaluation using the available experimental dataset.
- Webcam-based hand and upper-body landmark detection.
- Instructional resources provided through external links.
- Recognition-based feedback.
- Uncertainty rejection for ambiguous signing attempts.
- Functional webcam testing across all six project team members.
- Full-stack integration between the learning interface and recognition backend.

### Research and Development Considerations

The current implementation focuses on isolated vocabulary recognition rather than continuous ASL translation or comprehensive signing proficiency assessment.

Recognition feedback indicates whether a signing attempt matches a supported reference category. It does not yet provide detailed linguistic correction or identify every individual signing error.

The experimental dataset is limited in size and class balance. Additional evaluation across independent users, signing variations, and recording environments will help establish broader recognition performance.

Uncertainty rejection reduces forced predictions under the evaluated conditions, but it does not guarantee reliable detection of every unsupported sign.

The next phase will build upon these capabilities through expanded vocabulary, improved datasets, detailed corrective feedback, and broader user evaluation.

---

## Capstone II Development Roadmap

### Spring 2027

Following the successful completion of Capstone I and recognition as the Best Senior Design Project at the 2026 Fall CS SHOWCASE, CueIn will continue evolving into a more comprehensive, intelligent, and personalized ASL learning platform.

| Capability | Capstone I | Capstone II Goal |
|---|---|---|
| ASL Vocabulary | 5 signs | Approximately 20 signs |
| Instructional Resources | External links | Integrated video playback |
| Feedback | Recognition-based | Detailed corrective guidance |
| Dataset | 23 experimental samples | Larger and more diverse dataset |
| User Testing | Six team members | Broader independent user evaluation |
| Learning Experience | Interactive practice | Personalized learning |
| Progress Tracking | Planned | Individual learning history |
| Deployment | Local research prototype | Explore broader accessibility |

### 1. Expanded ASL Vocabulary

- Expand the supported vocabulary from five to approximately 20 ASL signs.
- Organize vocabulary into beginner-friendly learning categories.
- Support a wider variety of handshapes, positions, and signing movements.
- Develop a scalable approach for introducing additional signs.

### 2. Integrated Video-Based Learning

- Integrate instructional video playback directly into the application using appropriately authorized content.
- Allow users to watch and replay sign demonstrations without leaving the platform.
- Introduce step-by-step visual learning guidance.
- Create a seamless transition between instructional content and webcam-based practice.

### 3. Intelligent Corrective Feedback

A major objective for Capstone II is to move beyond basic sign recognition and develop a system that helps learners understand how to improve their signing.

Instead of only reporting whether a sign was recognized, CueIn will explore providing specific and actionable corrective feedback.

Potential feedback categories include:

- Handshape and finger positioning.
- Hand orientation.
- Hand placement relative to the body.
- Movement direction.
- Movement timing and duration.
- Coordination between hand and upper-body movement.

The goal is to identify meaningful differences between a user's signing attempt and valid reference examples while respecting legitimate variations in ASL.

Corrective guidance will be evaluated with proficient ASL signers to support linguistic accuracy.

### 4. Dataset Expansion and Improvement

- Increase the number of training samples and unique signers.
- Improve class balance across the supported vocabulary.
- Incorporate diverse signing styles and signing speeds.
- Include a wider range of recording environments.
- Collect additional consent-based and ASL-verified training samples.
- Improve landmark extraction and dataset quality validation.

### 5. Advanced Machine Learning and Recognition

- Explore additional feature extraction and temporal sequence modeling techniques.
- Improve recognition robustness across different users and environments.
- Refine uncertainty rejection and unknown-sign detection.
- Investigate methods for identifying specific signing errors.
- Evaluate recognition performance across independent users.
- Optimize prediction speed and computational efficiency.

### 6. Personalized Learning and Progress Tracking

- Introduce individual learning profiles.
- Track practice history and vocabulary progress.
- Identify signs that users frequently struggle with.
- Provide personalized practice recommendations.
- Introduce learning milestones and progress visualization.
- Explore adaptive practice based on individual learning performance.

### 7. Accessibility and User Experience

- Improve application responsiveness and accessibility.
- Optimize webcam performance and recognition response times.
- Conduct usability testing with ASL learners and proficient signers.
- Incorporate feedback from the Deaf and ASL communities.
- Explore secure deployment options for broader accessibility.
- Consider privacy and consent requirements when introducing personalized learning features.

### Long-Term Vision

CueIn aims to become an interactive ASL learning assistant that not only recognizes signs but also helps learners understand, correct, and improve their signing skills.

By combining instructional content, computer vision, machine learning, personalized practice, and actionable feedback, CueIn seeks to support a more engaging and accessible independent learning experience.

---

## Team

CueIn was developed by six Computer Science students at Georgia State University.

| Team Member |
|---|
| Sushmitha Dumpala |
| Nameera Afrose |
| Shreya Akula |
| Ishita Tambekar |
| Aisha Yahya |
| Vishnavi Abhishika |

**Department of Computer Science**  
**Georgia State University**

Senior Capstone I — Fall 2026  
Senior Capstone II — Spring 2027

🏆 **First Place — Best Senior Design Project**  
**2026 Fall CS SHOWCASE**

## Acknowledgments

We would like to acknowledge the faculty, mentors, and individuals who provided guidance, feedback, and support throughout the development of CueIn.

We also acknowledge the researchers and educational resource providers whose work contributed to the development of our computer vision, machine learning, and ASL learning components.

## Dataset Usage and Attribution

WLASL is used for academic and computational research purposes subject to its applicable dataset agreement and source permissions.

Raw WLASL videos and dataset-derived reference arrays are not redistributed through this repository.

Users seeking to reproduce the research must obtain the required dataset through authorized sources and comply with the applicable usage conditions.

CueIn provides links to external ASL University instructional resources. These resources remain the property of their respective owners.

The application is a research and educational prototype intended to complement existing ASL instruction.

Third-party software, models, datasets, and instructional resources remain subject to their respective licenses and usage conditions.

Public availability of this repository does not grant additional rights to third-party materials or constitute a license for unrestricted reuse of the CueIn project.

## References

1. Li, D., Rodriguez, C., Yu, X., and Li, H. (2020). *Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison.* IEEE/CVF Winter Conference on Applications of Computer Vision (WACV).

   https://github.com/dxli94/WLASL

2. Google MediaPipe — Hand Landmarker.

   https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker

3. Google MediaPipe — Pose Landmarker.

   https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

4. Sakoe, H., and Chiba, H. (1978). *Dynamic Programming Algorithm Optimization for Spoken Word Recognition.* IEEE Transactions on Acoustics, Speech, and Signal Processing.

5. ASL University — Dr. Bill Vicars.

   https://www.lifeprint.com/

---

<div align="center">

## CueIn

**Bridging the gap between learning ASL vocabulary and actively practicing it.**

Learn. Practice. Receive Feedback. Improve.

🏆 **First Place — Best Senior Design Project**

**2026 Fall CS SHOWCASE | Georgia State University**

Built with a commitment to accessibility, innovation, and interactive learning.

**Capstone II — Spring 2027**

</div>
