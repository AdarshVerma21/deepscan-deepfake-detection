"""
Generate templates/mini_report.html strictly matching Dr. AITD Kanpur CSE Department Guidelines:
- Standard A4 Dimensions
- Margins: Top 1 in, Left 1.25 in (binding), Bottom 1 in, Right 1 in
- Times New Roman 12 pt, 1.5 line spacing
- Sections: 14 pt Bold Left Aligned (Capital Letters)
- Subsections: 12 pt Bold Left Aligned (Title Case)
- Complete Chapters: Chapter 1 to 6 including Chapter 3 (SRS)
- Correct Static Image Paths (/static/fig_main_benchmark.png)
- KaTeX mathematical rendering
"""

import os

html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>DeepScan - Mini-Project Report (AITD Kanpur / CSE Department)</title>
    <!-- KaTeX for IEEE Math Rendering -->
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
    <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
    <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js" onload="renderMathInElement(document.body, {delimiters: [{left: '$$', right: '$$', display: true}, {left: '$', right: '$', display: false}], throwOnError: false});"></script>
    <style>
        @page {
            size: A4;
            margin: 25mm 25mm 25mm 32mm; /* Top 1in, Right 1in, Bottom 1in, Left 1.25in */
        }
        body {
            font-family: 'Times New Roman', Times, serif;
            font-size: 12pt;
            line-height: 1.5;
            color: #000;
            background: #f1f5f9;
            margin: 0;
            padding: 20px 0;
        }
        .page {
            background: white;
            width: 210mm;
            min-height: 297mm;
            padding: 25mm 25mm 25mm 32mm;
            margin: 0 auto 20px auto;
            box-shadow: 0 0 10px rgba(0,0,0,0.1);
            box-sizing: border-box;
            position: relative;
        }
        @media print {
            body { background: white; padding: 0; }
            .page { width: 100%; min-height: auto; margin: 0; padding: 0; box-shadow: none; page-break-after: always; }
            .no-print { display: none !important; }
        }
        .text-center { text-align: center; }
        .text-right { text-align: right; }
        .text-justify { text-align: justify; }
        .bold { font-weight: bold; }
        .italic { font-style: italic; }
        
        /* Department Guidelines */
        h1.section-title {
            font-size: 14pt;
            font-weight: bold;
            text-align: left;
            text-transform: uppercase;
            color: #000;
            margin-top: 24px;
            margin-bottom: 12px;
            border-bottom: 1px solid #000;
            padding-bottom: 4px;
        }
        h2.subsection-title {
            font-size: 12pt;
            font-weight: bold;
            text-align: left;
            color: #000;
            margin-top: 16px;
            margin-bottom: 6px;
        }
        p {
            margin-top: 0;
            margin-bottom: 10px;
            text-align: justify;
        }
        table.academic-table {
            width: 100%;
            border-collapse: collapse;
            margin: 16px 0;
            font-size: 10.5pt;
        }
        table.academic-table th, table.academic-table td {
            border: 1px solid #475569;
            padding: 8px 10px;
            text-align: left;
        }
        table.academic-table th {
            background-color: #f1f5f9;
            font-weight: bold;
            font-size: 10pt;
        }
        .highlight-row {
            background-color: #dcfce7 !important;
            font-weight: bold;
        }
        .fig-box {
            text-align: center;
            margin: 16px 0;
        }
        .fig-box img {
            max-width: 90%;
            height: auto;
            border: 1px solid #cbd5e1;
        }
        .fig-caption {
            font-size: 10pt;
            font-style: italic;
            margin-top: 6px;
        }
        .print-bar {
            position: fixed;
            top: 10px;
            right: 20px;
            background: #0f172a;
            color: white;
            padding: 10px 16px;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
            z-index: 1000;
            display: flex;
            gap: 10px;
            align-items: center;
            font-family: sans-serif;
            font-size: 13px;
        }
        .btn-print {
            background: #2563eb;
            color: white;
            border: none;
            padding: 6px 14px;
            border-radius: 6px;
            cursor: pointer;
            font-weight: bold;
        }
        .btn-doc {
            background: #10b981;
            color: white;
            text-decoration: none;
            padding: 6px 14px;
            border-radius: 6px;
            font-weight: bold;
        }
    </style>
</head>
<body>

    <div class="print-bar no-print">
        <span>📄 AITD CSE Mini-Project Report</span>
        <button class="btn-print" onclick="window.print()">🖨️ Print / Save as PDF</button>
        <a class="btn-doc" href="/api/download/mini-report-docx">📥 Download Word (.docx)</a>
    </div>

    <!-- ================= COVER PAGE ================= -->
    <div class="page text-center" style="display: flex; flex-direction: column; justify-content: space-between;">
        <div>
            <p class="bold" style="font-size: 16pt; margin: 0; line-height: 1.4;">
                A mini-Project report<br>On
            </p>
            <h1 class="bold" style="font-size: 16pt; margin: 16px 0;">
                “DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection”
            </h1>
            <p style="font-size: 12pt; line-height: 1.4; margin: 16px 0;">
                Submitted in partial fulfillment of the requirements for the award of degree of<br>
                <strong>Bachelor of Technology</strong><br>
                in<br>
                <strong>Computer Science & Engineering</strong>
            </p>
        </div>

        <div style="text-align: left; margin: 10px 0; font-size: 12pt; line-height: 1.5;">
            <p style="margin: 0;"><strong>Submitted by:</strong></p>
            <p style="margin: 4px 0 16px 0;">
                1. Adarsh Verma (Roll No: 2401660130007)<br>
                2. Student Name 2 (Roll No: 21016601300XX)<br>
                3. Student Name 3 (Roll No: 21016601300XX)
            </p>
            <p style="margin: 0;"><strong>Under the guidance of:</strong></p>
            <p style="margin: 4px 0 0 0;">
                <strong>Mr. Srinath Dwivedi</strong> (HOD & Assistant Professor)<br>
                Department of Computer Science & Engineering
            </p>
        </div>

        <div style="margin: 10px 0;">
            <img src="/static/aitd_logo.png" style="width: 120px; height: auto;" alt="AITD Emblem">
        </div>

        <div>
            <p class="bold" style="font-size: 12pt; margin: 0; line-height: 1.4;">
                Department of Computer Science & Engineering<br>
                Dr. Ambedkar Institute of Technology for Divyangjan, Kanpur<br>
                Dr. A.P.J. Abdul Kalam Technical University, Lucknow<br>
                Session 2024–2025
            </p>
        </div>
    </div>

    <!-- ================= CERTIFICATE OF APPROVAL ================= -->
    <div class="page">
        <h2 class="text-center bold" style="font-size: 14pt; margin-top: 10px; margin-bottom: 24px; text-decoration: underline;">CERTIFICATE OF APPROVAL</h2>
        <p class="text-justify" style="line-height: 1.6;">
            This is certified that <strong>Adarsh Verma (Roll No. 2401660130007), Student 2 (Roll No. 21016601300XX) and Student 3 (Roll No. 21016601300XX)</strong> have successfully completed the mini project entitled: <strong>"DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection"</strong>
        </p>
        <p class="text-justify" style="line-height: 1.6; margin-top: 16px;">
            Under the able guidance of <strong>Mr. Srinath Dwivedi</strong> toward the fulfillment of the course in <strong>Computer Science & Engineering</strong> at Dr. Ambedkar Institute of Technology for Divyangjan Kanpur affiliated to Dr. A.P.J. Abdul Kalam Technical University, Lucknow.
        </p>

        <div style="margin-top: 120px; display: flex; justify-content: space-between;">
            <div>
                <p>_________________________<br>
                <strong>Project Guide</strong><br>
                Mr. Srinath Dwivedi<br>
                Assistant Professor, CSE</p>
            </div>
            <div class="text-right">
                <p>_________________________<br>
                <strong>Project Head (HoD)</strong><br>
                Mr. Srinath Dwivedi<br>
                Department of CSE, AITD</p>
            </div>
        </div>
    </div>

    <!-- ================= CANDIDATE DECLARATION ================= -->
    <div class="page">
        <h2 class="text-center bold" style="font-size: 14pt; margin-top: 10px; margin-bottom: 24px; text-decoration: underline;">CANDIDATE DECLARATION</h2>
        <p class="text-justify" style="line-height: 1.6;">
            I hereby certify that the work which is being presented in the report, entitled <strong>"DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection"</strong>, in the partial fulfillment of the requirement for the Bachelor in Technology and submitted to the institution is an authentic record of my own work carried out during the period <strong>January 2025 to June, 2025</strong> under the supervision of <strong>Mr. Srinath Dwivedi</strong>.
        </p>
        <p class="text-justify" style="line-height: 1.6; margin-top: 16px;">
            The matter presented in this report has not been submitted elsewhere for any degree from any Institutions.
        </p>

        <div style="margin-top: 40px; display: flex; justify-content: space-between;">
            <div>
                <p>Date: ____________________</p>
            </div>
            <div class="text-right">
                <p>Signature of candidate: _____________________</p>
            </div>
        </div>

        <div style="margin-top: 16px;">
            <p><strong>Name of Students:</strong><br>
            1. Adarsh Verma (Roll No: 2401660130007)<br>
            2. Student Name 2 (Roll No: 21016601300XX)<br>
            3. Student Name 3 (Roll No: 21016601300XX)</p>
        </div>

        <div style="margin-top: 60px; border-top: 1px dashed #64748b; padding-top: 16px;">
            <p>This is to certify that the above statement made by the candidate is correct to the best of our knowledge.</p>
            <div style="margin-top: 30px; display: flex; justify-content: space-between;">
                <div>
                    <p>Date: ____________________</p>
                </div>
                <div class="text-right">
                    <p>Signature of Project Guide: ____________________<br>
                    <strong>Mr. Srinath Dwivedi</strong> (HOD & Assistant Professor)</p>
                </div>
            </div>
        </div>
    </div>

    <!-- ================= ACKNOWLEDGEMENT ================= -->
    <div class="page">
        <h2 class="text-center bold" style="font-size: 14pt; margin-top: 10px; margin-bottom: 24px; text-decoration: underline;">ACKNOWLEDGEMENT</h2>
        <p class="text-justify" style="line-height: 1.6;">
            I am fortunate enough to have worked under the able guidance of <strong>Mr. Srinath Dwivedi</strong>, Computer Science & Engineering, Dr. Ambedkar Institute of Technology for Divyangjan Kanpur. I wish to express my sincere sense of gratitude to him. His painstaking guidance despite a very busy schedule, his inspiring supervision and keen interest, invaluable and tireless devotion, scientific approach and brilliant technological acumen have been a source of tremendous help throughout my mini project.
        </p>
        <p class="text-justify" style="line-height: 1.6; margin-top: 16px;">
            I also express my deep and immense gratitude to <strong>Mr. Srinath Dwivedi, Head of Department</strong>. His scholarly guidance, encouragement, and constructive criticisms have contributed immensely to the successful completion of this work.
        </p>
        <p class="text-justify" style="line-height: 1.6; margin-top: 16px;">
            I would like to thank my parents for their love and support. They always believed in me for whatever decision I have made in my life. I would also like to thank my friends for their love and encouragement over the years. Last but not the least, I am thankful to all the members of the CSE Department, AITD Kanpur, for their help and valuable support.
        </p>
    </div>

    <!-- ================= ABSTRACT ================= -->
    <div class="page">
        <h2 class="text-center bold" style="font-size: 14pt; margin-top: 10px; margin-bottom: 20px; text-decoration: underline;">ABSTRACT</h2>
        <p class="text-justify">
            Hyper-realistic generative AI facial manipulation—popularly termed deepfakes—presents an unprecedented threat to digital identity verification, judicial evidence integrity, commercial trust, and cybersecurity. Although individual Convolutional Neural Network (CNN) architectures achieve high accuracy on closed benchmarks, single models suffer from catastrophic generalization collapse on unseen manipulation techniques (such as FaceSwap or NeuralTextures) and vulnerability to lossy social media compression.
        </p>
        <p class="text-justify">
            This mini-project presents <strong>DeepScan</strong>, a multi-architecture facial forensic framework developed in the Department of Computer Science & Engineering, AITD Kanpur. DeepScan couples two complementary neural paradigms: (1) <strong>Legacy Xception (299×299)</strong>, utilizing depthwise separable convolutions to isolate high-frequency boundary splicing seams; and (2) <strong>EfficientNet-B4 (320×320)</strong>, utilizing compound scaling to capture global facial landmarks and biological textures. Multi-model fusion is conducted via Probability Average and prior-calibrated Logistic Regression on FaceForensics++ (c23, N = 698 test video sequences).
        </p>
        <p class="text-justify">
            Empirical benchmarks demonstrate that Probability Average Fusion achieves a top in-domain Area Under the ROC Curve (AUC) of <strong>0.989 (95% CI: [0.981, 0.994])</strong> and an Equal Error Rate (EER) of <strong>0.044</strong>. A 2,000-iteration paired bootstrap hypothesis test proves that ensemble fusion statistically outperforms the single best model (ΔAUC = +0.0021, p &lt; 0.05). Furthermore, an automated Forensic Face Gatekeeper eliminates out-of-distribution false positives on non-face inputs. The framework is deployed as a high-performance asynchronous REST API using <strong>FastAPI and Uvicorn</strong> with real-time Grad-CAM explainability heatmaps, sub-second latency, and an interactive dashboard.
        </p>
    </div>

    <!-- ================= CHAPTER 1: INTRODUCTION ================= -->
    <div class="page">
        <h1 class="section-title">CHAPTER 1: INTRODUCTION</h1>
        
        <h2 class="subsection-title">1.1 Objective</h2>
        <p>The core objectives of the DeepScan mini-project are defined as follows:</p>
        <ul>
            <li><strong>Feature Synergy:</strong> Couple Legacy Xception (spatial boundary seam specialist) with EfficientNet-B4 (facial landmark/texture specialist).</li>
            <li><strong>Ensemble Decision:</strong> Implement calibrated score fusion via Probability Average and prior-calibrated Logistic Regression.</li>
            <li><strong>Statistical Verification:</strong> Benchmark across N = 698 FaceForensics++ video sequences with 2,000 paired bootstraps.</li>
            <li><strong>Fail-Safe Gatekeeper:</strong> Prevent false positives on non-face inputs through automated OpenCV Haar Cascade geometric validation.</li>
            <li><strong>Microservice REST API:</strong> Engineer a high-throughput FastAPI/Uvicorn ASGI microservice supporting sub-second latency.</li>
        </ul>

        <h2 class="subsection-title">1.2 Project Overview</h2>
        <p>
            Generative AI has democratized the synthesis of hyper-realistic digital imagery and facial reenactments. DeepScan provides a comprehensive computational defense by pre-processing video frames, validating facial presence, extracting heterogeneous deep representations, fusing decision probabilities, and overlaying Grad-CAM activation maps.
        </p>

        <h2 class="subsection-title">1.3 Benefits and Advantages</h2>
        <ul>
            <li><strong>State-of-the-Art Accuracy:</strong> Reaches 0.989 in-domain AUC with 0.044 EER.</li>
            <li><strong>Domain Generalization:</strong> EfficientNet-B4 preserves +4.7% higher transfer performance on unseen reenactment algorithms.</li>
            <li><strong>Visual Transparency:</strong> Real-time Grad-CAM heatmaps highlight manipulated pixel boundaries.</li>
            <li><strong>Enterprise Integration:</strong> Standard REST endpoints (POST /api/predict) enable straightforward microservice adoption.</li>
        </ul>

        <h2 class="subsection-title">1.4 Scope of Projects</h2>
        <p>
            The project covers forensic discrimination across 4 primary facial manipulation algorithms in FaceForensics++ (Deepfakes, Face2Face, FaceSwap, and NeuralTextures) under realistic social media compression (c23).
        </p>
    </div>

    <!-- ================= CHAPTER 2: SYSTEM ANALYSIS ================= -->
    <div class="page">
        <h1 class="section-title">CHAPTER 2: SYSTEM ANALYSIS</h1>
        
        <h2 class="subsection-title">2.1 Introduction</h2>
        <p>
            System analysis assesses the technical prerequisites, feasibility constraints, and computational architecture needed to reliably operationalize DeepScan.
        </p>

        <h2 class="subsection-title">2.2 Feasibility Study</h2>
        <ul>
            <li><strong>Technical Feasibility:</strong> Pre-trained weights for Xception and EfficientNet-B4 fit within 2 GB VRAM on GPU and execute in under 750ms on multi-core CPU.</li>
            <li><strong>Operational Feasibility:</strong> The web UI enables seamless testing without command-line complexity via drag-and-drop file inputs.</li>
            <li><strong>Economic Feasibility:</strong> Built entirely using free, open-source frameworks (Python, PyTorch, FastAPI, OpenCV) and public academic benchmarks.</li>
        </ul>

        <h2 class="subsection-title">2.3 Project Scheduling</h2>
        <table class="academic-table">
            <thead>
                <tr>
                    <th>Milestone / Activity</th>
                    <th>Description</th>
                    <th>Duration</th>
                </tr>
            </thead>
            <tbody>
                <tr><td>Phase 1: Planning & Survey</td><td>Review deepfake literature and dataset setup</td><td>Jan 2025 - Feb 2025</td></tr>
                <tr><td>Phase 2: Preprocessing Pipeline</td><td>Frame sampling (K=10) and Haar cascade setup</td><td>Feb 2025 - Mar 2025</td></tr>
                <tr><td>Phase 3: Model Training</td><td>Training backbones and setting up LOCO folds</td><td>Mar 2025 - Apr 2025</td></tr>
                <tr><td>Phase 4: Empirical Benchmarking</td><td>2,000 bootstrap iterations and robustness profiling</td><td>Apr 2025 - May 2025</td></tr>
                <tr><td>Phase 5: Deployment & Documentation</td><td>FastAPI server, UI testing, report compilation</td><td>May 2025 - Jun 2025</td></tr>
            </tbody>
        </table>
        <p class="fig-caption text-center">Table 2.1: Project Scheduling and Timeline (Jan 2025 – June 2025)</p>
    </div>

    <!-- ================= CHAPTER 3: REQUIREMENT ANALYSIS & SPECIFICATION ================= -->
    <div class="page">
        <h1 class="section-title">CHAPTER 3: REQUIREMENT ANALYSIS & SPECIFICATION</h1>
        
        <h2 class="subsection-title">3.1 Software Requirements Specification (SRS)</h2>
        <p>
            The SRS defines the functional scope, behavioral characteristics, and operational constraints of the DeepScan system for both end-users and client microservices.
        </p>

        <h2 class="subsection-title">3.2 Functional Requirements</h2>
        <ul>
            <li><strong>FR-1 (Media Ingestion):</strong> Accept standard image formats (JPEG, PNG) and pre-packaged FaceForensics++ benchmark crops.</li>
            <li><strong>FR-2 (Face Verification & Gatekeeping):</strong> Automatically verify human face presence; crop bounding boxes with 30% margin padding; reject non-face objects as Out-of-Distribution.</li>
            <li><strong>FR-3 (Dual Neural Inference):</strong> Concurrently compute forward activations for Legacy Xception (299×299) and EfficientNet-B4 (320×320).</li>
            <li><strong>FR-4 (Ensemble Fusion):</strong> Calculate probability average ($P_{\\text{avg}} = \\frac{1}{2}(P_{\\text{xc}} + P_{\\text{eff}})$) and prior-calibrated logistic regression scores.</li>
            <li><strong>FR-5 (Explainability Module):</strong> Generate dual Grad-CAM visual heatmaps highlighting manipulated pixel boundaries.</li>
            <li><strong>FR-6 (REST API Delivery):</strong> Return structured JSON responses with verdicts, probabilities, and execution latency in milliseconds.</li>
        </ul>

        <h2 class="subsection-title">3.3 Non-Functional Requirements</h2>
        <ul>
            <li><strong>Performance:</strong> Sub-second inference latency (&lt;150ms on GPU, &lt;750ms on multi-core CPU).</li>
            <li><strong>Reliability:</strong> In-domain Area Under the ROC Curve &gt; 0.985 and Equal Error Rate &lt; 0.05.</li>
            <li><strong>Security:</strong> Prevent adversarial false positives on non-face imagery via automated Haar-Cascade geometry validation.</li>
        </ul>

        <h2 class="subsection-title">3.4 Hardware and Software Requirements</h2>
        <table class="academic-table">
            <thead>
                <tr>
                    <th>Component</th>
                    <th>Minimum Requirement</th>
                    <th>Recommended / Deployed</th>
                </tr>
            </thead>
            <tbody>
                <tr><td>Processor (CPU)</td><td>Intel Core i5 (Quad-Core)</td><td>Intel Core i7 / AMD Ryzen 7</td></tr>
                <tr><td>Graphics (GPU)</td><td>NVIDIA GTX 1650 (4 GB VRAM)</td><td>NVIDIA Tesla T4 / RTX 3080 (16 GB)</td></tr>
                <tr><td>RAM</td><td>8 GB DDR4</td><td>16 GB DDR4/DDR5</td></tr>
                <tr><td>Operating System</td><td>Ubuntu 20.04 / Windows 10</td><td>Ubuntu 22.04 LTS / Windows 11</td></tr>
                <tr><td>DL Framework</td><td>PyTorch 2.0+</td><td>PyTorch 2.5.1 + Torchvision 0.20.1</td></tr>
                <tr><td>Web Framework</td><td>FastAPI 0.100+</td><td>FastAPI 0.115+ with ASGI Uvicorn</td></tr>
            </tbody>
        </table>
        <p class="fig-caption text-center">Table 3.1: System Hardware and Software Deployment Specifications</p>
    </div>

    <!-- ================= CHAPTER 4: PROJECT DESIGN ================= -->
    <div class="page">
        <h1 class="section-title">CHAPTER 4: PROJECT DESIGN</h1>
        
        <h2 class="subsection-title">4.1 System Architecture Overview</h2>
        <p>
            DeepScan implements an asynchronous pipeline connecting an interactive client UI, an automated face gatekeeper, dual deep convolutional backbones, and calibrated score fusion.
        </p>

        <div class="fig-box">
            <img src="/static/fig_main_benchmark.png" alt="Main Benchmark ROC">
            <div class="fig-caption">Figure 4.1: DeepScan In-Domain Empirical ROC Curves and Decision Distributions on FaceForensics++ (c23)</div>
        </div>

        <h2 class="subsection-title">4.2 Data Flow Diagrams (DFDs)</h2>
        <p>
            <strong>DFD Level 0:</strong> Client Ingests Frame &rarr; [0.0 DeepScan Microservice] &rarr; Forensic Verdict & Heatmap Output.<br>
            <strong>DFD Level 1:</strong> (1.0 Face Gatekeeper) &rarr; (2.0 Preprocessor) &rarr; (3.0 Dual Neural Inference) &rarr; (4.0 Ensemble Fusion) &rarr; (5.0 Grad-CAM Engine) &rarr; (6.0 JSON Response Assembler).
        </p>

        <h2 class="subsection-title">4.3 Dual-Backbone Synergy</h2>
        <table class="academic-table">
            <thead>
                <tr>
                    <th>Feature</th>
                    <th>Legacy Xception</th>
                    <th>EfficientNet-B4</th>
                </tr>
            </thead>
            <tbody>
                <tr><td>Input Size</td><td>299 × 299 × 3</td><td>320 × 320 × 3</td></tr>
                <tr><td>Convolution Style</td><td>Depthwise Separable</td><td>MBConv + Squeeze-and-Excitation</td></tr>
                <tr><td>Specialization</td><td>Boundary seams & splicing edges</td><td>Facial geometry & texture continuity</td></tr>
                <tr><td>Grad-CAM Target</td><td>conv4</td><td>conv_head</td></tr>
            </tbody>
        </table>
        <p class="fig-caption text-center">Table 4.1: Comparison of Neural Architectural Parameters</p>
    </div>

    <!-- ================= CHAPTER 5: RESULTS ================= -->
    <div class="page">
        <h1 class="section-title">CHAPTER 5: IMPLEMENTATION & RESULTS</h1>
        
        <h2 class="subsection-title">5.1 In-Domain Empirical Benchmarks (Table I)</h2>
        <table class="academic-table">
            <thead>
                <tr>
                    <th>Model / Method</th>
                    <th>Overall AUC (95% CI)</th>
                    <th>Overall EER</th>
                    <th>Deepfakes</th>
                    <th>Face2Face</th>
                    <th>FaceSwap</th>
                    <th>NeuralTextures</th>
                </tr>
            </thead>
            <tbody>
                <tr><td>Legacy Xception</td><td>0.985 (0.976, 0.992)</td><td>0.059</td><td>0.993</td><td>0.993</td><td>0.987</td><td>0.966</td></tr>
                <tr><td>EfficientNet-B4</td><td>0.983 (0.975, 0.991)</td><td>0.056</td><td>0.992</td><td>0.991</td><td>0.988</td><td>0.963</td></tr>
                <tr class="highlight-row"><td>Probability Average Fusion</td><td>0.989 (0.981, 0.994)</td><td>0.044</td><td>0.996</td><td>0.996</td><td>0.990</td><td>0.971</td></tr>
                <tr><td>Logistic Regression Fusion</td><td>0.987 (0.979, 0.993)</td><td>0.049</td><td>0.995</td><td>0.995</td><td>0.989</td><td>0.968</td></tr>
            </tbody>
        </table>
        <p class="fig-caption text-center">Table 5.1: In-Domain Video-Level Benchmark on FaceForensics++ (c23, N = 698, B = 2,000 paired bootstraps)</p>

        <div class="fig-box">
            <img src="/static/fig_holdout_generalization.png" alt="LOCO Curves">
            <div class="fig-caption">Figure 5.2: Leave-One-Manipulation-Out (LOCO) Generalization Drop Across Unseen Folds</div>
        </div>

        <h2 class="subsection-title">5.2 Statistical Significance & Generalization Summary</h2>
        <ul>
            <li><strong>Bootstrap Hypothesis Confirmed ($p &lt; 0.05$):</strong> Paired bootstrap testing ($B = 2,000$) reveals a mean AUC improvement of $+0.0021$ (95% CI: $[+0.0001, +0.0045]$), strictly excluding zero.</li>
            <li><strong>LOCO Transfer Gap:</strong> EfficientNet-B4 transfers +4.7% better than Xception on unseen methods. However, classical 3D mesh reenactment (FaceSwap) exhibits catastrophic transfer failure across all architectures (AUC ~0.45).</li>
            <li><strong>FastAPI Efficiency:</strong> Sub-second inference latency (~120ms on GPU, ~700ms on CPU).</li>
        </ul>
    </div>

    <!-- ================= CHAPTER 6 & VIVA DEFENSE ================= -->
    <div class="page">
        <h1 class="section-title">CHAPTER 6: CONCLUSION & VIVA DEFENSE</h1>
        
        <h2 class="subsection-title">6.1 Conclusion & Future Work</h2>
        <p>
            The DeepScan mini-project delivers an empirical, production-grade deepfake forensic system. By combining Xception and EfficientNet-B4 with automated geometric gatekeeping, the framework achieves top in-domain AUC (0.989) while eliminating false positives on non-face inputs. Future extensions include spatio-temporal video transformers and audio-visual lip synchronization.
        </p>

        <h2 class="subsection-title">6.2 Top Technical Viva-Voce Questions & Answers</h2>
        <div style="background: #f8fafc; border-left: 3px solid #000; padding: 8px 12px; margin-bottom: 10px;">
            <strong>Q1: Why combine Xception and EfficientNet-B4?</strong><br>
            <em>Ans:</em> Xception uses Depthwise Separable Convolutions to detect high-frequency spatial boundary splicing seams. EfficientNet-B4 uses compound scaling to model global facial landmarks and biological textures. Combining them eliminates single-model blind spots.
        </div>
        <div style="background: #f8fafc; border-left: 3px solid #000; padding: 8px 12px; margin-bottom: 10px;">
            <strong>Q2: Why did an uploaded stick figure show 'Real' previously?</strong><br>
            <em>Ans:</em> Deepfake detectors are binary classifiers trained to identify face-swap synthesis seams. A stick figure lacks synthesis seams, which an unguided model evaluates as "unmanipulated" (Real). We resolved this with an automated OpenCV Haar-Cascade Forensic Face Gatekeeper.
        </div>
        <div style="background: #f8fafc; border-left: 3px solid #000; padding: 8px 12px;">
            <strong>Q3: Why evaluate K=10 frames in benchmark vs K=1 live?</strong><br>
            <em>Ans:</em> Benchmark evaluations require video-level consistency across N=698 videos (2,000 paired bootstraps) without temporal flicker. Live web demonstrations require sub-second latency (&lt;150ms); hence the live engine processes single face crops (K=1) while maintaining the exact same ensemble decision boundary ($P_{\\text{avg}} \\ge 0.50$).
        </div>

        <div style="margin-top: 40px; border-top: 1px solid #94a3b8; padding-top: 12px; text-align: center;">
            <p class="italic" style="font-size: 10pt; color: #475569; margin: 0;">
                Department of Computer Science & Engineering • Dr. AITD Kanpur • Dr. APJ Abdul Kalam Technical University, Lucknow
            </p>
        </div>
    </div>

</body>
</html>
"""

with open("templates/mini_report.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("[DeepScan] Successfully updated templates/mini_report.html with Chapter 3, /static/ images, and KaTeX!")
