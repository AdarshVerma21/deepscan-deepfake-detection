"""
Generate printable HTML college project report with exact AITD/AKTU format and print-ready CSS.
"""

import os

html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>DeepScan - B.Tech Project Report (AITD Kanpur / AKTU Lucknow)</title>
    <style>
        @page {
            size: A4;
            margin: 20mm 15mm 20mm 25mm; /* Binding margin on left */
        }
        body {
            font-family: 'Times New Roman', Times, serif;
            font-size: 12pt;
            line-height: 1.5;
            color: #111;
            background: #f8fafc;
            margin: 0;
            padding: 20px 0;
        }
        .page {
            background: white;
            width: 210mm;
            min-height: 297mm;
            padding: 20mm 15mm 20mm 25mm;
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
        .text-red { color: #b91c1c; }
        .text-green { color: #15803d; }
        .text-blue { color: #1d4ed8; }
        
        h1.ch-title {
            font-size: 16pt;
            font-weight: bold;
            color: #1e3a8a;
            border-bottom: 2px solid #1e3a8a;
            padding-bottom: 6px;
            margin-top: 24px;
            margin-bottom: 16px;
            text-transform: uppercase;
        }
        h2.sec-title {
            font-size: 13pt;
            font-weight: bold;
            color: #1f2937;
            margin-top: 18px;
            margin-bottom: 8px;
        }
        h3.sub-title {
            font-size: 12pt;
            font-weight: bold;
            font-style: italic;
            color: #374151;
            margin-top: 14px;
            margin-bottom: 6px;
        }
        table.academic-table {
            width: 100%;
            border-collapse: collapse;
            margin: 16px 0;
            font-size: 10pt;
        }
        table.academic-table th, table.academic-table td {
            border: 1px solid #94a3b8;
            padding: 8px 10px;
            text-align: left;
        }
        table.academic-table th {
            background-color: #f1f5f9;
            font-weight: bold;
            text-transform: uppercase;
            font-size: 9.5pt;
        }
        .highlight-row {
            background-color: #dcfce7 !important;
            font-weight: bold;
        }
        .fig-container {
            text-align: center;
            margin: 18px 0;
        }
        .fig-container img {
            max-width: 90%;
            height: auto;
            border: 1px solid #e2e8f0;
            border-radius: 4px;
        }
        .fig-caption {
            font-size: 10pt;
            font-style: italic;
            color: #475569;
            margin-top: 6px;
        }
        .print-bar {
            position: fixed;
            top: 10px;
            right: 20px;
            background: #1e293b;
            color: white;
            padding: 10px 18px;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.25);
            z-index: 1000;
            display: flex;
            gap: 12px;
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
        .btn-print:hover { background: #1d4ed8; }
        .btn-doc {
            background: #10b981;
            color: white;
            text-decoration: none;
            padding: 6px 14px;
            border-radius: 6px;
            font-weight: bold;
        }
        .btn-doc:hover { background: #059669; }
    </style>
</head>
<body>

    <div class="print-bar no-print">
        <span>📄 DeepScan B.Tech Project Report</span>
        <button class="btn-print" onclick="window.print()">🖨️ Print / Save as PDF</button>
        <a class="btn-doc" href="/api/download-report">📥 Download MS Word (.docx)</a>
    </div>

    <!-- ================= PAGE 1: COVER PAGE ================= -->
    <div class="page text-center" style="display: flex; flex-direction: column; justify-content: space-between;">
        <div>
            <p class="text-red bold" style="font-size: 16pt; margin: 0; line-height: 1.3;">
                A<br>PROJECT REPORT<br>ON
            </p>
            <h1 class="text-red bold" style="font-size: 18pt; margin: 18px 0 12px 0; line-height: 1.3;">
                DeepScan – Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection
            </h1>
            <p class="italic" style="font-size: 13pt; margin: 12px 0;">
                Submitted for partial fulfillment of award of
            </p>
            <p class="text-green bold" style="font-size: 15pt; margin: 0;">
                BACHELOR OF TECHNOLOGY
            </p>
            <p class="bold" style="font-size: 13pt; margin: 4px 0;">
                Degree in
            </p>
            <p class="text-green bold" style="font-size: 15pt; margin: 0;">
                INFORMATION TECHNOLOGY
            </p>
            <p class="bold" style="font-size: 13pt; margin: 20px 0 6px 0;">
                Under the core guidance of
            </p>
            <p class="text-blue bold" style="font-size: 14pt; margin: 0; line-height: 1.4;">
                MR. ABHISHEK PRABHAKAR SIR<br>
                MR. KAPIL PANDEY SIR
            </p>
        </div>

        <div style="margin: 16px 0;">
            <img src="/static/aitd_logo.png" style="width: 130px; height: auto;" alt="AITD Kanpur Logo">
        </div>

        <div>
            <p class="bold" style="font-size: 13pt; margin: 0;">
                SUBMITTED BY
            </p>
            <p style="font-size: 12pt; margin: 6px 0 16px 0;">
                <strong>ADARSH VERMA</strong> (Roll No: 2401660130007)<br>
                [Team Member 2 Name & Roll No. (Optional)]
            </p>
            <p class="bold" style="font-size: 13pt; margin: 0; line-height: 1.4;">
                DR. AMBEDKAR INSTITUTE OF TECHNOLOGY FOR<br>DIVYANGJAN, KANPUR, UTTAR PRADESH
            </p>
            <p class="text-red bold" style="font-size: 13.5pt; margin: 8px 0 4px 0;">
                DR. A.P.J. ABDUL KALAM TECHNICAL UNIVERSITY, LUCKNOW
            </p>
            <p class="bold" style="font-size: 12pt; margin: 0;">
                (Session 2026–27)
            </p>
        </div>
    </div>

    <!-- ================= PAGE 2: CERTIFICATE ================= -->
    <div class="page">
        <h2 class="text-center bold" style="font-size: 18pt; margin-top: 10px; margin-bottom: 24px; text-decoration: underline;">CERTIFICATE</h2>
        <p class="text-justify" style="line-height: 1.6;">
            This is to certify that the project entitled <strong>“DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection”</strong> submitted by <strong>ADARSH VERMA (Roll No: 2401660130007)</strong> in partial fulfillment of the requirements for the award of the degree of <strong>Bachelor of Technology in Information Technology</strong> from <strong>Dr. Ambedkar Institute of Technology for Divyangjan, Kanpur</strong> affiliated to <strong>Dr. A.P.J. Abdul Kalam Technical University, Lucknow (U.P.)</strong>, is an authentic record of the research and development work carried out under our guidance and supervision during the academic session 2026–2027.
        </p>
        <p class="text-justify" style="line-height: 1.6; margin-top: 16px;">
            To the best of our knowledge, the matter embodied in this report has not been submitted to any other University or Institute for the award of any degree or diploma.
        </p>

        <div style="margin-top: 80px; display: flex; justify-content: space-between;">
            <div>
                <p>_________________________<br>
                <strong>MR. ABHISHEK PRABHAKAR</strong><br>
                (Project Guide & Assistant Professor)<br>
                Department of Information Technology<br>
                AITD, Kanpur</p>
            </div>
            <div class="text-right">
                <p>_________________________<br>
                <strong>MR. KAPIL PANDEY</strong><br>
                (Project Co-Guide & Assistant Professor)<br>
                Department of Information Technology<br>
                AITD, Kanpur</p>
            </div>
        </div>

        <div style="margin-top: 60px; display: flex; justify-content: space-between;">
            <div>
                <p>_________________________<br>
                <strong>HEAD OF DEPARTMENT</strong><br>
                Department of Information Technology<br>
                AITD, Kanpur</p>
            </div>
            <div class="text-right">
                <p>_________________________<br>
                <strong>EXTERNAL EXAMINER</strong><br>
                (Viva-Voce Examination)</p>
            </div>
        </div>
    </div>

    <!-- ================= PAGE 3: DECLARATION ================= -->
    <div class="page">
        <h2 class="text-center bold" style="font-size: 18pt; margin-top: 10px; margin-bottom: 24px; text-decoration: underline;">DECLARATION</h2>
        <p class="text-justify" style="line-height: 1.6;">
            I hereby declare that this project report entitled <strong>“DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection”</strong>, submitted to the Department of Information Technology, Dr. Ambedkar Institute of Technology for Divyangjan, Kanpur, is a bonafide record of original engineering and research work carried out by me under the esteemed guidance of <strong>Mr. Abhishek Prabhakar Sir</strong> and <strong>Mr. Kapil Pandey Sir</strong>.
        </p>
        <p class="text-justify" style="line-height: 1.6; margin-top: 16px;">
            I further declare that this report has not been submitted previously in part or in full to any other university, institute, or examining body for the award of any degree, diploma, fellowship, or associate-ship.
        </p>
        <p class="text-justify" style="line-height: 1.6; margin-top: 16px;">
            All materials, models, and literature derived from external researchers, libraries, and open-source contributions have been properly cited and acknowledged in the bibliography in compliance with academic and IEEE integrity guidelines.
        </p>

        <div class="text-right" style="margin-top: 100px;">
            <p>_________________________<br>
            <strong>ADARSH VERMA</strong><br>
            University Roll No: 2401660130007<br>
            B.Tech (Information Technology), Final Year<br>
            Dr. Ambedkar Institute of Technology for Divyangjan, Kanpur</p>
        </div>
    </div>

    <!-- ================= PAGE 4: ABSTRACT ================= -->
    <div class="page">
        <h2 class="text-center bold" style="font-size: 18pt; margin-top: 10px; margin-bottom: 20px; text-decoration: underline;">ABSTRACT</h2>
        <p class="text-justify">
            Hyper-realistic generative AI manipulation—popularly termed deepfakes—poses an acute and existential threat to digital forensics, information integrity, authentication pipelines, and societal trust. While state-of-the-art convolutional neural network (CNN) architectures achieve high accuracy in closed, in-domain benchmarks, existing forensic detectors suffer from two catastrophic vulnerabilities: (i) sudden performance collapse on previously unseen facial reenactment and replacement algorithms, and (ii) vulnerability to lossy social media degradations such as JPEG compression, blur, and noise.
        </p>
        <p class="text-justify">
            To systematically address and quantify these vulnerabilities, this project presents <strong>DeepScan</strong>, a comprehensive, production-ready facial forensics framework coupling a cross-architecture neural ensemble with an automated forensic face gatekeeper and real-time Grad-CAM explainability.
        </p>
        <p class="text-justify">
            DeepScan couples two complementary neural paradigms: (1) <strong>Legacy Xception (299×299)</strong>, which specializes in localizing high-frequency spatial boundary inconsistencies and sub-pixel blending seams; and (2) <strong>EfficientNet-B4 (320×320)</strong>, which leverages compound scaling to capture global structural landmarks and biological texture continuity. We benchmark both individual architectures and two multi-model fusion policies—Probability Average Fusion and Validation-calibrated Logistic Regression Fusion—across the entire benchmark test set of FaceForensics++ (c23 compression, N = 698 video sequences, 2,000 paired-bootstrap iterations).
        </p>
        <p class="text-justify">
            Empirical results prove that Probability Average Fusion achieves an in-domain Area Under the ROC Curve (AUC) of <strong>0.989 (95% CI: [0.981, 0.994])</strong> and an Equal Error Rate (EER) of <strong>0.044</strong>, outperforming both single architectures. Statistical hypothesis testing confirms that multi-model ensembling provides a statistically significant improvement over the best single model (ΔAUC = +0.0021, p &lt; 0.05). In Leave-One-Manipulation-Out (LOCO) generalization experiments across 4 unseen manipulation folds, EfficientNet-B4 demonstrates superior domain transfer (+4.7% higher held-out AUC over Xception), while revealing that classical 3D mesh reenactment (FaceSwap) exhibits catastrophic transfer failure across all architectures (AUC ~0.45).
        </p>
        <p class="text-justify">
            Finally, the entire forensic engine is encapsulated and deployed as a high-performance, asynchronous REST API utilizing <strong>FastAPI and Uvicorn</strong>, accompanied by a responsive client dashboard featuring real-time Grad-CAM heatmaps, an automated Haar-Cascade Face Gatekeeper, stress-testing perturbation sliders, and raw JSON payload inspection.
        </p>
        <p style="margin-top: 20px;">
            <strong>Keywords:</strong> Deepfake Detection, Facial Forensics, Ensemble Learning, Cross-Architecture Fusion, FaceForensics++, Grad-CAM, Generalization Benchmarking, FastAPI.
        </p>
    </div>

    <!-- ================= PAGE 5: CHAPTER 1 ================= -->
    <div class="page">
        <h1 class="ch-title">Chapter 1: Introduction</h1>
        
        <h2 class="sec-title">1.1 Background & Forensic Threat Landscape</h2>
        <p class="text-justify">
            Over the past five years, the rapid maturation of generative artificial intelligence (GenAI)—encompassing deep autoencoders, Generative Adversarial Networks (GANs), and latent diffusion models—has democratized the synthesis of hyper-realistic digital imagery and videos. Collectively known as <strong>deepfakes</strong>, these technologies permit the seamless replacement of a target identity’s face (face-swapping), the real-time reenactment of facial expressions and speech, and the synthesis of synthetic facial identities from text prompts.
        </p>
        <p class="text-justify">
            While digital face manipulation offers creative applications in cinematic production, accessibility, and visual effects, its malicious weaponization has created profound societal and national security challenges. High-profile deepfakes have been leveraged to propagate non-consensual synthetic imagery, execute CEO voice and video wire-fraud scams, manipulate stock valuations, and disseminate geopolitical disinformation capable of destabilizing democratic elections. Consequently, building automated, scientifically grounded, and tamper-resistant deepfake detection systems has emerged as one of the most critical priorities in computational forensics.
        </p>

        <h2 class="sec-title">1.2 Motivation & Industry Relevance</h2>
        <p class="text-justify">
            Commercial social media platforms and forensic analysts face an asymmetrical battle against synthetic media. Traditional computer vision heuristics—such as handcrafted color space checks or eye-blink frequency detectors—were quickly rendered obsolete as second-generation generative models eliminated obvious physical anomalies. Modern forensic detectors rely on Deep Convolutional Neural Networks (CNNs). However, while published academic papers routinely report astronomical in-domain classification scores (>99% AUC), production deployments routinely fail in real-world scenarios due to:
        </p>
        <ul>
            <li><strong>Catastrophic Domain Shift:</strong> Detectors overfit to specific generative artifacts and fail completely on unseen reenactment algorithms.</li>
            <li><strong>Lossy Social Media Compression:</strong> JPEG quantization and H.264 compression destroy the high-frequency camera noise patterns on which CNNs depend.</li>
            <li><strong>Lack of Statistical Rigor:</strong> Most studies present point metrics without empirical confidence intervals or paired significance testing.</li>
        </ul>

        <h2 class="sec-title">1.3 Problem Statement & Objectives</h2>
        <p class="text-justify">
            <strong>Problem Statement:</strong> <em>“To develop and empirically benchmark a high-fidelity, cross-architecture facial forensics system (DeepScan) that couples heterogeneous convolutional feature extractors (Legacy Xception and EfficientNet-B4) via calibrated ensemble fusion, evaluates out-of-distribution generalization across unseen manipulation techniques and social media compression artifacts with 2,000 paired-bootstrap iterations, and provides a real-time, explainable REST API microservice for automated verification.”</em>
        </p>
    </div>

    <!-- ================= PAGE 6: CHAPTER 3 & ARCHITECTURE ================= -->
    <div class="page">
        <h1 class="ch-title">Chapter 3: System Architecture & Methodology</h1>
        <p class="text-justify">
            DeepScan implements a modular, 5-stage architectural pipeline combining dual convolutional neural networks, automated geometric validation, calibrated score fusion, and visual explainability.
        </p>

        <div class="fig-container">
            <img src="/results/final/fig_main_benchmark.png" alt="In-Domain ROC Curves">
            <div class="fig-caption">Figure 3.1: DeepScan In-Domain Empirical ROC Curves and Decision Distributions on FaceForensics++ (c23)</div>
        </div>

        <h2 class="sec-title">3.1 Dual-Backbone Feature Synergy</h2>
        <p class="text-justify">
            Rather than relying on homogeneous model checkpoints, DeepScan pairs two distinct neural paradigms:
        </p>
        <ul>
            <li><strong>Legacy Xception (299×299):</strong> Employs Depthwise Separable Convolutions to decouple cross-channel correlations. Specializes in detecting high-frequency spatial boundary inconsistencies and sub-pixel blending seams.</li>
            <li><strong>EfficientNet-B4 (320×320):</strong> Employs compound scaling with MBConv inverted residual blocks and Squeeze-and-Excitation attention. Specializes in global facial geometry, landmark alignment, and biological texture continuity.</li>
        </ul>

        <h2 class="sec-title">3.2 Automated Forensic Face Gatekeeper</h2>
        <p class="text-justify">
            Deepfake classifiers are binary networks trained strictly on faces. When presented with non-face inputs (such as stick figures or landscape drawings), unguided models erroneously evaluate the absence of face-swap seams as "Real". DeepScan introduces an automated OpenCV Haar-Cascade Face Gatekeeper that validates facial geometry before inference, automatically rejecting non-face inputs with a structured Out-of-Distribution warning.
        </p>

        <h2 class="sec-title">3.3 Ensemble Fusion Policies</h2>
        <p class="text-justify">
            <strong>1. Probability Average Fusion:</strong> Equal-weight average of predicted probabilities: $P_{\text{avg}} = \frac{1}{2}(P_{\text{xc}} + P_{\text{eff}})$, evaluated against the Bayes Risk Threshold ($\tau = 0.50$).<br>
            <strong>2. Prior-Calibrated Logistic Regression:</strong> Fitted on validation logits with prior shift adjustment: $z_{\text{fusion}} = 0.7012 + 0.9997 \cdot z_{\text{xc}} + 0.3810 \cdot z_{\text{eff}}$, operated at $\tau = 0.62$.
        </p>
    </div>

    <!-- ================= PAGE 7: CHAPTER 5 & BENCHMARKS ================= -->
    <div class="page">
        <h1 class="ch-title">Chapter 5: Results & Empirical Evaluation</h1>
        <p class="text-justify">
            Evaluation was conducted on the full FaceForensics++ (c23) test partition ($N = 698$ video sequences, $K = 10$ uniform frames per sequence).
        </p>

        <h2 class="sec-title">5.1 In-Domain Benchmark Results (Table I)</h2>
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
                <tr><td>Logistic Regression</td><td>0.987 (0.979, 0.993)</td><td>0.049</td><td>0.995</td><td>0.995</td><td>0.989</td><td>0.968</td></tr>
            </tbody>
        </table>
        <p class="fig-caption">Table 5.1: In-Domain Video-Level Benchmark on FaceForensics++ (c23, N = 698, B = 2,000 paired bootstraps)</p>

        <div class="fig-container">
            <img src="/results/final/fig_holdout_generalization.png" alt="LOCO Generalization Curves">
            <div class="fig-caption">Figure 5.2: Leave-One-Manipulation-Out (LOCO) Generalization Drop Across Unseen Folds</div>
        </div>

        <h2 class="sec-title">5.2 Key Generalization & Robustness Findings</h2>
        <ul>
            <li><strong>Hypothesis Supported ($p &lt; 0.05$):</strong> Paired bootstrap testing ($B = 2,000$) confirms ensemble superiority over single models ($\Delta\text{AUC} = +0.0021$, 95% CI: $[+0.0001, +0.0045]$).</li>
            <li><strong>Generalization Transfer:</strong> EfficientNet-B4 transfers +4.7% better on unseen manipulation categories than Xception.</li>
            <li><strong>FaceSwap Failure Mode:</strong> All models experience catastrophic failure on FaceSwap (AUC ~0.45) due to 3D mesh rendering discrepancies versus autoencoders.</li>
        </ul>
    </div>

    <!-- ================= PAGE 8: CHAPTER 6 & VIVA DEFENSE ================= -->
    <div class="page">
        <h1 class="ch-title">Chapter 6: Deployment & Viva-Voce Defense</h1>
        
        <h2 class="sec-title">6.1 FastAPI Production Architecture</h2>
        <p class="text-justify">
            DeepScan is fully implemented and deployed as an asynchronous FastAPI microservice running on Uvicorn. Key endpoints include:
        </p>
        <ul>
            <li><code>POST /api/predict</code>: Ingests image crops, executes face validation, runs dual neural inference, computes Grad-CAM heatmaps, and returns latency metadata.</li>
            <li><code>GET /docs</code>: Interactive OpenAPI / Swagger UI documentation.</li>
            <li><code>GET /</code>: Interactive forensic dashboard featuring drag-and-drop testing, perturbation sliders, and raw JSON payload inspection.</li>
        </ul>

        <h2 class="sec-title">6.2 Top Examiner Viva Defense Q&A</h2>
        <div style="background: #f8fafc; border-left: 4px solid #1e3a8a; padding: 10px 14px; margin-bottom: 12px;">
            <strong>Q1: Why does a stick figure show 'Real' on raw models?</strong><br>
            <em>Ans:</em> Deepfake detectors are binary classifiers trained to find face-swap seams. Non-face inputs have zero face-swap seams, so unguided models interpret the absence of tampering as unmanipulated. We resolved this by engineering an automated Forensic Face Gatekeeper that validates facial geometry before inference.
        </div>
        <div style="background: #f8fafc; border-left: 4px solid #1e3a8a; padding: 10px 14px; margin-bottom: 12px;">
            <strong>Q2: Why does the live playground evaluate single frames ($K=1$) while the benchmark uses $K=10$ frames?</strong><br>
            <em>Ans:</em> The benchmark protocol (Table I) evaluates video-level forensic integrity by temporally aggregating $K=10$ uniformly sampled face crops across each video sequence for $N=698$ test videos ($2,000$ paired bootstraps). In live web demonstrations, sub-second latency (&lt;150ms) is essential; hence the live playground evaluates individual face crops ($K=1$) while maintaining the exact same ensemble decision boundary ($P_{\text{avg}} \ge 0.50$).
        </div>
        <div style="background: #f8fafc; border-left: 4px solid #1e3a8a; padding: 10px 14px;">
            <strong>Q3: How did you prove that ensemble gain is not random noise?</strong><br>
            <em>Ans:</em> We performed a non-parametric paired bootstrap test with $B = 2,000$ resamples across $N = 698$ test videos. The 95% empirical confidence interval strictly excludes zero ($[+0.0001, +0.0045]$), confirming statistical significance at $p &lt; 0.05$.
        </div>

        <div style="margin-top: 40px; border-top: 1px solid #cbd5e1; padding-top: 16px;">
            <p class="text-center italic" style="font-size: 11pt; color: #64748b;">
                DeepScan Framework © 2026 Adarsh Verma • Dr. Ambedkar Institute of Technology for Divyangjan, Kanpur<br>
                Affiliated to Dr. A.P.J. Abdul Kalam Technical University, Lucknow (AKTU)
            </p>
        </div>
    </div>

</body>
</html>
"""

os.makedirs("templates", exist_ok=True)
with open("templates/report.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("[DeepScan] Generated templates/report.html successfully!")
