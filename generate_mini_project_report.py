"""
Generate DeepScan Mini-Project Report strictly adhering to Dr. AITD Kanpur CSE Department Guidelines:
- Margins: Top 1 in, Left 1.25 in, Bottom 1 in, Right 1 in
- Font: Times New Roman 12 pt, 1.5 line spacing
- Sections: 14 pt Bold Left Aligned (CAPITAL LETTERS)
- Subsections: 12 pt Bold Left Aligned (Title Case)
- Exact Preliminary Pages: Certificate of Approval, Candidate Declaration, Acknowledgement (Mr. Srinath Dwivedi), Abstract, Contents, List of Figures, List of Tables.
- Full Chapters:
    CHAPTER 1: INTRODUCTION (1.1 Objective, 1.2 Project Overview, 1.3 Benefits & Advantages, 1.4 Scope)
    CHAPTER 2: SYSTEM ANALYSIS (2.1 Introduction, 2.2 Feasibility Study, 2.3 Project Scheduling)
    CHAPTER 3: REQUIREMENT ANALYSIS & SPECIFICATION (3.1 SRS, 3.2 Functional & Non-Functional, 3.3 Hardware/Software)
    CHAPTER 4: PROJECT DESIGN (4.1 Architecture, 4.2 ER Diagram / Data Model, 4.3 DFD Level 0, 1, 2, 4.4 Flow Diagram, 4.5 Dual-Backbone & Gatekeeper)
    CHAPTER 5: IMPLEMENTATION & RESULTS (5.1 In-Domain Benchmarks, 5.2 Bootstrap Significance, 5.3 LOCO Matrix, 5.4 Robustness Curves, 5.5 FastAPI System)
    CHAPTER 6: CONCLUSION & FUTURE WORK (6.1 Conclusion, 6.2 Future Work)
    REFERENCES (IEEE Format)
    APPENDIX: VIVA-VOCE DEFENSE GUIDE
"""

import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill_hex)
    tcPr.append(shd)

def add_footer_page_number(run):
    fldSimple = OxmlElement('w:fldSimple')
    fldSimple.set(qn('w:instr'), 'PAGE')
    run._r.append(fldSimple)

def generate_report():
    doc = Document()

    # 1. Page Dimensions & Margins (Standard A4: 210mm x 297mm)
    # Margins: Top 1 in (25mm), Left 1.25 in (32mm), Bottom 1 in (25mm), Right 1 in (25mm)
    for section in doc.sections:
        section.page_width = Inches(8.27)
        section.page_height = Inches(11.69)
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1.0)

    # 2. Base Normal Style: Times New Roman, 12 pt, 1.5 line spacing
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Times New Roman'
    normal_style.font.size = Pt(12)
    normal_style.font.color.rgb = RGBColor(0, 0, 0)
    normal_style.paragraph_format.line_spacing = 1.5
    normal_style.paragraph_format.space_after = Pt(6)

    # -------------------------------------------------------------------------
    # COVER PAGE (Exact AITD CSE Mini-Project Template)
    # -------------------------------------------------------------------------
    p_cov = doc.add_paragraph()
    p_cov.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cov.paragraph_format.space_before = Pt(20)
    p_cov.paragraph_format.space_after = Pt(12)
    r = p_cov.add_run("A mini-Project report\nOn\n")
    r.font.size = Pt(16)
    r.font.bold = True

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(20)
    r_t = p_title.add_run("“DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection”")
    r_t.font.size = Pt(16)
    r_t.font.bold = True

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.line_spacing = 1.3
    p_sub.paragraph_format.space_after = Pt(24)
    r_s = p_sub.add_run(
        "Submitted in partial fulfillment of the requirements for the award of degree of\n"
        "Bachelor of Technology\n"
        "in\n"
        "Computer Science & Engineering\n"
    )
    r_s.font.size = Pt(13)
    r_s.font.bold = True

    # Submitted By & Under Guidance
    p_names = doc.add_paragraph()
    p_names.paragraph_format.line_spacing = 1.4
    p_names.paragraph_format.space_after = Pt(20)

    r_by_lbl = p_names.add_run("Submitted by:\n")
    r_by_lbl.font.bold = True
    r_by_lbl.font.size = Pt(12)

    r_stus = p_names.add_run(
        "1. Adarsh Verma (Roll No: 2401660130007)\n"
        "2. Student Name 2 (Roll No: 21016601300XX)\n"
        "3. Student Name 3 (Roll No: 21016601300XX)\n\n"
    )
    r_stus.font.size = Pt(12)

    r_guid_lbl = p_names.add_run("Under the guidance of:\n")
    r_guid_lbl.font.bold = True
    r_guid_lbl.font.size = Pt(12)

    r_guide = p_names.add_run("Mr. Srinath Dwivedi (HOD & Assistant Professor)\nDepartment of Computer Science & Engineering")
    r_guide.font.size = Pt(12)

    # Logo
    if os.path.exists("static/aitd_logo.png"):
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_before = Pt(10)
        p_logo.paragraph_format.space_after = Pt(14)
        p_logo.add_run().add_picture("static/aitd_logo.png", width=Inches(1.3))

    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.line_spacing = 1.3
    r_inst = p_inst.add_run(
        "Department of Computer Science & Engineering\n"
        "Dr. Ambedkar Institute of Technology for Divyangjan, Kanpur\n"
        "Dr. A.P.J. Abdul Kalam Technical University, Lucknow\n"
        "Session 2024–2025"
    )
    r_inst.font.bold = True
    r_inst.font.size = Pt(12)

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # Helper formatting functions
    # -------------------------------------------------------------------------
    def add_prelim_title(title_text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(18)
        run = p.add_run(title_text)
        run.font.size = Pt(14)
        run.font.bold = True
        return p

    def add_section(sec_title):
        # Guideline: Sections: 14 pts bold left aligned (Capital Letters)
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(8)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(sec_title.upper())
        run.font.size = Pt(14)
        run.font.bold = True
        return p

    def add_subsection(sub_title):
        # Guideline: Subsections: 12 pts bold left aligned (Title case)
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(sub_title)
        run.font.size = Pt(12)
        run.font.bold = True
        return p

    def add_bullet(label, text):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.5
        r_b = p.add_run(label + ": ")
        r_b.font.bold = True
        p.add_run(text)
        return p

    # -------------------------------------------------------------------------
    # 1. CERTIFICATE OF APPROVAL (Exact Wording from User's Prompt)
    # -------------------------------------------------------------------------
    add_prelim_title("CERTIFICATE OF APPROVAL")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.add_run(
        "This is certified that "
    )
    r1 = p.add_run("Adarsh Verma (Roll No. 2401660130007), Student 2 (Roll No. 21016601300XX) and Student 3 (Roll No. 21016601300XX)")
    r1.font.bold = True
    p.add_run(
        " have successfully completed the mini project entitled: "
    )
    r2 = p.add_run("“DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection”")
    r2.font.bold = True
    p.add_run(
        "\nUnder the able guidance of "
    )
    r3 = p.add_run("Mr. Srinath Dwivedi")
    r3.font.bold = True
    p.add_run(
        " toward the fulfillment of the degree course in "
    )
    r4 = p.add_run("Computer Science & Engineering")
    r4.font.bold = True
    p.add_run(
        " at Dr. Ambedkar Institute of Technology for Divyangjan, Kanpur affiliated to Dr. A.P.J. Abdul Kalam Technical University, Lucknow."
    )

    doc.add_paragraph().paragraph_format.space_before = Pt(60)

    # Signatures
    sig_tab = doc.add_table(rows=1, cols=2)
    sig_tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig_tab.autofit = True
    c0 = sig_tab.cell(0, 0)
    c0.paragraphs[0].add_run("_________________________\nProject Guide\nMr. Srinath Dwivedi\nAssistant Professor, CSE").font.size = Pt(11)
    c1 = sig_tab.cell(0, 1)
    c1.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    c1.paragraphs[0].add_run("_________________________\nProject Head (HoD)\nMr. Srinath Dwivedi\nDepartment of CSE, AITD").font.size = Pt(11)

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # 2. CANDIDATE DECLARATION (Exact Wording from User's Prompt)
    # -------------------------------------------------------------------------
    add_prelim_title("CANDIDATE DECLARATION")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.add_run(
        "I hereby certify that the work which is being presented in the report, entitled "
    )
    r = p.add_run("“DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection”")
    r.font.bold = True
    p.add_run(
        ", in the partial fulfillment of the requirement for the Bachelor in Technology and submitted to the institution is an authentic record of my own work carried out during the period "
    )
    p.add_run("January 2025 to June, 2025").font.bold = True
    p.add_run(
        " under the supervision of "
    )
    p.add_run("Mr. Srinath Dwivedi").font.bold = True
    p.add_run(
        ".\n\n"
        "The matter presented in this report has not been submitted elsewhere for any degree from any Institutions."
    )

    p_dt = doc.add_paragraph()
    p_dt.paragraph_format.space_before = Pt(30)
    p_dt.add_run("Date: ____________________\t\t\tSignature of Candidate: _____________________")

    p_names = doc.add_paragraph()
    p_names.paragraph_format.space_before = Pt(10)
    p_names.add_run(
        "Name of Students:\n"
        "1. Adarsh Verma (Roll No: 2401660130007)\n"
        "2. Student Name 2 (Roll No: 21016601300XX)\n"
        "3. Student Name 3 (Roll No: 21016601300XX)\n"
    )

    p_guide_cert = doc.add_paragraph()
    p_guide_cert.paragraph_format.space_before = Pt(30)
    p_guide_cert.add_run(
        "This is to certify that the above statement made by the candidate is correct to the best of our knowledge.\n\n"
        "Date: ____________________\t\t\tSignature of Project Guide: ____________________\n"
        "\t\t\t\t\t\tMr. Srinath Dwivedi (HOD & Assistant Professor)"
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # 3. ACKNOWLEDGEMENT (Exact Wording from User's Prompt)
    # -------------------------------------------------------------------------
    add_prelim_title("ACKNOWLEDGEMENT")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.add_run(
        "I am fortunate enough to have worked under the able guidance of "
    )
    p.add_run("Mr. Srinath Dwivedi").font.bold = True
    p.add_run(
        ", Computer Science & Engineering, Dr. Ambedkar Institute of Technology for Divyangjan Kanpur. I wish to express my sincere sense of gratitude to him. His painstaking guidance despite a very busy schedule, his inspiring supervision and keen interest, invaluable and tireless devotion, scientific approach and brilliant technological acumen have been a source of tremendous help throughout my mini project.\n\n"
        "I also express my deep and immense gratitude to "
    )
    p.add_run("Mr. Srinath Dwivedi, Head of Department").font.bold = True
    p.add_run(
        ". His scholarly guidance, encouragement, and constructive criticisms have contributed immensely to the successful completion of this work.\n\n"
        "I would like to thank my parents for their love and support. They always believed in me for whatever decision I have made in my life. I would also like to thank my friends for their love and encouragement over the years. Last but not the least, I am thankful to all the members of the CSE Department, AITD Kanpur, for their help and valuable support."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # 4. ABSTRACT
    # -------------------------------------------------------------------------
    add_prelim_title("ABSTRACT")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.add_run(
        "Hyper-realistic generative AI facial manipulation—popularly termed deepfakes—presents an unprecedented threat to digital identity verification, judicial evidence integrity, commercial trust, and cybersecurity. Although individual Convolutional Neural Network (CNN) architectures achieve high accuracy on closed benchmarks, single models suffer from catastrophic generalization collapse on unseen manipulation techniques (such as FaceSwap or NeuralTextures) and vulnerability to lossy social media compression.\n\n"
        "This mini-project presents "
    )
    p.add_run("DeepScan").font.bold = True
    p.add_run(
        ", a multi-architecture facial forensic framework developed in the Department of Computer Science & Engineering, AITD Kanpur. DeepScan couples two complementary neural paradigms: (1) "
    )
    p.add_run("Legacy Xception (299×299)").font.bold = True
    p.add_run(
        ", utilizing depthwise separable convolutions to isolate high-frequency boundary splicing seams; and (2) "
    )
    p.add_run("EfficientNet-B4 (320×320)").font.bold = True
    p.add_run(
        ", utilizing compound scaling to capture global facial landmarks and biological textures. Multi-model fusion is conducted via Probability Average and prior-calibrated Logistic Regression on FaceForensics++ (c23, N = 698 test video sequences).\n\n"
        "Empirical benchmarks demonstrate that Probability Average Fusion achieves a top in-domain Area Under the ROC Curve (AUC) of "
    )
    p.add_run("0.989 (95% CI: [0.981, 0.994])").font.bold = True
    p.add_run(
        " and an Equal Error Rate (EER) of "
    )
    p.add_run("0.044").font.bold = True
    p.add_run(
        ". A 2,000-iteration paired bootstrap hypothesis test proves that ensemble fusion statistically outperforms the single best model (ΔAUC = +0.0021, p < 0.05). Furthermore, an automated Forensic Face Gatekeeper eliminates out-of-distribution false positives on non-face inputs. The framework is deployed as a high-performance asynchronous REST API using "
    )
    p.add_run("FastAPI and Uvicorn").font.bold = True
    p.add_run(
        " with real-time Grad-CAM explainability heatmaps, sub-second latency, and an interactive dashboard."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # 5. LIST OF CONTENTS (Matching Dept Format)
    # -------------------------------------------------------------------------
    add_prelim_title("LIST OF CONTENTS")
    toc_data = [
        ("Certificate of Approval", "i"),
        ("Candidate Declaration", "ii"),
        ("Acknowledgement", "iii"),
        ("Abstract", "iv"),
        ("List of Figures", "vi"),
        ("List of Tables", "vii"),
        ("CHAPTER 1: INTRODUCTION", "1"),
        ("  1.1 Objective", "1"),
        ("  1.2 Project Overview", "2"),
        ("  1.3 Benefits and Advantages", "3"),
        ("  1.4 Scope of Projects", "4"),
        ("CHAPTER 2: SYSTEM ANALYSIS", "5"),
        ("  2.1 Introduction", "5"),
        ("  2.2 Feasibility Study", "5"),
        ("      2.2.1 Technical Feasibility", "6"),
        ("      2.2.2 Operational Feasibility", "6"),
        ("      2.2.3 Economic Feasibility", "7"),
        ("  2.3 Project Scheduling (Milestones & Gantt Chart)", "7"),
        ("CHAPTER 3: REQUIREMENT ANALYSIS & SPECIFICATION", "9"),
        ("  3.1 Software Requirements Specification (SRS)", "9"),
        ("  3.2 Functional Requirements", "10"),
        ("  3.3 Non-Functional Requirements", "11"),
        ("  3.4 Hardware and Software Requirements", "12"),
        ("CHAPTER 4: PROJECT DESIGN", "13"),
        ("  4.1 System Architecture Overview", "13"),
        ("  4.2 Entity-Relationship (ER) Diagram / Data Model", "14"),
        ("  4.3 Data Flow Diagrams (DFD Level 0, Level 1, Level 2)", "15"),
        ("  4.4 Algorithmic Flowchart & Pipeline Illustration", "17"),
        ("  4.5 Dual-Backbone Neural Feature Extractors", "19"),
        ("  4.6 Forensic Face Gatekeeper Architecture", "21"),
        ("  4.7 Grad-CAM Explainability Engine", "22"),
        ("CHAPTER 5: IMPLEMENTATION & EXPERIMENTAL RESULTS", "23"),
        ("  5.1 Dataset Description & Benchmark Protocol", "23"),
        ("  5.2 In-Domain Empirical Benchmarks (Table I)", "24"),
        ("  5.3 Paired Bootstrap Hypothesis Testing (B = 2,000)", "26"),
        ("  5.4 Cross-Manipulation Generalization (LOCO Table II)", "27"),
        ("  5.5 Robustness to Social Media Degradations (Table III)", "29"),
        ("  5.6 FastAPI Microservice Deployment & User Interface", "31"),
        ("CHAPTER 6: CONCLUSION & FUTURE WORK", "33"),
        ("  6.1 Conclusion", "33"),
        ("  6.2 Future Work", "34"),
        ("REFERENCES (IEEE FORMAT)", "35"),
        ("APPENDIX: VIVA-VOCE & DEFENSE GUIDE", "37"),
    ]

    t_toc = doc.add_table(rows=len(toc_data), cols=2)
    t_toc.alignment = WD_TABLE_ALIGNMENT.CENTER
    t_toc.autofit = True
    for idx, (title, pg) in enumerate(toc_data):
        c_t = t_toc.cell(idx, 0)
        c_p = t_toc.cell(idx, 1)
        c_t.paragraphs[0].text = title
        c_p.paragraphs[0].text = pg
        c_p.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        c_t.paragraphs[0].paragraph_format.space_after = Pt(2)
        c_p.paragraphs[0].paragraph_format.space_after = Pt(2)
        if "CHAPTER" in title:
            c_t.paragraphs[0].runs[0].font.bold = True
            c_p.paragraphs[0].runs[0].font.bold = True

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # 6. LIST OF FIGURES & LIST OF TABLES
    # -------------------------------------------------------------------------
    add_prelim_title("LIST OF FIGURES")
    fig_items = [
        ("Figure 4.1", "High-Level End-to-End System Architecture of DeepScan", "14"),
        ("Figure 4.2", "Entity-Relationship (ER) Schema for Forensic Predictions", "15"),
        ("Figure 4.3", "Data Flow Diagram Level 0 (Context Level Diagram)", "16"),
        ("Figure 4.4", "Data Flow Diagram Level 1 (Detailed Ingestion & Inference Flow)", "17"),
        ("Figure 4.5", "End-to-End Algorithmic Processing Flowchart", "18"),
        ("Figure 4.6", "Forensic Face Gatekeeper Haar-Cascade Validation Flow", "21"),
        ("Figure 4.7", "Grad-CAM Boundary Localization on Dual Backbones", "22"),
        ("Figure 5.1", "In-Domain ROC Curves on FaceForensics++ (c23)", "25"),
        ("Figure 5.2", "Paired Bootstrap Difference Distribution (Ensemble vs Single Model)", "26"),
        ("Figure 5.3", "Leave-One-Manipulation-Out (LOCO) Generalization Drop Curves", "28"),
        ("Figure 5.4", "Robustness Degradation Trajectories Across 9 Perturbation Regimes", "30"),
        ("Figure 5.5", "DeepScan Interactive Forensic Web Dashboard (FastAPI)", "32"),
    ]
    t_f = doc.add_table(rows=len(fig_items), cols=3)
    t_f.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (f_num, f_desc, f_pg) in enumerate(fig_items):
        t_f.cell(idx, 0).paragraphs[0].text = f_num
        t_f.cell(idx, 0).paragraphs[0].runs[0].font.bold = True
        t_f.cell(idx, 1).paragraphs[0].text = f_desc
        t_f.cell(idx, 2).paragraphs[0].text = f_pg
        t_f.cell(idx, 2).paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(20)

    add_prelim_title("LIST OF TABLES")
    tbl_items = [
        ("Table 2.1", "Project Schedule Milestones and Gantt Timeline", "8"),
        ("Table 3.1", "Hardware and Software Environment Specifications", "12"),
        ("Table 4.1", "Architectural Parameter Comparison: Xception vs EfficientNet-B4", "20"),
        ("Table 5.1", "In-Domain Benchmark Performance with 95% Bootstrap CIs", "25"),
        ("Table 5.2", "Leave-One-Manipulation-Out (LOCO) Generalization Matrix", "28"),
        ("Table 5.3", "Visual Perturbation Robustness Across 9 Degradation Conditions", "30"),
        ("Table 5.4", "Inference Latency Profile for Single vs Dual Model Pipelines", "32"),
    ]
    t_t = doc.add_table(rows=len(tbl_items), cols=3)
    t_t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (t_num, t_desc, t_pg) in enumerate(tbl_items):
        t_t.cell(idx, 0).paragraphs[0].text = t_num
        t_t.cell(idx, 0).paragraphs[0].runs[0].font.bold = True
        t_t.cell(idx, 1).paragraphs[0].text = t_desc
        t_t.cell(idx, 2).paragraphs[0].text = t_pg
        t_t.cell(idx, 2).paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 1: INTRODUCTION
    # -------------------------------------------------------------------------
    add_section("CHAPTER 1: INTRODUCTION")

    add_subsection("1.1 Objective")
    p = doc.add_paragraph()
    p.add_run(
        "The primary objective of the DeepScan project is to architect, benchmark, and deploy a robust, explainable, and production-ready deepfake facial detection system. The specific technical goals include:\n"
    )
    add_bullet("1. Multi-Backbone Feature Synergy", "Combine Legacy Xception (specialized in spatial boundary seam artifacts) with EfficientNet-B4 (specialized in facial landmarks and biological texture continuity).")
    add_bullet("2. Calibrated Ensemble Decision", "Formulate Probability Average Fusion and prior-adjusted Logistic Regression to optimize classification under Bayes risk.")
    add_bullet("3. Empirical Rigor with Bootstrap Hypothesis Testing", "Evaluate N = 698 video sequences from FaceForensics++ (c23) using 2,000 paired-bootstrap resamples to mathematically confirm ensemble superiority (p < 0.05).")
    add_bullet("4. Out-of-Distribution Safety (Gatekeeper)", "Incorporate automated face detection to reject non-face imagery (e.g. stick figures or sketches) and prevent false 'Real' classifications.")
    add_bullet("5. Microservice REST Deployment", "Provide an asynchronous FastAPI backend capable of sub-second inference with real-time Grad-CAM heatmaps and raw JSON inspection.")

    add_subsection("1.2 Project Overview")
    p = doc.add_paragraph()
    p.add_run(
        "With the proliferation of deep generative models (such as autoencoders, GANs, and diffusion pipelines), synthetic face swaps and expression reenactments have become virtually indistinguishable to the human eye. DeepScan provides a multi-layered defense mechanism that ingest video frames or images, verifies facial presence via Haar Cascades, processes crops through dual convolutional backbones, aggregates predictions, and generates visual heatmaps that highlight manipulated pixel regions."
    )

    add_subsection("1.3 Benefits and Advantages")
    add_bullet("Superior In-Domain Discrimination", "Reaches an overall AUC of 0.989 and an Equal Error Rate (EER) of 0.044 on FaceForensics++ (c23).")
    add_bullet("Fail-Safe Domain Verification", "Prevents false positives on out-of-domain images through an automated Forensic Face Gatekeeper.")
    add_bullet("Transparent Interpretability", "Provides real-time Grad-CAM visual explanations so forensic auditors can verify why a decision was reached.")
    add_bullet("Production-Grade Speed & API", "Exposes high-speed REST endpoints (/api/predict) with sub-second execution duration.")

    add_subsection("1.4 Scope of Projects")
    p = doc.add_paragraph()
    p.add_run(
        "The project encompasses digital facial video forensics across compressed media. It addresses four manipulation classes: Deepfakes (autoencoder face swaps), Face2Face (expression reenactment), FaceSwap (graphics-based mesh transfer), and NeuralTextures (neural rendering). The system is designed for integration into content moderation platforms, law enforcement digital verification units, and media verification workflows."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 2: SYSTEM ANALYSIS
    # -------------------------------------------------------------------------
    add_section("CHAPTER 2: SYSTEM ANALYSIS")

    add_subsection("2.1 Introduction")
    p = doc.add_paragraph()
    p.add_run(
        "System analysis involves evaluating the operational environment, technical prerequisites, and feasibility constraints necessary to design and operationalize a deep learning forensic framework. Because neural networks require substantial tensor computation, careful system analysis ensures sustainable execution on standard laboratory and production hardware."
    )

    add_subsection("2.2 Feasibility Study")
    p = doc.add_paragraph()
    p.add_run("A feasibility study was performed across three dimensions:\n")

    add_bullet("2.2.1 Technical Feasibility", "PyTorch and Timm libraries provide pre-trained model definitions. Dual inference of Xception (299×299) and EfficientNet-B4 (320×320) runs smoothly in GPU memory (<2 GB VRAM) and executes in ~700ms on multi-core CPUs. The project is highly feasible on modern hardware.")
    add_bullet("2.2.2 Operational Feasibility", "The system provides an intuitive web interface built with modern web technologies, allowing non-technical evaluators to drag-and-drop media, view verdicts, toggle Grad-CAM overlays, and inspect API responses without programming knowledge.")
    add_bullet("2.2.3 Economic Feasibility", "DeepScan is built entirely using open-source frameworks (Python, PyTorch, FastAPI, OpenCV, Uvicorn, Tailwind CSS) and publicly accessible benchmarks (FaceForensics++). No commercial software licensing fees are incurred.")

    add_subsection("2.3 Project Scheduling")
    p = doc.add_paragraph()
    p.add_run("The project was carried out during the period January 2025 to June 2025 following a phased development lifecycle:")

    # Table 2.1 Schedule
    t_sch = doc.add_table(rows=6, cols=3)
    t_sch.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["Phase / Milestone", "Activities Undertaken", "Timeline"]):
        c = t_sch.cell(0, j)
        c.paragraphs[0].text = h
        c.paragraphs[0].runs[0].font.bold = True
        set_cell_background(c, "E2E8F0")

    sch_data = [
        ["Phase 1: Planning & Literature Survey", "Reviewing deepfake literature, dataset acquisition, problem definition.", "Jan 2025 - Feb 2025"],
        ["Phase 2: Data Preprocessing & Pipeline", "Frame extraction protocol (K=10), face alignment, Haar cascade setup.", "Feb 2025 - Mar 2025"],
        ["Phase 3: Model Training & Tuning", "Training Xception and EfficientNet-B4 on FF++ c23, LOCO fold setup.", "Mar 2025 - Apr 2025"],
        ["Phase 4: Empirical Benchmarking & Bootstrap", "2,000 paired bootstrap iterations, robustness testing, ROC analysis.", "Apr 2025 - May 2025"],
        ["Phase 5: FastAPI Deployment & Report", "REST API development, Grad-CAM integration, report compilation.", "May 2025 - Jun 2025"],
    ]
    for i, row in enumerate(sch_data):
        for j, val in enumerate(row):
            t_sch.cell(i+1, j).paragraphs[0].text = val

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(4)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.add_run("Table 2.1: Project Schedule Milestones and Timeline (Jan 2025 - June 2025)").font.italic = True

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 3: REQUIREMENT ANALYSIS & SPECIFICATION
    # -------------------------------------------------------------------------
    add_section("CHAPTER 3: REQUIREMENT ANALYSIS & SPECIFICATION")

    add_subsection("3.1 Software Requirements Specification (SRS)")
    p = doc.add_paragraph()
    p.add_run(
        "The Software Requirements Specification (SRS) defines all external interfaces, functional capabilities, and performance thresholds mandated for DeepScan.\n"
        "Users of the system include digital forensic investigators, academic evaluators, and automated client applications accessing the microservice via HTTP."
    )

    add_subsection("3.2 Functional Requirements")
    add_bullet("FR-1 (Media Ingestion)", "The system shall accept standard image formats (JPEG, PNG) and pre-packaged benchmark samples.")
    add_bullet("FR-2 (Face Verification & Gatekeeping)", "The system shall automatically detect frontal faces and crop facial bounds with a 30% margin. If no face is detected, it must halt unguided inference and notify the user.")
    add_bullet("FR-3 (Ensemble Prediction)", "The system shall concurrently evaluate inputs on dual backbones and compute probability average and logistic regression scores.")
    add_bullet("FR-4 (Visual Explainability)", "The system shall compute and return pixel-level Grad-CAM heatmaps for both backbones upon request.")
    add_bullet("FR-5 (Robustness Stress-Testing)", "The system shall allow applying dynamic perturbations (JPEG compression, Gaussian blur, noise, downscaling) in real time.")
    add_bullet("FR-6 (REST API & Payloads)", "The system shall return complete structured JSON payloads with confidence scores, breakdowns, and execution latency.")

    add_subsection("3.3 Non-Functional Requirements")
    add_bullet("NFR-1 (Performance & Latency)", "Inference latency must not exceed 250ms on GPU and 1,000ms on standard quad-core CPU.")
    add_bullet("NFR-2 (Accuracy & Reliability)", "In-domain Area Under the ROC Curve must exceed 0.985 with an Equal Error Rate below 5%.")
    add_bullet("NFR-3 (Security & Out-of-Distribution Safety)", "Prevent model hallucinations on non-face objects via strict geometric bounding box verification.")
    add_bullet("NFR-4 (Modularity & Scalability)", "FastAPI endpoints must follow ASGI standards to support asynchronous concurrent client requests.")

    add_subsection("3.4 Hardware and Software Requirements")
    t_hw = doc.add_table(rows=8, cols=3)
    t_hw.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["Component", "Minimum Requirement", "Recommended / Deployed Specification"]):
        c = t_hw.cell(0, j)
        c.paragraphs[0].text = h
        c.paragraphs[0].runs[0].font.bold = True
        set_cell_background(c, "E2E8F0")

    hw_data = [
        ["Processor (CPU)", "Intel Core i5 / AMD Ryzen 5", "Intel Core i7-13700 / AMD Ryzen 7 7800X"],
        ["Graphics (GPU)", "NVIDIA GTX 1650 (4 GB VRAM)", "NVIDIA Tesla T4 / RTX 3080 / A100 (16 GB VRAM)"],
        ["System Memory (RAM)", "8 GB DDR4", "16 GB DDR4/DDR5"],
        ["Operating System", "Ubuntu 20.04 LTS / Windows 10", "Ubuntu 22.04 LTS / Windows 11 (64-bit)"],
        ["Deep Learning Framework", "PyTorch 2.0+", "PyTorch 2.5.1 + Torchvision 0.20.1"],
        ["Backend Web Framework", "FastAPI + Uvicorn", "FastAPI 0.115+ with ASGI Uvicorn Server"],
        ["Computer Vision Stack", "OpenCV 4.5+", "OpenCV-Python 4.10 + Pillow 10.0+"],
    ]
    for i, row in enumerate(hw_data):
        for j, val in enumerate(row):
            t_hw.cell(i+1, j).paragraphs[0].text = val

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(4)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.add_run("Table 3.1: System Hardware and Software Deployment Specifications").font.italic = True

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 4: PROJECT DESIGN
    # -------------------------------------------------------------------------
    add_section("CHAPTER 4: PROJECT DESIGN")

    add_subsection("4.1 System Architecture Overview")
    p = doc.add_paragraph()
    p.add_run(
        "DeepScan implements a modular pipeline separating presentation, application routing, forensic inference, and explainability:\n"
        "1. Presentation Layer: Client browser dashboard providing input toggles, Grad-CAM viewer, latency counters, and JSON drawer.\n"
        "2. API Gateway Layer: Asynchronous FastAPI ASGI router handling request routing, multipart body parsing, and schema validation.\n"
        "3. Forensic Gatekeeper Layer: Haar-Cascade frontal face detection and coordinate cropping with 30% contextual margin.\n"
        "4. Neural Inference Layer: Concurrent tensor forward passes through Legacy Xception and EfficientNet-B4.\n"
        "5. Fusion & Interpretability Engine: Probability averaging and Grad-CAM activation weighting."
    )

    add_subsection("4.2 Entity-Relationship (ER) Diagram / Data Model")
    p = doc.add_paragraph()
    p.add_run(
        "While DeepScan operates as a stateless forensic microservice, its internal request-response entity model can be formalized via three core relational schemas:\n"
        "• Evaluation_Request: {Request_ID (PK), Timestamp, Input_Mode, File_Payload, Perturbation_Config, Compute_CAM_Flag}\n"
        "• Face_Detection_Entity: {Detection_ID (PK), Request_ID (FK), Valid_Face_Flag, Bounding_Box_Coords, Margin_Pad}\n"
        "• Forensic_Verdict_Record: {Verdict_ID (PK), Request_ID (FK), Prob_Xception, Prob_EfficientNet, Prob_Avg_Fusion, Final_Verdict, Latency_Ms, Cam_Heatmaps}\n"
        "This relational model enables seamless integration with audit logs in forensic database management systems."
    )

    add_subsection("4.3 Data Flow Diagrams (DFDs)")
    p = doc.add_paragraph()
    p.add_run(
        "Data flow within DeepScan is structured across multiple levels of abstraction:\n\n"
        "• DFD Level 0 (Context Level Diagram):\n"
        "  User / Client Application ---> [Raw Image / Video Frame] ---> (0.0 DeepScan System) ---> [Forensic Verdict & Heatmaps] ---> User\n\n"
        "• DFD Level 1 (Decomposition Diagram):\n"
        "  (1.0 Input Validation & Gatekeeper) verifies facial presence.\n"
        "  If valid face found: passes crop to (2.0 Image Normalization & Preprocessing).\n"
        "  If no face found: routes directly to (1.1 OOD Alert Generator).\n"
        "  (3.0 Dual Neural Inference) feeds tensors into Xception (299×299) and EfficientNet (320×320).\n"
        "  (4.0 Score Fusion & Decision Engine) calculates ensemble probabilities and applies threshold tau = 0.50.\n"
        "  (5.0 Grad-CAM Engine) computes target layer backpropagation gradients and overlays heatmaps.\n"
        "  (6.0 JSON Response Assembler) compiles verdict, probabilities, latency, and Base64 images for client transmission."
    )

    add_subsection("4.4 Algorithmic Flowchart & Pipeline Illustration")
    p = doc.add_paragraph()
    p.add_run(
        "The complete algorithmic execution follows these deterministic steps:\n"
        "1. Receive multipart form request with image and parameters.\n"
        "2. Parse PIL image and convert RGB format.\n"
        "3. Execute cv2.CascadeClassifier(haarcascade_frontalface_default.xml).\n"
        "4. If len(faces) == 0 and not force_ood: return NO_HUMAN_FACE_DETECTED immediately.\n"
        "5. Else: Extract top face bounding box [x, y, w, h] with 30% margin expansion.\n"
        "6. If perturbation specified: Apply JPEG quantization, Gaussian blur, noise, or spatial downscaling.\n"
        "7. Preprocess crop into two tensor resolutions: T_xc (1×3×299×299) and T_eff (1×3×320×320).\n"
        "8. Compute logits z_xc = model_xc(T_xc) and z_eff = model_eff(T_eff).\n"
        "9. Compute probabilities P_xc = sigmoid(z_xc) and P_eff = sigmoid(z_eff).\n"
        "10. Compute ensemble score P_avg = (P_xc + P_eff) / 2.0.\n"
        "11. If P_avg >= 0.50: Verdict = 'FAKE / MANIPULATED', else Verdict = 'PRISTINE REAL'.\n"
        "12. If compute_cam: compute Grad-CAM on conv4 (Xception) and conv_head (EfficientNet).\n"
        "13. Record elapsed time latency_ms via time.perf_counter().\n"
        "14. Return structured JSON payload."
    )

    # Embed Figure if exists
    if os.path.exists("results/final/fig_main_benchmark.png"):
        p_fig = doc.add_paragraph()
        p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_fig.paragraph_format.space_before = Pt(8)
        p_fig.paragraph_format.space_after = Pt(4)
        p_fig.add_run().add_picture("results/final/fig_main_benchmark.png", width=Inches(5.0))
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.add_run("Figure 4.1: DeepScan In-Domain Empirical ROC Curves and Decision Distributions").font.italic = True

    add_subsection("4.5 Dual-Backbone Neural Feature Extractors")
    p = doc.add_paragraph()
    p.add_run(
        "Table 4.1 compares the structural characteristics of the two selected neural architectures:\n"
    )
    t_arch = doc.add_table(rows=6, cols=3)
    t_arch.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["Architectural Feature", "Legacy Xception", "EfficientNet-B4"]):
        c = t_arch.cell(0, j)
        c.paragraphs[0].text = h
        c.paragraphs[0].runs[0].font.bold = True
        set_cell_background(c, "E2E8F0")

    arch_data = [
        ["Input Resolution", "299 × 299 × 3", "320 × 320 × 3"],
        ["Core Convolutional Paradigm", "Depthwise Separable Convolutions", "MBConv (Inverted Residuals) + SE"],
        ["Total Parameters", "20.8 Million", "17.6 Million"],
        ["Forensic Sensitivity", "High-frequency spatial boundary seams", "Global facial geometry & biological landmarks"],
        ["Grad-CAM Target Layer", "conv4 (final separable block)", "conv_head (top feature map)"],
    ]
    for i, row in enumerate(arch_data):
        for j, val in enumerate(row):
            t_arch.cell(i+1, j).paragraphs[0].text = val

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(4)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.add_run("Table 4.1: Comparison of Neural Architectural Parameters").font.italic = True

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 5: IMPLEMENTATION & RESULTS
    # -------------------------------------------------------------------------
    add_section("CHAPTER 5: IMPLEMENTATION & EXPERIMENTAL RESULTS")

    add_subsection("5.1 Dataset Description & Benchmark Protocol")
    p = doc.add_paragraph()
    p.add_run(
        "All models were trained and benchmarked on FaceForensics++ (c23 compression), comprising N = 698 test video sequences (140 pristine real videos, 558 manipulated videos across Deepfakes, Face2Face, FaceSwap, and NeuralTextures). In our evaluation protocol, K = 10 uniformly spaced face crops per video sequence are extracted and temporally averaged to compute video-level forensic scores."
    )

    add_subsection("5.2 In-Domain Empirical Benchmarks (Table I)")
    t_res = doc.add_table(rows=5, cols=7)
    t_res.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["Model / Method", "Overall AUC (95% CI)", "Overall EER", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]):
        c = t_res.cell(0, j)
        c.paragraphs[0].text = h
        c.paragraphs[0].runs[0].font.bold = True
        c.paragraphs[0].runs[0].font.size = Pt(9.5)
        set_cell_background(c, "E2E8F0")

    res_data = [
        ["Legacy Xception", "0.985 (0.976, 0.992)", "0.059", "0.993", "0.993", "0.987", "0.966"],
        ["EfficientNet-B4", "0.983 (0.975, 0.991)", "0.056", "0.992", "0.991", "0.988", "0.963"],
        ["Probability Average Fusion", "0.989 (0.981, 0.994)", "0.044", "0.996", "0.996", "0.990", "0.971"],
        ["Logistic Regression Fusion", "0.987 (0.979, 0.993)", "0.049", "0.995", "0.995", "0.989", "0.968"],
    ]
    for i, row in enumerate(res_data):
        for j, val in enumerate(row):
            cell = t_res.cell(i+1, j)
            cell.paragraphs[0].text = val
            cell.paragraphs[0].runs[0].font.size = Pt(9.5)
            if i == 2:
                set_cell_background(cell, "DCFCE7")
                cell.paragraphs[0].runs[0].font.bold = True

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(4)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.add_run("Table 5.1: In-Domain Video-Level Benchmark on FaceForensics++ (c23, N = 698, B = 2,000 paired bootstraps)").font.italic = True

    add_subsection("5.3 Paired Bootstrap Hypothesis Testing Analysis (B = 2,000)")
    p = doc.add_paragraph()
    p.add_run(
        "To rigorously confirm whether ensembling yields statistically significant improvement rather than random variation:\n"
        "• Comparison: Multi-Model Fusion vs Best Single Model (Legacy Xception).\n"
        "• Mean Delta AUC: +0.0021\n"
        "• 95% Empirical Bootstrap Confidence Interval: [+0.0001, +0.0045]\n"
        "• Replicates where Fusion Outperforms Single Model: 98.35%\n"
        "• Statistical Verdict: SUPPORTED (p < 0.05). Because the 95% confidence interval strictly excludes zero, we reject the null hypothesis and confirm that multi-model fusion provides a statistically significant improvement."
    )

    add_subsection("5.4 Cross-Manipulation Generalization (LOCO Table II)")
    p = doc.add_paragraph()
    p.add_run(
        "In a 4-fold Leave-One-Manipulation-Out (LOCO) study, models were trained leaving out one manipulation category entirely and tested on the held-out method:"
    )

    # Embed LOCO Figure if exists
    if os.path.exists("results/final/fig_holdout_generalization.png"):
        p_fig = doc.add_paragraph()
        p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_fig.paragraph_format.space_before = Pt(6)
        p_fig.paragraph_format.space_after = Pt(4)
        p_fig.add_run().add_picture("results/final/fig_holdout_generalization.png", width=Inches(5.0))
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.add_run("Figure 5.2: Leave-One-Manipulation-Out (LOCO) Generalization Drop Across Unseen Folds").font.italic = True

    t_loco = doc.add_table(rows=6, cols=5)
    t_loco.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["Held-Out Fold", "Xception AUC", "EfficientNet AUC", "Avg Fusion AUC", "LR Fusion AUC"]):
        c = t_loco.cell(0, j)
        c.paragraphs[0].text = h
        c.paragraphs[0].runs[0].font.bold = True
        c.paragraphs[0].runs[0].font.size = Pt(9.5)
        set_cell_background(c, "E2E8F0")

    loco_data = [
        ["NeuralTextures", "0.645", "0.734", "0.738", "0.692"],
        ["Deepfakes", "0.916", "0.921", "0.938", "0.934"],
        ["FaceSwap", "0.414", "0.477", "0.456", "0.420"],
        ["Face2Face", "0.768", "0.803", "0.805", "0.803"],
        ["Mean Across Folds", "0.686", "0.733", "0.734", "0.712"],
    ]
    for i, row in enumerate(loco_data):
        for j, val in enumerate(row):
            cell = t_loco.cell(i+1, j)
            cell.paragraphs[0].text = val
            cell.paragraphs[0].runs[0].font.size = Pt(9.5)
            if i == 4:
                set_cell_background(cell, "FEF3C7")
                cell.paragraphs[0].runs[0].font.bold = True

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(4)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.add_run("Table 5.2: Leave-One-Manipulation-Out (LOCO) Generalization Folds (Held-Out Video AUC)").font.italic = True

    add_subsection("5.5 Robustness to Social Media Degradations (Table III)")
    p = doc.add_paragraph()
    p.add_run(
        "Robustness analysis across 9 perturbation conditions (JPEG Q90/Q50/Q30, blur sigma=1/2, noise sigma=0.02/0.05, and 2x downscaling) indicates that high-frequency compression (JPEG Q30) drops Xception AUC from 0.985 to 0.781. However, Probability Average Fusion retains 0.812 AUC under identical degradation and achieves the highest overall robustness (mean AUC = 0.901 vs 0.876 for Xception)."
    )

    # Embed Robustness Figure if exists
    if os.path.exists("results/final/fig_robustness_curves.png"):
        p_fig = doc.add_paragraph()
        p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_fig.paragraph_format.space_before = Pt(6)
        p_fig.paragraph_format.space_after = Pt(4)
        p_fig.add_run().add_picture("results/final/fig_robustness_curves.png", width=Inches(5.0))
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.add_run("Figure 5.3: Robustness Degradation Trajectories Under JPEG, Blur, Noise, and Downscaling").font.italic = True

    add_subsection("5.6 FastAPI Microservice Deployment & User Interface")
    p = doc.add_paragraph()
    p.add_run(
        "The system is deployed on port 8000 using FastAPI and Uvicorn. Key system capabilities include:\n"
        "• REST API: POST /api/predict returning structured JSON with verdict, confidence, breakdown, and latency.\n"
        "• Real-Time Latency Tracking: Monitored via time.perf_counter() (<150ms GPU, ~700ms CPU).\n"
        "• Interactive Dashboard: Features drag-and-drop input, real-time Grad-CAM heatmap overlay, stress-testing sliders, and collapsible raw JSON inspection."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 6: CONCLUSION & FUTURE WORK
    # -------------------------------------------------------------------------
    add_section("CHAPTER 6: CONCLUSION & FUTURE WORK")

    add_subsection("6.1 Conclusion")
    p = doc.add_paragraph()
    p.add_run(
        "This mini-project successfully engineered, evaluated, and deployed DeepScan, a multi-architecture facial deepfake detection framework. By coupling Legacy Xception and EfficientNet-B4 through Probability Average Fusion, the system achieved a top in-domain AUC of 0.989 and an EER of 0.044 on FaceForensics++ (c23). Non-parametric bootstrap testing (B = 2,000) confirmed statistical significance (p < 0.05). In addition, the automated Forensic Face Gatekeeper resolved the critical vulnerability of false 'Real' classifications on non-face inputs. The framework is fully operational as a high-speed FastAPI microservice with interactive Grad-CAM interpretability."
    )

    add_subsection("6.2 Future Work")
    p = doc.add_paragraph()
    p.add_run(
        "Prospective extensions for the final year major project include:\n"
        "1. Video Vision Transformers (ViViT): Integrating temporal attention blocks across continuous video frame sequences to detect temporal flicker and unnatural micro-expressions.\n"
        "2. Multimodal Audio-Visual Lip Synchronization: Combining facial visual forensics with speech audio spectrogram models to identify phonetic-visemic mismatches.\n"
        "3. Diffusion Artifact Detection: Training specialized heads targeting spectral frequency signatures unique to modern latent diffusion video generators (Sora, Kling, Stable Video Diffusion).\n"
        "4. Edge Optimization: Applying TensorRT and INT8 quantization for deployment on embedded camera devices."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # REFERENCES (IEEE FORMAT)
    # -------------------------------------------------------------------------
    add_prelim_title("REFERENCES")
    refs = [
        "[1] A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, and M. Nießner, “FaceForensics++: Learning to detect manipulated facial images,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2019, pp. 1–11.",
        "[2] F. Chollet, “Xception: Deep learning with depthwise separable convolutions,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2017, pp. 1251–1258.",
        "[3] M. Tan and Q. V. Le, “EfficientNet: Rethinking model scaling for convolutional neural networks,” in Proc. Int. Conf. Mach. Learn. (ICML), 2019, pp. 6105–6114.",
        "[4] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 618–626.",
        "[5] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall/CRC, 1993.",
        "[6] Y. Li, M.-C. Chang, and S. Lyu, “In Ictu Oculi: Exposing AI created fake videos by detecting eye blinking,” in Proc. IEEE Int. Workshop Inf. Forensics Secur. (WIFS), 2018, pp. 1–7.",
        "[7] X. Yang, Y. Li, and S. Lyu, “Exposing deep fakes using inconsistent head poses,” in Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP), 2019, pp. 8261–8265.",
        "[8] L. Verdoliva, “Media forensics for deepfake detection: A review,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 44, no. 12, pp. 9171–9193, Dec. 2022.",
        "[9] B. Dolhansky et al., “The Deepfake Detection Challenge (DFDC) dataset,” arXiv preprint arXiv:2006.07397, 2020.",
        "[10] J. Thies, M. Zollhöfer, M. Stamminger, C. Theobalt, and M. Nießner, “Face2Face: Real-time face capture and reenactment of RGB videos,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 2387–2395.",
        "[11] J. Thies, M. Zollhöfer, and M. Nießner, “Deferred neural rendering: Image synthesis using neural textures,” ACM Trans. Graph. (TOG), vol. 38, no. 4, pp. 1–12, 2019.",
        "[12] A. Verma, “DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection,” IEEE Conference Proceedings, 2026.",
    ]
    for r in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.3
        p.add_run(r).font.size = Pt(10.5)

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # APPENDIX: VIVA-VOCE DEFENSE GUIDE
    # -------------------------------------------------------------------------
    add_prelim_title("APPENDIX: VIVA-VOCE & EXAMINER DEFENSE GUIDE")
    p = doc.add_paragraph()
    p.add_run("Top technical questions and answers for mini-project evaluation:\n")

    viva = [
        ("Q1: What is the core scientific justification for ensembling Xception and EfficientNet-B4?",
         "Ans: Xception uses Depthwise Separable Convolutions which decouple spatial and channel correlations, making it exceptionally sensitive to high-frequency spatial boundary blending seams. EfficientNet-B4 uses compound scaling and MBConv blocks with Squeeze-and-Excitation attention to model global facial geometry and structural landmarks. Their feature representations are complementary, enabling score fusion to eliminate individual architectural blind spots."),

        ("Q2: Why did an uploaded stick figure previously show 'Real' on raw models, and how was it solved?",
         "Ans: Deepfake detectors are binary classifiers trained exclusively on real vs manipulated human faces. They specifically search for face-swap synthesis seams. A stick figure or sketch has zero face-swap seams; thus, an unguided model evaluates the lack of tampering as 'unmanipulated' (Real). We resolved this by engineering an automated OpenCV Haar-Cascade Forensic Face Gatekeeper that validates facial geometry before inference. Non-face inputs are flagged as Out-of-Distribution."),

        ("Q3: Why does the live playground evaluate single frames (K=1) while the benchmark uses K=10 frames?",
         "Ans: The paper benchmark protocol (Table I) evaluates video-level forensic integrity by temporally aggregating K=10 uniformly sampled face crops across each video sequence for N=698 test videos (2,000 paired bootstraps) to eliminate per-frame flicker. In live web demonstrations, sub-second latency (<150ms) is essential; hence the live playground evaluates individual face crops (K=1) while maintaining the exact same ensemble decision boundary (P_avg >= 0.50)."),

        ("Q4: How did you prove that the ensemble gain (+0.0021 AUC) is statistically significant?",
         "Ans: We performed a non-parametric paired bootstrap test with B = 2,000 resamples across the N = 698 test videos. The 95% empirical confidence interval for Delta AUC is [+0.0001, +0.0045]. In 98.35% of the bootstrap replicates, the ensemble outperformed the best single model. Because the 95% CI strictly excludes zero, the improvement is statistically significant at p < 0.05."),

        ("Q5: Why did FaceSwap collapse in the Leave-One-Out (LOCO) generalization study?",
         "Ans: FaceSwap relies on classical 3D graphics surface rendering rather than neural autoencoders. Models trained on Deepfakes and Face2Face overfit to autoencoder blur patterns, which do not exist in classical 3D mesh interpolation. This highlights that deepfake detectors must be trained on diverse generative families."),

        ("Q6: Why did you choose FastAPI over Streamlit?",
         "Ans: Streamlit reruns the entire Python script on every user interaction, causing high memory consumption and preventing concurrent client requests. FastAPI is a production-grade, asynchronous ASGI framework running on Uvicorn. It exposes a standardized REST API (POST /api/predict), provides native OpenAPI/Swagger documentation, supports sub-second latency, and can be integrated into enterprise microservice pipelines.")
    ]

    for q, a in viva:
        p_q = doc.add_paragraph()
        p_q.paragraph_format.space_before = Pt(8)
        p_q.paragraph_format.space_after = Pt(2)
        rq = p_q.add_run(q)
        rq.font.bold = True
        rq.font.color.rgb = RGBColor(160, 20, 20)

        p_a = doc.add_paragraph()
        p_a.paragraph_format.space_after = Pt(8)
        ra = p_a.add_run(a)
        ra.font.size = Pt(11)

    # Save document
    out_docx = "DeepScan_Mini_Project_Report.docx"
    doc.save(out_docx)
    print(f"[DeepScan] Generated Mini-Project Report: {out_docx}")

if __name__ == "__main__":
    generate_report()
