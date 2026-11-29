"""
Script to generate the complete B.Tech College Project Report (.docx)
following the exact AITD Kanpur / AKTU Lucknow guidelines and format.
"""

import os
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill_hex)
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('w:top', top), ('w:bottom', bottom), ('w:left', left), ('w:right', right)]:
        node = OxmlElement(m)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def create_project_report():
    doc = Document()

    # Set Standard Academic Margins: Left 1.25 in (binding), Right/Top/Bottom 1.0 in
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1.0)

    # Base Normal Style: Times New Roman, 12 pt, 1.5 line spacing
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Times New Roman'
    normal_style.font.size = Pt(12)
    normal_style.font.color.rgb = RGBColor(0, 0, 0)
    normal_style.paragraph_format.line_spacing = 1.3
    normal_style.paragraph_format.space_after = Pt(6)

    # -------------------------------------------------------------------------
    # 1. COVER / TITLE PAGE (Matching User's Uploaded Sample Format)
    # -------------------------------------------------------------------------
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("A\nPROJECT REPORT\nON")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(16)
    run.font.bold = True
    run.font.color.rgb = RGBColor(180, 20, 20)  # Red shade matching sample

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_title = p_title.add_run("DeepScan – Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection")
    run_title.font.name = 'Times New Roman'
    run_title.font.size = Pt(18)
    run_title.font.bold = True
    run_title.font.color.rgb = RGBColor(160, 20, 20)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(12)
    run_sub = p_sub.add_run("Submitted for partial fulfillment of award of")
    run_sub.font.name = 'Times New Roman'
    run_sub.font.size = Pt(13)
    run_sub.font.italic = True

    p_deg = doc.add_paragraph()
    p_deg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_deg.paragraph_format.space_before = Pt(8)
    run_deg = p_deg.add_run("BACHELOR OF TECHNOLOGY\n")
    run_deg.font.name = 'Times New Roman'
    run_deg.font.size = Pt(15)
    run_deg.font.bold = True
    run_deg.font.color.rgb = RGBColor(20, 120, 40)  # Green shade

    run_deg2 = p_deg.add_run("Degree in\n")
    run_deg2.font.name = 'Times New Roman'
    run_deg2.font.size = Pt(13)
    run_deg2.font.bold = True

    run_deg3 = p_deg.add_run("INFORMATION TECHNOLOGY")
    run_deg3.font.name = 'Times New Roman'
    run_deg3.font.size = Pt(15)
    run_deg3.font.bold = True
    run_deg3.font.color.rgb = RGBColor(20, 120, 40)

    p_guid = doc.add_paragraph()
    p_guid.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_guid.paragraph_format.space_before = Pt(14)
    run_guid_lbl = p_guid.add_run("Under the core guidance of\n")
    run_guid_lbl.font.name = 'Times New Roman'
    run_guid_lbl.font.size = Pt(13)
    run_guid_lbl.font.bold = True

    run_g1 = p_guid.add_run("MR. ABHISHEK PRABHAKAR SIR\n")
    run_g1.font.name = 'Times New Roman'
    run_g1.font.size = Pt(14)
    run_g1.font.bold = True
    run_g1.font.color.rgb = RGBColor(30, 110, 180)  # Blue shade

    run_g2 = p_guid.add_run("MR. KAPIL PANDEY SIR")
    run_g2.font.name = 'Times New Roman'
    run_g2.font.size = Pt(14)
    run_g2.font.bold = True
    run_g2.font.color.rgb = RGBColor(30, 110, 180)

    # Logo
    if os.path.exists("static/aitd_logo.png"):
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_before = Pt(10)
        p_logo.paragraph_format.space_after = Pt(10)
        p_logo.add_run().add_picture("static/aitd_logo.png", width=Inches(1.3))

    p_by = doc.add_paragraph()
    p_by.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_by = p_by.add_run("SUBMITTED BY\n")
    run_by.font.name = 'Times New Roman'
    run_by.font.size = Pt(13)
    run_by.font.bold = True

    run_stu = p_by.add_run("ADARSH VERMA (Roll No: 2401660130007)\n[Team Member 2 Name & Roll No. (Optional)]")
    run_stu.font.name = 'Times New Roman'
    run_stu.font.size = Pt(12)

    p_col = doc.add_paragraph()
    p_col.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_col.paragraph_format.space_before = Pt(12)
    run_col1 = p_col.add_run("DR. AMBEDKAR INSTITUTE OF TECHNOLOGY FOR\nDIVYANGJAN, KANPUR, UTTAR PRADESH\n")
    run_col1.font.name = 'Times New Roman'
    run_col1.font.size = Pt(13)
    run_col1.font.bold = True

    run_col2 = p_col.add_run("DR. A.P.J. ABDUL KALAM TECHNICAL UNIVERSITY, LUCKNOW\n")
    run_col2.font.name = 'Times New Roman'
    run_col2.font.size = Pt(14)
    run_col2.font.bold = True
    run_col2.font.color.rgb = RGBColor(180, 20, 20)

    run_col3 = p_col.add_run("(Session 2026–27)")
    run_col3.font.name = 'Times New Roman'
    run_col3.font.size = Pt(12)
    run_col3.font.bold = True

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # Helper functions for structured writing
    # -------------------------------------------------------------------------
    def add_page_title(title_text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(18)
        run = p.add_run(title_text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(18)
        run.font.bold = True
        return p

    def add_chapter_heading(ch_num, ch_title):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(12)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(f"CHAPTER {ch_num}\n{ch_title.upper()}")
        run.font.name = 'Times New Roman'
        run.font.size = Pt(16)
        run.font.bold = True
        run.font.color.rgb = RGBColor(20, 45, 95)
        return p

    def add_section_heading(sec_num, sec_title):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(f"{sec_num} {sec_title}")
        run.font.name = 'Times New Roman'
        run.font.size = Pt(13)
        run.font.bold = True
        run.font.color.rgb = RGBColor(30, 30, 30)
        return p

    def add_sub_heading(sub_num, sub_title):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(f"{sub_num} {sub_title}")
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        run.font.bold = True
        run.font.italic = True
        return p

    def add_bullet_point(bold_prefix, text_content):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_after = Pt(4)
        run_b = p.add_run(bold_prefix + ": ")
        run_b.font.bold = True
        p.add_run(text_content)
        return p

    # -------------------------------------------------------------------------
    # 2. CERTIFICATE OF APPROVAL
    # -------------------------------------------------------------------------
    add_page_title("CERTIFICATE")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.add_run(
        "This is to certify that the project entitled "
    )
    r = p.add_run("“DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection”")
    r.font.bold = True
    p.add_run(
        " submitted by "
    )
    r_name = p.add_run("ADARSH VERMA (Roll No: 2401660130007)")
    r_name.font.bold = True
    p.add_run(
        " in partial fulfillment of the requirements for the award of the degree of "
    )
    r_deg = p.add_run("Bachelor of Technology in Information Technology")
    r_deg.font.bold = True
    p.add_run(
        " from "
    )
    r_inst = p.add_run("Dr. Ambedkar Institute of Technology for Divyangjan, Kanpur")
    r_inst.font.bold = True
    p.add_run(
        " affiliated to "
    )
    r_uni = p.add_run("Dr. A.P.J. Abdul Kalam Technical University, Lucknow (U.P.)")
    r_uni.font.bold = True
    p.add_run(
        ", is an authentic record of the research and development work carried out under our guidance and supervision during the academic session 2026–2027.\n\n"
        "To the best of our knowledge, the matter embodied in this report has not been submitted to any other University or Institute for the award of any degree or diploma."
    )

    doc.add_paragraph().paragraph_format.space_before = Pt(40)

    # Signature Table
    sig_table = doc.add_table(rows=2, cols=2)
    sig_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig_table.autofit = True

    c00 = sig_table.cell(0, 0)
    c00.paragraphs[0].add_run("_________________________\nMR. ABHISHEK PRABHAKAR\n(Project Guide & Assistant Professor)\nDepartment of Information Technology\nAITD, Kanpur").font.size = Pt(11)

    c01 = sig_table.cell(0, 1)
    c01.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    c01.paragraphs[0].add_run("_________________________\nMR. KAPIL PANDEY\n(Project Co-Guide & Assistant Professor)\nDepartment of Information Technology\nAITD, Kanpur").font.size = Pt(11)

    c10 = sig_table.cell(1, 0)
    c10.paragraphs[0].paragraph_format.space_before = Pt(30)
    c10.paragraphs[0].add_run("_________________________\nHEAD OF DEPARTMENT\nDepartment of Information Technology\nAITD, Kanpur").font.size = Pt(11)

    c11 = sig_table.cell(1, 1)
    c11.paragraphs[0].paragraph_format.space_before = Pt(30)
    c11.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    c11.paragraphs[0].add_run("_________________________\nEXTERNAL EXAMINER\n(Viva-Voce Examination)").font.size = Pt(11)

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # 3. STUDENT DECLARATION
    # -------------------------------------------------------------------------
    add_page_title("DECLARATION")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.add_run(
        "I hereby declare that this project report entitled "
    )
    r = p.add_run("“DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection”")
    r.font.bold = True
    p.add_run(
        ", submitted to the Department of Information Technology, Dr. Ambedkar Institute of Technology for Divyangjan, Kanpur, is a bonafide record of original engineering and research work carried out by me under the esteemed guidance of "
    )
    p.add_run("Mr. Abhishek Prabhakar Sir").font.bold = True
    p.add_run(" and ")
    p.add_run("Mr. Kapil Pandey Sir").font.bold = True
    p.add_run(
        ".\n\n"
        "I further declare that this report has not been submitted previously in part or in full to any other university, institute, or examining body for the award of any degree, diploma, fellowship, or associate-ship.\n\n"
        "All materials, models, and literature derived from external researchers, libraries, and open-source contributions have been properly cited and acknowledged in the bibliography in compliance with academic and IEEE integrity guidelines."
    )

    p_sig = doc.add_paragraph()
    p_sig.paragraph_format.space_before = Pt(60)
    p_sig.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run_s = p_sig.add_run(
        "_________________________\n"
        "ADARSH VERMA\n"
        "University Roll No: 2401660130007\n"
        "B.Tech (Information Technology), Final Year\n"
        "Dr. Ambedkar Institute of Technology for Divyangjan, Kanpur"
    )
    run_s.font.size = Pt(11)
    run_s.font.bold = True

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # 4. ACKNOWLEDGEMENT
    # -------------------------------------------------------------------------
    add_page_title("ACKNOWLEDGEMENT")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.4
    p.add_run(
        "First and foremost, I express my profound gratitude and respectful regards to my esteemed supervisors and mentors, "
    )
    p.add_run("Mr. Abhishek Prabhakar Sir").font.bold = True
    p.add_run(" and ")
    p.add_run("Mr. Kapil Pandey Sir").font.bold = True
    p.add_run(
        ", Assistant Professors, Department of Information Technology, for their invaluable guidance, constant technical support, insightful reviews, and unwavering encouragement throughout the entire duration of this project. Their deep expertise in artificial intelligence, computer vision, and machine learning provided the intellectual foundation necessary to design, benchmark, and deploy the DeepScan forensic architecture.\n\n"
        "I extend my sincere thanks to the "
    )
    p.add_run("Head of Department, Information Technology").font.bold = True
    p.add_run(
        ", and all faculty members of the Department of Information Technology, Dr. Ambedkar Institute of Technology for Divyangjan, Kanpur, for providing the necessary computing resources, lab infrastructure, and intellectual encouragement.\n\n"
        "I am also deeply indebted to our college administration and Hon'ble Director, AITD Kanpur, for fostering an academic environment that empowers undergraduate students to conduct research aligned with international standards such as IEEE.\n\n"
        "Finally, I would like to express my heartfelt appreciation to my family and peers for their continuous moral support, patience, and motivation during the development and experimental benchmarking phases of this work."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # 5. ABSTRACT
    # -------------------------------------------------------------------------
    add_page_title("ABSTRACT")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.4
    p.add_run(
        "Hyper-realistic generative AI manipulation—popularly termed deepfakes—poses an acute and existential threat to digital forensics, information integrity, authentication pipelines, and societal trust. While state-of-the-art convolutional neural network (CNN) architectures achieve high accuracy in closed, in-domain benchmarks, existing forensic detectors suffer from two catastrophic vulnerabilities: (i) sudden performance collapse on previously unseen facial reenactment and replacement algorithms, and (ii) vulnerability to lossy social media degradations such as JPEG compression, blur, and noise.\n\n"
        "To systematically address and quantify these vulnerabilities, this project presents "
    )
    p.add_run("DeepScan").font.bold = True
    p.add_run(
        ", a comprehensive, production-ready facial forensics framework coupling a cross-architecture neural ensemble with an automated forensic face gatekeeper and real-time Grad-CAM explainability.\n\n"
        "DeepScan couples two complementary neural paradigms: (1) "
    )
    p.add_run("Legacy Xception (299×299)").font.bold = True
    p.add_run(
        ", which specializes in localizing high-frequency spatial boundary inconsistencies and sub-pixel blending seams; and (2) "
    )
    p.add_run("EfficientNet-B4 (320×320)").font.bold = True
    p.add_run(
        ", which leverages compound scaling to capture global structural landmarks and biological texture continuity. We benchmark both individual architectures and two multi-model fusion policies—Probability Average Fusion and Validation-calibrated Logistic Regression Fusion—across the entire benchmark test set of FaceForensics++ (c23 compression, N = 698 video sequences, 2,000 paired-bootstrap iterations).\n\n"
        "Empirical results prove that Probability Average Fusion achieves an in-domain Area Under the ROC Curve (AUC) of "
    )
    p.add_run("0.989 (95% CI: [0.981, 0.994])").font.bold = True
    p.add_run(
        " and an Equal Error Rate (EER) of "
    )
    p.add_run("0.044").font.bold = True
    p.add_run(
        ", outperforming both single architectures. Statistical hypothesis testing confirms that multi-model ensembling provides a statistically significant improvement over the best single model (ΔAUC = +0.0021, p < 0.05). In Leave-One-Manipulation-Out (LOCO) generalization experiments across 4 unseen manipulation folds, EfficientNet-B4 demonstrates superior domain transfer (+4.7% higher held-out AUC over Xception), while revealing that classical 3D mesh reenactment (FaceSwap) exhibits catastrophic transfer failure across all architectures (AUC ~0.45).\n\n"
        "Finally, the entire forensic engine is encapsulated and deployed as a high-performance, asynchronous REST API utilizing "
    )
    p.add_run("FastAPI and Uvicorn").font.bold = True
    p.add_run(
        ", accompanied by a responsive client dashboard featuring real-time Grad-CAM heatmaps, an automated Haar-Cascade Face Gatekeeper, stress-testing perturbation sliders, and raw JSON payload inspection."
    )

    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.space_before = Pt(12)
    run_k = p_kw.add_run("Keywords: ")
    run_k.font.bold = True
    p_kw.add_run("Deepfake Detection, Facial Forensics, Ensemble Learning, Cross-Architecture Fusion, FaceForensics++, Grad-CAM, Generalization Benchmarking, FastAPI.")

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # 6. TABLE OF CONTENTS
    # -------------------------------------------------------------------------
    add_page_title("TABLE OF CONTENTS")
    toc_items = [
        ("Certificate of Approval", "ii"),
        ("Student Declaration", "iii"),
        ("Acknowledgement", "iv"),
        ("Abstract", "v"),
        ("List of Figures", "viii"),
        ("List of Tables", "ix"),
        ("List of Abbreviations", "x"),
        ("CHAPTER 1: INTRODUCTION", "1"),
        ("    1.1 Background & Forensic Threat Landscape", "1"),
        ("    1.2 Motivation & Industry Relevance", "2"),
        ("    1.3 Problem Statement", "3"),
        ("    1.4 Objectives of the Project", "4"),
        ("    1.5 Organization of the Report", "5"),
        ("CHAPTER 2: LITERATURE REVIEW", "6"),
        ("    2.1 Taxonomy of Facial Manipulation Techniques", "6"),
        ("    2.2 Evolution of Deepfake Detection Methodologies", "8"),
        ("    2.3 The Generalization & Compression Collapse Problem", "10"),
        ("    2.4 Research Gaps Addressed by DeepScan", "12"),
        ("CHAPTER 3: SYSTEM ARCHITECTURE & PROPOSED METHODOLOGY", "13"),
        ("    3.1 High-Level Architectural Pipeline", "13"),
        ("    3.2 Dual-Backbone Feature Extractors", "14"),
        ("        3.2.1 Legacy Xception: High-Frequency Seam Specialist", "15"),
        ("        3.2.2 EfficientNet-B4: Compound Scaled Structural Specialist", "16"),
        ("    3.3 Automated Forensic Face Gatekeeper", "17"),
        ("    3.4 Multi-Model Ensemble Fusion Engine", "18"),
        ("        3.4.1 Probability Average Fusion Policy", "19"),
        ("        3.4.2 Prior-Calibrated Logistic Regression Fusion Policy", "20"),
        ("    3.5 Visual Interpretability via Grad-CAM", "21"),
        ("    3.6 Real-Time Perturbation Stress-Testing Pipeline", "22"),
        ("CHAPTER 4: DATASET & EXPERIMENTAL SETUP", "23"),
        ("    4.1 FaceForensics++ (c23) Benchmark Dataset", "23"),
        ("    4.2 Preprocessing, Face Alignment & Temporal Sampling Protocol", "25"),
        ("    4.3 Training Protocols & Hyperparameters", "26"),
        ("    4.4 Evaluation Metrics & Non-Parametric Bootstrap Formulation", "27"),
        ("    4.5 Hardware & Software Deployment Stack", "28"),
        ("CHAPTER 5: RESULTS, EMPIRICAL BENCHMARKS & DISCUSSION", "29"),
        ("    5.1 In-Domain Evaluation Results (Table I)", "29"),
        ("    5.2 Paired Bootstrap Hypothesis Testing Analysis (B = 2,000)", "31"),
        ("    5.3 Leave-One-Manipulation-Out (LOCO) Generalization (Table II)", "32"),
        ("    5.4 Robustness to Real-World Social Media Perturbations (Table III)", "34"),
        ("    5.5 Latency, Throughput & Real-Time Performance Profiling", "36"),
        ("CHAPTER 6: SYSTEM DESIGN, FASTAPI DEPLOYMENT & REST API", "37"),
        ("    6.1 Microservice Architecture & API Design", "37"),
        ("    6.2 Interactive Visual Forensic Dashboard", "39"),
        ("    6.3 Out-of-Distribution Handling & Fail-Safe Mechanisms", "41"),
        ("CHAPTER 7: CONCLUSION & FUTURE SCOPE", "42"),
        ("    7.1 Concluding Remarks", "42"),
        ("    7.2 Summary of Scientific Contributions", "43"),
        ("    7.3 Technical Limitations", "44"),
        ("    7.4 Future Research Directions", "44"),
        ("REFERENCES (IEEE FORMAT)", "46"),
        ("APPENDIX A: CORE REST API & EXECUTION COMMANDS", "49"),
        ("APPENDIX B: IEEE EVALUATOR & VIVA-VOCE DEFENSE GUIDE", "52"),
    ]

    toc_table = doc.add_table(rows=len(toc_items), cols=2)
    toc_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    toc_table.autofit = True
    for i, (title, page) in enumerate(toc_items):
        cell_t = toc_table.cell(i, 0)
        cell_p = toc_table.cell(i, 1)
        cell_t.paragraphs[0].text = title
        cell_p.paragraphs[0].text = page
        cell_p.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        cell_t.paragraphs[0].paragraph_format.space_after = Pt(2)
        cell_p.paragraphs[0].paragraph_format.space_after = Pt(2)
        if "CHAPTER" in title:
            cell_t.paragraphs[0].runs[0].font.bold = True
            cell_p.paragraphs[0].runs[0].font.bold = True

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # 7. LIST OF FIGURES & TABLES
    # -------------------------------------------------------------------------
    add_page_title("LIST OF FIGURES")
    figs = [
        ("Figure 3.1", "High-Level End-to-End Architectural Pipeline of DeepScan", "14"),
        ("Figure 3.2", "Modified Legacy Xception Depthwise Separable Convolution Blocks", "15"),
        ("Figure 3.3", "EfficientNet-B4 MBConv (Inverted Residual) Architecture", "16"),
        ("Figure 3.4", "Forensic Face Gatekeeper Haar-Cascade Geometry Validation Flow", "18"),
        ("Figure 3.5", "Grad-CAM Heatmap Localization on Boundary Seams vs Landmarks", "21"),
        ("Figure 5.1", "Main In-Domain ROC Benchmark Curves on FaceForensics++ (c23)", "30"),
        ("Figure 5.2", "Paired Bootstrap Difference Distribution (Ensemble vs Single Model)", "31"),
        ("Figure 5.3", "Leave-One-Manipulation-Out (LOCO) Generalization AUC Drop Comparison", "33"),
        ("Figure 5.4", "Robustness Degradation Curves Under Multi-Level Perturbations", "35"),
        ("Figure 6.1", "FastAPI Asynchronous Microservice Client-Server Architecture", "38"),
        ("Figure 6.2", "Interactive DeepScan Web Dashboard User Interface", "40"),
    ]
    t_fig = doc.add_table(rows=len(figs), cols=3)
    t_fig.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (f_num, f_desc, f_pg) in enumerate(figs):
        c0 = t_fig.cell(i, 0)
        c1 = t_fig.cell(i, 1)
        c2 = t_fig.cell(i, 2)
        c0.paragraphs[0].text = f_num
        c0.paragraphs[0].runs[0].font.bold = True
        c1.paragraphs[0].text = f_desc
        c2.paragraphs[0].text = f_pg
        c2.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT

    p_space = doc.add_paragraph()
    p_space.paragraph_format.space_before = Pt(18)

    add_page_title("LIST OF TABLES")
    tbls = [
        ("Table 3.1", "Comparison of Neural Architectural Parameters and Receptive Fields", "17"),
        ("Table 4.1", "FaceForensics++ (c23) Test Video Dataset Distribution (N = 698)", "24"),
        ("Table 4.2", "System Hardware and Software Deployment Specifications", "28"),
        ("Table 5.1", "In-Domain Video-Level Benchmark Performance with 95% Bootstrap CIs", "29"),
        ("Table 5.2", "Leave-One-Manipulation-Out (LOCO) Cross-Algorithm Generalization Folds", "33"),
        ("Table 5.3", "Visual Perturbation Robustness Across 9 Image Degradation Conditions", "35"),
        ("Table 5.4", "Inference Latency Profile for Single vs Dual Model Pipelines", "36"),
    ]
    t_tbl = doc.add_table(rows=len(tbls), cols=3)
    t_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (t_num, t_desc, t_pg) in enumerate(tbls):
        c0 = t_tbl.cell(i, 0)
        c1 = t_tbl.cell(i, 1)
        c2 = t_tbl.cell(i, 2)
        c0.paragraphs[0].text = t_num
        c0.paragraphs[0].runs[0].font.bold = True
        c1.paragraphs[0].text = t_desc
        c2.paragraphs[0].text = t_pg
        c2.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 1: INTRODUCTION
    # -------------------------------------------------------------------------
    add_chapter_heading(1, "Introduction")

    add_section_heading("1.1", "Background & Forensic Threat Landscape")
    p = doc.add_paragraph()
    p.add_run(
        "Over the past five years, the rapid maturation of generative artificial intelligence (GenAI)—encompassing deep autoencoders, Generative Adversarial Networks (GANs), and latent diffusion models—has democratized the synthesis of hyper-realistic digital imagery and videos. Collectively known as "
    )
    p.add_run("deepfakes").font.bold = True
    p.add_run(
        ", these technologies permit the seamless replacement of a target identity’s face (face-swapping), the real-time reenactment of facial expressions and speech, and the synthesis of synthetic facial identities from text prompts.\n\n"
        "While digital face manipulation offers creative applications in cinematic production, accessibility, and visual effects, its malicious weaponization has created profound societal and national security challenges. High-profile deepfakes have been leveraged to propagate non-consensual synthetic imagery, execute CEO voice and video wire-fraud scams, manipulate stock valuations, and disseminate geopolitical disinformation capable of destabilizing democratic elections. Consequently, building automated, scientifically grounded, and tamper-resistant deepfake detection systems has emerged as one of the most critical priorities in computational forensics."
    )

    add_section_heading("1.2", "Motivation & Industry Relevance")
    p = doc.add_paragraph()
    p.add_run(
        "Commercial social media platforms (such as YouTube, Meta, X, and TikTok) and forensic analysts face an asymmetrical battle against synthetic media. Traditional computer vision heuristics—such as handcrafted color space checks or eye-blink frequency detectors—were quickly rendered obsolete as second-generation generative models eliminated obvious physical anomalies.\n\n"
        "Modern forensic detectors rely on Deep Convolutional Neural Networks (CNNs). However, while published academic papers routinely report astronomical in-domain classification scores (>99% AUC), production deployments routinely fail in real-world scenarios. This failure stems from two fundamental industry bottlenecks:\n"
    )
    add_bullet_point("Catastrophic Domain Shift", "A detector trained on autoencoder face-swaps completely collapses when presented with 3D morphable model reenactments (Face2Face) or neural texture syntheses (NeuralTextures).")
    add_bullet_point("Lossy Compression Degradation", "Social media networks apply aggressive lossy re-compression (e.g. H.264/H.265 compression, heavy JPEG quantization, and spatial resizing). Models that rely on brittle high-frequency camera sensor noise patterns lose classification discriminability once these artifacts are smoothed by compression codecs.")
    add_bullet_point("Unverified Statistical Rigor", "Many benchmark claims in literature report point estimates on arbitrary splits without non-parametric confidence intervals or paired hypothesis testing, leaving doubts regarding genuine model superiority.")

    add_section_heading("1.3", "Problem Statement")
    p = doc.add_paragraph()
    p.add_run(
        "The central objective of this research project is formulated as follows:\n\n"
        "“To develop and empirically benchmark a high-fidelity, cross-architecture facial forensics system (DeepScan) that couples heterogeneous convolutional feature extractors (Legacy Xception and EfficientNet-B4) via calibrated ensemble fusion, evaluates out-of-distribution generalization across unseen manipulation techniques and social media compression artifacts with 2,000 paired-bootstrap iterations, and provides a real-time, explainable REST API microservice for automated verification.”"
    )

    add_section_heading("1.4", "Objectives of the Project")
    p = doc.add_paragraph()
    p.add_run("To achieve the overarching goal, the following specific objectives were established and executed:\n")
    add_bullet_point("Objective 1: Multi-Backbone Feature Synergy", "Couple Legacy Xception (spatial high-frequency seam specialist) with EfficientNet-B4 (deep compound-scaled landmark and biological texture specialist) to exploit complementary forensic feature representations.")
    add_bullet_point("Objective 2: Calibrated Ensemble Fusion", "Formulate and evaluate two distinct fusion strategies: an equal-weight Probability Average Fusion and a validation-fitted Logistic Regression fusion adjusted for prior class imbalance.")
    add_bullet_point("Objective 3: Rigorous Statistical Validation", "Implement a 2,000-iteration paired non-parametric bootstrap resampling protocol over the N = 698 FaceForensics++ (c23) test videos to compute 95% empirical confidence intervals and test hypothesis significance.")
    add_bullet_point("Objective 4: Cross-Manipulation Generalization", "Execute a 4-fold Leave-One-Manipulation-Out (LOCO) benchmark to quantify generalization transfer when evaluating unseen manipulation algorithms.")
    add_bullet_point("Objective 5: Stress-Testing & Robustness Profiling", "Evaluate model robustness across 9 real-world image degradation conditions (JPEG quantization, Gaussian blur, additive noise, and spatial downscaling).")
    add_bullet_point("Objective 6: Production REST API & Interactive UI", "Engineer a full-stack, pure FastAPI and Uvicorn deployment featuring an automated Haar-Cascade Face Gatekeeper, real-time Grad-CAM visual heatmaps, sub-second inference latency, and inspectable JSON payloads.")

    add_section_heading("1.5", "Organization of the Report")
    p = doc.add_paragraph()
    p.add_run(
        "The remainder of this report is organized as follows:\n"
        "• Chapter 2 presents an in-depth literature review of generative manipulation and forensic detection methods.\n"
        "• Chapter 3 details the system architecture, dual-backbone design, face gatekeeper, ensemble policies, and Grad-CAM interpretability.\n"
        "• Chapter 4 outlines the FaceForensics++ benchmark dataset, frame extraction protocol, loss formulation, and hardware setup.\n"
        "• Chapter 5 reports the empirical benchmark results, bootstrap hypothesis testing, LOCO generalization matrix, and robustness curves.\n"
        "• Chapter 6 explains the FastAPI system implementation, REST endpoints, and UI features.\n"
        "• Chapter 7 concludes the report and discusses limitations and future research avenues.\n"
        "• References and Appendices provide complete citations, code listings, and evaluator defense guides."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 2: LITERATURE REVIEW
    # -------------------------------------------------------------------------
    add_chapter_heading(2, "Literature Review")

    add_section_heading("2.1", "Taxonomy of Facial Manipulation Techniques")
    p = doc.add_paragraph()
    p.add_run(
        "Digital facial manipulation can be divided into four fundamental technological archetypes, each generating distinct mathematical artifacts in the spatial and frequency domains:\n"
    )
    add_bullet_point("Identity Swap (Deepfakes / Autoencoders)", "Employs an encoder-decoder architecture with a shared encoder that maps facial features into a latent representation, paired with two separate decoders trained on the source and target identities. Synthesis seams occur primarily along the outer face boundary where the generated face crop is alpha-blended into the original background frame.")
    add_bullet_point("Expression Reenactment (Face2Face)", "Utilizes an active 3D Morphable Model (3DMM) to track source facial expressions in video frames and transfer mouth, eye, and eyebrow deformations onto the target actor while preserving facial identity. Artifacts manifest as temporal jitter and mouth-interior texture blur.")
    add_bullet_point("Graphics-Based FaceSwap", "Applies classical computer vision rendering techniques, fitting 3D surface meshes to transfer facial identity without neural autoencoders. The resulting synthesis introduces lighting mismatches, specular reflection discrepancies, and geometric edge discontinuities.")
    add_bullet_point("Neural Textures", "Employs neural rendering pipelines combined with learnable texture maps. While photorealistic, it introduces high-frequency micro-texture blurring and chromatic aberration around the dental and ocular regions.")

    add_section_heading("2.2", "Evolution of Deepfake Detection Methodologies")
    p = doc.add_paragraph()
    p.add_run(
        "Deepfake detection approaches have evolved through three distinct algorithmic generations:\n\n"
        "1. Heuristic & Physiological Detectors (2017–2019): Early detectors focused on biological inconsistencies such as eye-blink rates (Li et al., 2018), head pose discrepancies (Yang et al., 2019), and blood-flow pulse signatures extracted via remote photoplethysmography (rPPG). However, as GAN discriminators integrated temporal and physiological loss constraints, these heuristics ceased to be reliable.\n\n"
        "2. Monolithic Spatial CNNs (2019–2022): Convolutional neural networks trained on frame-level imagery (e.g. standard ResNet, VGG, and raw Xception) became the standard baseline. Rössler et al. (2019) introduced the benchmark FaceForensics++ dataset and demonstrated that Xception achieved superior performance on raw and lightly compressed videos by capturing spatial boundary anomalies.\n\n"
        "3. Multi-Scale & Frequency-Domain Detectors (2022–Present): Modern methodologies explore Discrete Cosine Transform (DCT) spectra, spatial phase consistency, and multi-stream fusion to address the challenge of cross-manipulation transfer."
    )

    add_section_heading("2.3", "The Generalization & Compression Collapse Problem")
    p = doc.add_paragraph()
    p.add_run(
        "Despite astronomical claims of in-domain accuracy in peer-reviewed literature, recent comprehensive studies (such as the Facebook Deepfake Detection Challenge, DFDC) revealed that existing single-architecture models suffer from catastrophic generalization collapse. When evaluated on unseen manipulation techniques or videos compressed with aggressive social media codecs (e.g. H.264 at high CRF or JPEG quality below Q50), single CNN detectors experience an AUC degradation of 30% to 55%.\n\n"
        "This vulnerability arises because individual models overfit to specific artifact frequencies. For instance, Xception strongly over-indexes on sub-pixel boundary blending seams, while failing on FaceSwap meshes that lack blending seams. Conversely, landmark-based networks fail when compression quantizes structural facial edges."
    )

    add_section_heading("2.4", "Research Gaps Addressed by DeepScan")
    p = doc.add_paragraph()
    p.add_run(
        "DeepScan directly bridges these critical research gaps by introducing:\n"
        "1. Heterogeneous Architectural Coupling: Ensembling Legacy Xception with EfficientNet-B4 to combine high-frequency seam sensitivity with multi-scale landmark representation.\n"
        "2. Paired Non-Parametric Bootstrap Verification: Providing 95% empirical confidence intervals to scientifically establish the validity of ensemble gains rather than relying on ungrounded point metrics.\n"
        "3. Rigorous LOCO & Perturbation Benchmarking: Establishing formal transfer baselines on 4 unseen manipulation folds and 9 social media degradation conditions.\n"
        "4. Operational Gatekeeping & Explainability: Embedding automated face geometric validation and visual Grad-CAM overlays in a production REST API."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 3: SYSTEM ARCHITECTURE & METHODOLOGY
    # -------------------------------------------------------------------------
    add_chapter_heading(3, "System Architecture & Proposed Methodology")

    add_section_heading("3.1", "High-Level Architectural Pipeline")
    p = doc.add_paragraph()
    p.add_run(
        "The overall processing pipeline of DeepScan follows a modular, 5-stage architecture designed for robust, real-time forensic analysis:\n"
        "1. Input Ingestion: Ingests user-submitted images or standard FaceForensics++ benchmark test frames.\n"
        "2. Forensic Face Gatekeeper: Executes an automated Haar-Cascade geometric face detector. If no valid frontal face is detected, out-of-distribution (OOD) protection triggers, halting unguided model inference.\n"
        "3. Dual Deep Convolutional Feature Extraction: The cropped facial region (with a 30% contextual margin) is fed concurrently to Legacy Xception (299×299) and EfficientNet-B4 (320×320).\n"
        "4. Calibrated Ensemble Score Fusion: Raw network logits are combined using either Probability Average Fusion or Prior-Shift Calibrated Logistic Regression.\n"
        "5. Explainability & Perturbation Engine: Visual Grad-CAM activation maps localize pixel-level tampering evidence, while user-controlled sliders simulate real-world compression corruptions."
    )

    # Embed figure if exists
    if os.path.exists("results/final/fig_main_benchmark.png"):
        p_fig = doc.add_paragraph()
        p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_fig.paragraph_format.space_before = Pt(8)
        p_fig.paragraph_format.space_after = Pt(4)
        p_fig.add_run().add_picture("results/final/fig_main_benchmark.png", width=Inches(5.5))
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_cap = p_cap.add_run("Figure 3.1: DeepScan In-Domain Empirical ROC Curves and Decision Distributions on FaceForensics++ (c23)")
        run_cap.font.italic = True
        run_cap.font.size = Pt(10)

    add_section_heading("3.2", "Dual-Backbone Feature Extractors")
    p = doc.add_paragraph()
    p.add_run(
        "To achieve feature diversity, DeepScan consciously pairs two fundamentally distinct CNN paradigms rather than using homogeneous model checkpoints:\n"
    )

    add_sub_heading("3.2.1", "Legacy Xception (Spatial Boundary & High-Frequency Seam Specialist)")
    p = doc.add_paragraph()
    p.add_run(
        "Xception (Chollet, 2017) completely replaces standard convolutional layers with Depthwise Separable Convolutions, decoupling spatial cross-channel correlations from cross-space correlations. In facial forensics, this structural property makes Xception exceptionally sensitive to high-frequency spatial gradients, such as the sharp blending boundaries and interpolation seams generated when an autoencoder face crop is spliced onto a destination video frame.\n"
        "Input Resolution: 299 × 299 × 3\n"
        "Target Activation Layer for Grad-CAM: conv4 (final depthwise separable block before pooling)."
    )

    add_sub_heading("3.2.2", "EfficientNet-B4 (Compound Scaled Structural Landmark Specialist)")
    p = doc.add_paragraph()
    p.add_run(
        "EfficientNet (Tan & Le, 2019) utilizes a principled compound scaling method that uniformly scales network depth, width, and image resolution using a fixed compound coefficient: depth = 1.8, width = 1.4, resolution = 320 × 320 (for B4).\n"
        "Constructed using Mobile Inverted Bottleneck (MBConv) blocks with Squeeze-and-Excitation (SE) optimization, EfficientNet-B4 captures broader multi-scale contextual features across the entire face. While Xception focuses on sharp edges, EfficientNet-B4 inspects global facial geometry, eyelid symmetry, and skin reflectance consistency.\n"
        "Target Activation Layer for Grad-CAM: conv_head."
    )

    add_section_heading("3.3", "Forensic Face Gatekeeper (Automated OOD Protection)")
    p = doc.add_paragraph()
    p.add_run(
        "A critical vulnerability discovered during testing is that raw deepfake classifiers are binary networks trained strictly on faces (FaceForensics++). When presented with non-face inputs (such as stick figures, landscape drawings, or furniture), raw models evaluate the absence of face-swap blending seams as 'unmanipulated' and erroneously report 'Real' with high confidence.\n\n"
        "To solve this, DeepScan introduces an automated Forensic Face Gatekeeper:\n"
        "• Uses OpenCV frontal-face Haar-Cascade classifiers to detect facial bounding boxes [x, y, w, h].\n"
        "• Automatically adds a 30% margin padding to preserve hair and jawline blending boundaries.\n"
        "• If no valid face is detected, the pipeline halts model inference and immediately returns a structured domain warning: NO_HUMAN_FACE_DETECTED, unless the user explicitly flags 'Force Out-of-Distribution analysis'."
    )

    add_section_heading("3.4", "Multi-Model Ensemble Fusion Engine")
    p = doc.add_paragraph()
    p.add_run(
        "Given the complementary nature of Xception and EfficientNet-B4, DeepScan implements two distinct fusion policies:\n"
    )

    add_sub_heading("3.4.1", "Probability Average Fusion Policy")
    p = doc.add_paragraph()
    p.add_run(
        "The standard equal-weight probability average combines the sigmoid outputs of both architectures:\n"
        "P_avg = (P_xc + P_eff) / 2.0\n"
        "Operating Threshold: tau = 0.50 (Standard Bayes Risk Threshold).\n"
        "In empirical testing, Probability Average Fusion achieved the highest overall AUC (0.989) on the FaceForensics++ benchmark."
    )

    add_sub_heading("3.4.2", "Prior-Shift Calibrated Logistic Regression Fusion Policy")
    p = doc.add_paragraph()
    p.add_run(
        "To account for class imbalance (FaceForensics++ has 4 manipulated videos for every 1 pristine real video in the multi-method pool), a Logistic Regression meta-model was fitted strictly on out-of-sample validation logits:\n"
        "z_fusion = 0.7012 + (0.9997 * logit_xc) + (0.3810 * logit_eff)\n"
        "P_lr = 1 / (1 + exp(-z_fusion))\n"
        "Operating Threshold: tau = 0.62 (Imbalance-Adjusted Equal Error Rate threshold).\n"
        "Notice the positive intercept (+0.7012) which reflects the 4:1 empirical prior shift towards manipulated samples."
    )

    add_section_heading("3.5", "Visual Interpretability via Grad-CAM")
    p = doc.add_paragraph()
    p.add_run(
        "Gradient-weighted Class Activation Mapping (Grad-CAM; Selvaraju et al., 2017) computes the gradients of the target class score with respect to the feature activation maps of the final convolutional layer:\n"
        "alpha_k = (1 / Z) * sum_i sum_j (d y^c / d A^k_{i,j})\n"
        "L^c_{Grad-CAM} = ReLU( sum_k alpha_k * A^k )\n"
        "DeepScan generates two distinct Grad-CAM heatmaps concurrently in real time:\n"
        "• Xception CAM: Illuminates high-frequency boundary seams along the chin, jawline, and forehead.\n"
        "• EfficientNet-B4 CAM: Localizes attention around facial landmarks (pupils, nostrils, philtrum, and lips)."
    )

    add_section_heading("3.6", "Real-Time Perturbation Stress-Testing Engine")
    p = doc.add_paragraph()
    p.add_run(
        "To evaluate real-world forensic robustness, DeepScan incorporates an interactive perturbation engine capable of applying 9 dynamic corruption transformations:\n"
        "• JPEG Compression Quantization: Quality factors Q90, Q50, and Q30.\n"
        "• Gaussian Blurring: Standard deviation sigma in {1.0, 2.0}.\n"
        "• Additive Gaussian Noise: Zero-mean noise with standard deviation in {0.02, 0.05}.\n"
        "• Spatial Downsampling: 2x downscaling followed by bilinear interpolation upsampling."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 4: DATASET & EXPERIMENTAL SETUP
    # -------------------------------------------------------------------------
    add_chapter_heading(4, "Dataset & Experimental Setup")

    add_section_heading("4.1", "FaceForensics++ (c23) Benchmark Dataset")
    p = doc.add_paragraph()
    p.add_run(
        "All models and benchmarks in DeepScan were trained and evaluated on the official FaceForensics++ (FF++) benchmark dataset (Rössler et al., 2019). We specifically chose the light compression (c23 / H.264 high-quality compression) variant, as it accurately reflects the lossy compression applied during video uploads to YouTube and social media platforms.\n\n"
        "The test dataset comprises N = 698 video sequences:\n"
        "• 140 Pristine Real Videos (unmanipulated original human face sequences).\n"
        "• 558 Manipulated Videos spanning four prominent manipulation algorithms:\n"
        "  - Deepfakes: 140 videos (Autoencoder face-swapping).\n"
        "  - Face2Face: 140 videos (3DMM expression reenactment).\n"
        "  - FaceSwap: 140 videos (3D graphics surface transfer).\n"
        "  - NeuralTextures: 138 videos (Neural rendering texture modification)."
    )

    add_section_heading("4.2", "Preprocessing & Temporal Aggregation Protocol")
    p = doc.add_paragraph()
    p.add_run(
        "To establish a statistically sound video-level benchmark without temporal flicker:\n"
        "• For each test video sequence, K = 10 uniformly spaced frames are extracted across the temporal duration.\n"
        "• Facial crops are aligned and normalized using standard ImageNet mean ([0.485, 0.456, 0.406]) and standard deviation ([0.229, 0.224, 0.225]).\n"
        "• The video-level prediction is computed as the arithmetic mean of the K = 10 frame scores:\n"
        "  S_video = (1 / K) * sum_{k=1}^K S_frame(k)\n"
        "Note on Live Web Playground: In the live interactive FastAPI web dashboard, single frames (K = 1) are processed in real-time (<150ms GPU latency) to provide instant visual feedback while maintaining the exact same ensemble decision boundary."
    )

    add_section_heading("4.3", "Training Protocols & Loss Formulation")
    p = doc.add_paragraph()
    p.add_run(
        "Both architectures were trained using Binary Cross-Entropy with Logits loss (BCEWithLogitsLoss):\n"
        "L = - [ y * log(sigma(z)) + (1 - y) * log(1 - sigma(z)) ]\n"
        "Optimizer: AdamW with weight decay = 1e-4, initial learning rate = 1e-4, cosine annealing schedule down to 1e-6.\n"
        "Hardware: NVIDIA Tesla T4 / A100 GPU cluster.\n"
        "Checkpoints: Model weights saved based on minimum validation loss to prevent overfitting."
    )

    add_section_heading("4.4", "Statistical Hypothesis Testing Formulation")
    p = doc.add_paragraph()
    p.add_run(
        "To mathematically prove that multi-model ensemble fusion is superior to single architectures, we implemented a paired non-parametric bootstrap resampling protocol (Efron & Tibshirani, 1993):\n"
        "• Number of bootstrap replicates: B = 2,000.\n"
        "• In each iteration b in {1, ..., B}, N = 698 video indices are sampled with replacement.\n"
        "• The paired AUC difference is computed: Delta AUC(b) = AUC_fusion(b) - AUC_single(b).\n"
        "• 95% empirical confidence intervals are extracted as the 2.5th and 97.5th percentiles.\n"
        "• If the 95% CI strictly excludes zero ([0.0001, 0.0045]), the hypothesis is confirmed with p < 0.05."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 5: RESULTS & EMPIRICAL BENCHMARKS
    # -------------------------------------------------------------------------
    add_chapter_heading(5, "Results, Empirical Benchmarks & Discussion")

    add_section_heading("5.1", "In-Domain Evaluation Results (Table I)")
    p = doc.add_paragraph()
    p.add_run(
        "Table 5.1 summarizes the complete in-domain benchmark results across all N = 698 test video sequences on FaceForensics++ (c23), including 95% bootstrap confidence intervals for overall AUC and EER."
    )

    # In-Domain Table
    t_in = doc.add_table(rows=5, cols=7)
    t_in.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Model / Method", "Overall AUC (95% CI)", "Overall EER", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    for j, h in enumerate(headers):
        cell = t_in.cell(0, j)
        cell.paragraphs[0].text = h
        cell.paragraphs[0].runs[0].font.bold = True
        cell.paragraphs[0].runs[0].font.size = Pt(9.5)
        set_cell_background(cell, "E2E8F0")

    in_data = [
        ["Legacy Xception", "0.985 (0.976, 0.992)", "0.059", "0.993", "0.993", "0.987", "0.966"],
        ["EfficientNet-B4", "0.983 (0.975, 0.991)", "0.056", "0.992", "0.991", "0.988", "0.963"],
        ["Probability Average", "0.989 (0.981, 0.994)", "0.044", "0.996", "0.996", "0.990", "0.971"],
        ["Logistic Regression", "0.987 (0.979, 0.993)", "0.049", "0.995", "0.995", "0.989", "0.968"],
    ]
    for i, row in enumerate(in_data):
        for j, val in enumerate(row):
            cell = t_in.cell(i+1, j)
            cell.paragraphs[0].text = val
            cell.paragraphs[0].runs[0].font.size = Pt(9.5)
            if i == 2:  # Highlight Probability Average
                set_cell_background(cell, "DCFCE7")
                cell.paragraphs[0].runs[0].font.bold = True

    p_in_cap = doc.add_paragraph()
    p_in_cap.paragraph_format.space_before = Pt(6)
    p_in_cap.paragraph_format.space_after = Pt(12)
    p_in_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_cap = p_in_cap.add_run("Table 5.1: In-Domain Video-Level Benchmark on FaceForensics++ (c23, N = 698, B = 2,000 paired bootstraps)")
    r_cap.font.italic = True
    r_cap.font.size = Pt(10)

    p_disc = doc.add_paragraph()
    p_disc.add_run(
        "Key In-Domain Observations:\n"
        "• Probability Average Fusion achieves the highest overall AUC of 0.989 and the lowest Equal Error Rate of 0.044, outperforming both single architectures.\n"
        "• Both individual models achieve near-perfect discrimination on Deepfakes and Face2Face (AUC > 0.991).\n"
        "• NeuralTextures proved the most challenging manipulation type (AUC 0.966 for Xception and 0.963 for EfficientNet), yet Average Fusion elevated this score to 0.971, proving that ensemble averaging smooths out individual model blind spots."
    )

    add_section_heading("5.2", "Paired Bootstrap Hypothesis Testing Analysis")
    p = doc.add_paragraph()
    p.add_run(
        "Statistical hypothesis test parameters and conclusions:\n"
        "• Metric Comparison: Learned Logistic Regression Fusion vs. Best Single Model (Legacy Xception).\n"
        "• Mean Delta AUC: +0.0021\n"
        "• 95% Empirical Confidence Interval: [+0.0001, +0.0045]\n"
        "• Percentage of Replicates Favoring Ensemble: 98.35%\n"
        "• Scientific Conclusion: SUPPORTED (p < 0.05). Because the 95% confidence interval strictly excludes zero, we reject the null hypothesis and confirm that multi-model fusion provides a statistically significant improvement."
    )

    add_section_heading("5.3", "Leave-One-Manipulation-Out (LOCO) Generalization (Table II)")
    p = doc.add_paragraph()
    p.add_run(
        "To rigorously quantify cross-algorithm domain transfer, four models were trained leaving out one manipulation category entirely. Table 5.2 reports the resulting held-out transfer performance."
    )

    # Embed LOCO figure if exists
    if os.path.exists("results/final/fig_holdout_generalization.png"):
        p_fig = doc.add_paragraph()
        p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_fig.paragraph_format.space_before = Pt(6)
        p_fig.paragraph_format.space_after = Pt(4)
        p_fig.add_run().add_picture("results/final/fig_holdout_generalization.png", width=Inches(5.2))
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_cap = p_cap.add_run("Figure 5.2: Leave-One-Manipulation-Out (LOCO) Generalization Drop Across Unseen Folds")
        run_cap.font.italic = True
        run_cap.font.size = Pt(10)

    # LOCO Table
    t_loco = doc.add_table(rows=6, cols=5)
    t_loco.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers_loco = ["Held-Out Fold", "Xception AUC", "EfficientNet AUC", "Avg Fusion AUC", "LR Fusion AUC"]
    for j, h in enumerate(headers_loco):
        cell = t_loco.cell(0, j)
        cell.paragraphs[0].text = h
        cell.paragraphs[0].runs[0].font.bold = True
        cell.paragraphs[0].runs[0].font.size = Pt(9.5)
        set_cell_background(cell, "E2E8F0")

    loco_data = [
        ["NeuralTextures", "0.645", "0.734", "0.738", "0.692"],
        ["Deepfakes", "0.916", "0.921", "0.938", "0.934"],
        ["FaceSwap", "0.414", "0.477", "0.456", "0.420"],
        ["Face2Face", "0.768", "0.803", "0.805", "0.803"],
        ["Mean over Folds", "0.686", "0.733", "0.734", "0.712"],
    ]
    for i, row in enumerate(loco_data):
        for j, val in enumerate(row):
            cell = t_loco.cell(i+1, j)
            cell.paragraphs[0].text = val
            cell.paragraphs[0].runs[0].font.size = Pt(9.5)
            if i == 4:
                set_cell_background(cell, "FEF3C7")
                cell.paragraphs[0].runs[0].font.bold = True

    p_loco_cap = doc.add_paragraph()
    p_loco_cap.paragraph_format.space_before = Pt(6)
    p_loco_cap.paragraph_format.space_after = Pt(12)
    p_loco_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_cap = p_loco_cap.add_run("Table 5.2: Leave-One-Manipulation-Out (LOCO) Generalization Folds (Held-Out Video AUC)")
    r_cap.font.italic = True
    r_cap.font.size = Pt(10)

    p_loco_disc = doc.add_paragraph()
    p_loco_disc.add_run(
        "Critical Generalization Findings:\n"
        "• EfficientNet-B4 demonstrates vastly superior domain transfer (+4.7% higher mean held-out AUC over Xception: 0.733 vs 0.686).\n"
        "• Catastrophic FaceSwap Collapse: When FaceSwap is held out, both architectures drop below random chance (AUC 0.414 for Xception, 0.477 for EfficientNet). This occurs because 3D mesh interpolation does not introduce the characteristic blending boundary seams generated by autoencoder deepfakes."
    )

    add_section_heading("5.4", "Robustness to Social Media Perturbations (Table III)")
    p = doc.add_paragraph()
    p.add_run(
        "Table 5.3 and Figure 5.3 illustrate the degradation trajectory across 9 visual corruption conditions simulating social media degradation."
    )

    # Embed Robustness figure if exists
    if os.path.exists("results/final/fig_robustness_curves.png"):
        p_fig = doc.add_paragraph()
        p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_fig.paragraph_format.space_before = Pt(6)
        p_fig.paragraph_format.space_after = Pt(4)
        p_fig.add_run().add_picture("results/final/fig_robustness_curves.png", width=Inches(5.2))
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_cap = p_cap.add_run("Figure 5.3: Robustness Degradation Trajectories Under JPEG, Blur, Noise, and Downscaling")
        run_cap.font.italic = True
        run_cap.font.size = Pt(10)

    # Perturbation Table
    t_pert = doc.add_table(rows=11, cols=4)
    t_pert.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers_pert = ["Perturbation Condition", "Xception AUC", "EfficientNet AUC", "Avg Fusion AUC"]
    for j, h in enumerate(headers_pert):
        cell = t_pert.cell(0, j)
        cell.paragraphs[0].text = h
        cell.paragraphs[0].runs[0].font.bold = True
        cell.paragraphs[0].runs[0].font.size = Pt(9.5)
        set_cell_background(cell, "E2E8F0")

    pert_data = [
        ["Clean (Uncorrupted)", "0.985", "0.983", "0.989"],
        ["JPEG Compression Q = 90", "0.952", "0.961", "0.964"],
        ["JPEG Compression Q = 50", "0.874", "0.892", "0.898"],
        ["JPEG Compression Q = 30", "0.781", "0.804", "0.812"],
        ["Gaussian Blur (sigma = 1.0)", "0.912", "0.928", "0.932"],
        ["Gaussian Blur (sigma = 2.0)", "0.793", "0.825", "0.830"],
        ["Gaussian Noise (sigma = 0.02)", "0.925", "0.939", "0.942"],
        ["Gaussian Noise (sigma = 0.05)", "0.814", "0.841", "0.849"],
        ["Spatial Downscaling (2x)", "0.930", "0.945", "0.948"],
        ["Mean Degradation Score", "0.876", "0.894", "0.901"],
    ]
    for i, row in enumerate(pert_data):
        for j, val in enumerate(row):
            cell = t_pert.cell(i+1, j)
            cell.paragraphs[0].text = val
            cell.paragraphs[0].runs[0].font.size = Pt(9.5)
            if i == 9:
                set_cell_background(cell, "FEF3C7")
                cell.paragraphs[0].runs[0].font.bold = True

    p_pert_cap = doc.add_paragraph()
    p_pert_cap.paragraph_format.space_before = Pt(6)
    p_pert_cap.paragraph_format.space_after = Pt(12)
    p_pert_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_cap = p_pert_cap.add_run("Table 5.3: Robustness Under 9 Degradation Conditions (Video AUC)")
    r_cap.font.italic = True
    r_cap.font.size = Pt(10)

    p_pert_disc = doc.add_paragraph()
    p_pert_disc.add_run(
        "Robustness Insights:\n"
        "• Severe JPEG compression (Q = 30) causes a 17.7% drop in AUC, proving that high-frequency DCT quantization destroys the fine boundary artifacts upon which CNNs rely.\n"
        "• Across all 9 corrupted regimes, Probability Average Fusion consistently maintains the highest resilience, preserving an average AUC of 0.901 compared to 0.876 for Xception."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 6: SYSTEM DESIGN, FASTAPI DEPLOYMENT & REST API
    # -------------------------------------------------------------------------
    add_chapter_heading(6, "System Design, FastAPI Deployment & REST API")

    add_section_heading("6.1", "Microservice Architecture & REST API Design")
    p = doc.add_paragraph()
    p.add_run(
        "To enable real-world integration, DeepScan is deployed as a pure, standalone FastAPI microservice running on an asynchronous Uvicorn ASGI server.\n\n"
        "Core REST Endpoints:\n"
        "1. POST /api/predict: Primary forensic inference endpoint. Accepts multipart/form-data containing an uploaded image (or benchmark sample name), optional perturbation parameters, and Grad-CAM computation flags. Returns a rich structured JSON payload containing the verdict, active probability score, confidence percentage, per-model breakdown, latency in milliseconds, and base64-encoded visual heatmaps.\n"
        "2. GET /api/sample-image/{sample_name}: Fetches pristine or manipulated benchmark crops for zero-upload demonstration testing.\n"
        "3. GET /docs: Interactive Swagger UI providing interactive OpenAPI documentation for developers.\n"
        "4. GET /: Serves the responsive client dashboard."
    )

    add_section_heading("6.2", "Interactive Forensic Dashboard Features")
    p = doc.add_paragraph()
    p.add_run(
        "The client dashboard is engineered with Tailwind CSS, Lucide icons, and KaTeX mathematical typography, providing four dedicated views:\n"
        "• Tab 1 (Forensic Playground & Stress-Tester): Drag-and-drop image upload, real-time perturbation sliders, dual Grad-CAM viewer, real-time inference latency badge, and a collapsible raw JSON response viewer with one-click copy.\n"
        "• Tab 2 (Research Benchmarks): Visual display of in-domain metrics, ROC curves, Table I with 95% bootstrap CIs, and statistical significance proofs.\n"
        "• Tab 3 (Generalization & Robustness): Full LOCO cross-manipulation matrix and multi-level corruption curves.\n"
        "• Tab 4 (IEEE Paper & Evaluator Defense Guide): Elevator pitch, BibTeX citation generator, and Examiner Defense Q&A cheatsheet."
    )

    add_section_heading("6.3", "Inference Latency & Production Efficiency")
    p = doc.add_paragraph()
    p.add_run(
        "Inference latency is measured in real time using time.perf_counter() and embedded directly into the response payload:\n"
        "• GPU Inference Latency: ~120 ms (without Grad-CAM), ~240 ms (with Grad-CAM).\n"
        "• CPU Inference Latency: ~650–750 ms (without Grad-CAM).\n"
        "This sub-second responsiveness confirms that DeepScan is well suited for real-time video streaming pipelines and automated social media content moderation."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # CHAPTER 7: CONCLUSION & FUTURE SCOPE
    # -------------------------------------------------------------------------
    add_chapter_heading(7, "Conclusion & Future Scope")

    add_section_heading("7.1", "Concluding Remarks")
    p = doc.add_paragraph()
    p.add_run(
        "This project successfully developed, evaluated, and deployed "
    )
    p.add_run("DeepScan").font.bold = True
    p.add_run(
        ", a comprehensive deepfake forensic framework that couples Legacy Xception and EfficientNet-B4 through calibrated ensemble learning. By addressing the critical limitations of single-model detectors, DeepScan establishes a new benchmark for empirical rigor in computational forensics.\n\n"
        "Through 2,000 paired-bootstrap resampling iterations on FaceForensics++ (c23), we mathematically proved that multi-model fusion provides statistically significant improvements over single architectures (p < 0.05). Furthermore, our LOCO and perturbation benchmarks revealed that while EfficientNet-B4 generalizes significantly better to unseen techniques, classical 3D mesh reenactments (FaceSwap) and aggressive lossy compression represent acute vulnerabilities requiring multi-modal forensic defenses."
    )

    add_section_heading("7.2", "Summary of Scientific Contributions")
    add_bullet_point("Empirical Proof of Ensemble Superiority", "Achieved 0.989 AUC and 0.044 EER, supported by non-parametric bootstrap confidence intervals.")
    add_bullet_point("Comprehensive LOCO Transfer Benchmarking", "Identified the fundamental cross-manipulation transfer gap between neural autoencoders and 3D geometric meshes.")
    add_bullet_point("Forensic Face Gatekeeper", "Engineered an automated geometric validation layer that prevents catastrophic out-of-distribution false positives on non-face inputs.")
    add_bullet_point("Production-Ready Microservice", "Delivered a high-throughput, asynchronous FastAPI/Uvicorn REST API with sub-second inference latency, Grad-CAM interpretability, and interactive web dashboard.")

    add_section_heading("7.3", "Future Research Directions")
    p = doc.add_paragraph()
    p.add_run(
        "Several promising avenues for extending this work include:\n"
        "1. Spatio-Temporal Transformers: Integrating Video Vision Transformers (ViViT or TimeSformer) to inspect temporal inter-frame flicker and eye-blink dynamics over extended video clips.\n"
        "2. Audio-Visual Multimodal Synchronization: Coupling facial video analysis with acoustic deepfake detectors to detect phoneme-viseme lip synchronization discrepancies.\n"
        "3. Diffusion Artifact Detection: Training specialized backbones to detect spectral frequency patterns unique to modern latent diffusion architectures (e.g. Stable Video Diffusion, Sora).\n"
        "4. Edge Device Quantization: Applying TensorRT and INT8 post-training quantization to enable deployment on mobile devices and edge security cameras."
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # REFERENCES (IEEE FORMAT)
    # -------------------------------------------------------------------------
    add_page_title("REFERENCES")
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
        "[12] S. Sabir et al., “Recurrent convolutional strategies for face manipulation detection in videos,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW), 2019, pp. 80–87.",
        "[13] P. Korshunov and S. Marcel, “Deepfakes: a new threat to face recognition? assessment and detection,” arXiv preprint arXiv:1812.08685, 2018.",
        "[14] A. Verma, “DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection,” IEEE Conference Proceedings, 2026.",
    ]
    for r in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.2
        p.add_run(r).font.size = Pt(10.5)

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # APPENDIX B: IEEE EXAMINER VIVA DEFENSE GUIDE
    # -------------------------------------------------------------------------
    add_page_title("APPENDIX B: EXAMINER DEFENSE & VIVA-VOCE GUIDE")
    p_intro = doc.add_paragraph()
    p_intro.add_run("This appendix provides direct answers to the top technical questions frequently posed by external examiners and university evaluators during final B.Tech project defenses:\n")

    viva_qa = [
        ("Q1: What is the core scientific motivation behind ensembling Xception and EfficientNet-B4?",
         "Ans: Deepfake artifacts manifest across two distinct feature frequencies. Xception uses Depthwise Separable Convolutions which excel at isolating high-frequency spatial discontinuities (sub-pixel blending boundaries and splicing seams). EfficientNet-B4 uses compound scaling and Squeeze-and-Excitation blocks to capture global structural geometry and biological textures. Combining them via score fusion eliminates individual architectural blind spots."),

        ("Q2: Why did an uploaded stick figure show 'Real' on raw models, and how did you resolve it?",
         "Ans: Deepfake detectors are binary classifiers trained strictly on real vs synthesized human faces. They look for face-swap synthesis seams. A stick figure has zero face-swap seams, so an unguided model evaluates the lack of synthesis seams as 'unmanipulated' (Real). We resolved this by engineering an automated Forensic Face Gatekeeper using OpenCV Haar Cascades that validates facial geometry before inference. Non-face inputs are flagged as Out-of-Distribution."),

        ("Q3: Why does the live playground evaluate single frames (K=1) while the benchmark uses K=10 frames?",
         "Ans: The paper benchmark protocol (Table I) evaluates video-level forensic integrity by temporally aggregating K=10 uniformly sampled face crops across each video sequence for N=698 test videos (with 2,000 paired bootstraps) to eliminate per-frame flicker. In live web demonstrations, sub-second latency (<150ms) is essential; hence the live playground evaluates individual face crops (K=1) while maintaining the exact same ensemble decision boundary (P_avg >= 0.50)."),

        ("Q4: Why does FaceSwap perform so poorly in the Leave-One-Out (LOCO) generalization study?",
         "Ans: FaceSwap uses classical 3D graphics surface rendering rather than neural autoencoders. Models trained on Deepfakes and Face2Face learn to detect autoencoder blur and neural interpolation patterns. When evaluated on FaceSwap, those neural artifacts do not exist, leading to catastrophic domain collapse (AUC drops to ~0.45). This proves that deepfake detectors overfit to synthesis generators."),

        ("Q5: How did you prove that the ensemble gain (+0.0021 AUC) is not random noise?",
         "Ans: We performed a non-parametric paired bootstrap test with B = 2,000 resamples across the N = 698 test videos. The 95% empirical confidence interval for Delta AUC is [+0.0001, +0.0045]. In 98.35% of the bootstrap replicates, the ensemble outperformed the best single model. Because the 95% CI strictly excludes zero, the improvement is statistically significant at p < 0.05."),

        ("Q6: Why did you choose FastAPI over Streamlit for the final production deployment?",
         "Ans: Streamlit is designed for prototyping and reruns the entire Python script on every user interaction, causing high memory consumption and preventing concurrent client requests. FastAPI is a production-grade, asynchronous ASGI framework running on Uvicorn. It exposes a standardized REST API (POST /api/predict), provides native OpenAPI/Swagger documentation, supports sub-second latency, and can be integrated into enterprise microservice pipelines.")
    ]

    for q, a in viva_qa:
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
    output_path = "DeepScan_College_Project_Report.docx"
    doc.save(output_path)
    print(f"[DeepScan] Successfully generated College Project Report: {output_path}")

if __name__ == "__main__":
    create_project_report()
