import os
from datetime import datetime
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

def generate_pdf_report(patient_data: dict, risk_score: float, risk_label: str, 
                        shap_values: list, feature_names: list, narrative: str, 
                        top_factors: list) -> str:
    """Generates a professional clinical PDF report.

    Args:
        patient_data: Dictionary of patient input features.
        risk_score: Estimated mortality risk score (0.0 to 1.0).
        risk_label: Risk label tier ('Low Risk', 'Medium Risk', 'High Risk').
        shap_values: List of all 20 SHAP values.
        feature_names: List of all 20 feature names.
        narrative: Clinical narrative summary string.
        top_factors: List of top factors.

    Returns:
        The file path to the generated PDF.
    """
    os.makedirs("tmp", exist_ok=True)
    pdf_path = os.path.join("tmp", "patient_report.pdf")
    
    # Create document
    doc = SimpleDocTemplate(
        pdf_path, 
        pagesize=letter,
        rightMargin=40, 
        leftMargin=40, 
        topMargin=40, 
        bottomMargin=40
    )
    story = []
    styles = getSampleStyleSheet()
    
    # Custom Styles
    title_style = ParagraphStyle(
        name='TitleStyle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#0F172A'),
        spaceAfter=4
    )
    
    meta_style = ParagraphStyle(
        name='MetaStyle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        textColor=colors.HexColor('#64748B'),
        spaceAfter=15
    )
    
    section_title_style = ParagraphStyle(
        name='SectionTitle',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#1E293B'),
        spaceBefore=12,
        spaceAfter=8
    )
    
    body_style = ParagraphStyle(
        name='ReportBody',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#334155'),
        spaceAfter=8
    )
    
    disclaimer_style = ParagraphStyle(
        name='DisclaimerStyle',
        fontName='Helvetica-Oblique',
        fontSize=8,
        leading=10,
        alignment=1, # Center
        textColor=colors.HexColor('#64748B')
    )

    # 1. Header Section
    story.append(Paragraph("Clinical Risk Engine — Patient Report", title_style))
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph(f"Generated: {timestamp} | ICU Decision Support System", meta_style))
    story.append(Spacer(1, 5))
    
    # 2. Risk Score Badge (Colored table container)
    if risk_label == "Low Risk":
        bg_color = colors.HexColor('#DCFCE7')  # Light green
        border_color = colors.HexColor('#16A34A')
        text_color = colors.HexColor('#15803D')
        badge_text = "LOW RISK STATUS"
    elif risk_label == "Medium Risk":
        bg_color = colors.HexColor('#FEF3C7')  # Light amber
        border_color = colors.HexColor('#D97706')
        text_color = colors.HexColor('#B45309')
        badge_text = "ELEVATED RISK STATUS"
    else:
        bg_color = colors.HexColor('#FEE2E2')  # Light red
        border_color = colors.HexColor('#DC2626')
        text_color = colors.HexColor('#B91C1C')
        badge_text = "CRITICAL RISK / HIGH HAZARD"

    badge_style = ParagraphStyle(
        name='BadgeStyle',
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=15,
        alignment=1, # Center
        textColor=text_color
    )
    
    badge_content = Paragraph(f"{badge_text} : {risk_score * 100:.1f}% Mortality Probability", badge_style)
    badge_table = Table([[badge_content]], colWidths=[530])
    badge_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), bg_color),
        ('PADDING', (0,0), (-1,-1), 10),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOX', (0,0), (-1,-1), 1.5, border_color),
    ]))
    
    story.append(badge_table)
    story.append(Spacer(1, 10))
    
    # 3. Clinical Narrative Paragraph
    story.append(Paragraph("Clinical Narrative Summary", section_title_style))
    story.append(Paragraph(narrative, body_style))
    story.append(Spacer(1, 5))
    
    # 4. Patient Demographics & Key Vitals Table
    story.append(Paragraph("Patient Physiology Summary", section_title_style))
    vitals_data = [
        [
            Paragraph(f"<b>Age:</b> {patient_data.get('age', 'N/A')} yrs", body_style),
            Paragraph(f"<b>APACHE II Score:</b> {patient_data.get('apache_score', 'N/A')}", body_style)
        ],
        [
            Paragraph(f"<b>Biological Sex:</b> {'Male' if patient_data.get('gender') == 1 else 'Female'}", body_style),
            Paragraph(f"<b>GCS Score:</b> {patient_data.get('gcs_score', 'N/A')}", body_style)
        ],
        [
            Paragraph(f"<b>Heart Rate:</b> {patient_data.get('heart_rate', 'N/A')} bpm", body_style),
            Paragraph(f"<b>BP (Systolic/Diastolic):</b> {patient_data.get('systolic_bp', 'N/A')}/{patient_data.get('diastolic_bp', 'N/A')} mmHg", body_style)
        ],
        [
            Paragraph(f"<b>Oxygen Saturation (SpO2):</b> {patient_data.get('spo2', 'N/A')}%", body_style),
            Paragraph(f"<b>Serum Creatinine:</b> {patient_data.get('creatinine', 'N/A')} mg/dL", body_style)
        ]
    ]
    vitals_table = Table(vitals_data, colWidths=[265, 265])
    vitals_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('LINEBELOW', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
    ]))
    story.append(vitals_table)
    story.append(Spacer(1, 10))
    
    # 5. Top SHAP Factors Table (Top 10)
    story.append(Paragraph("Explainability Diagnostics (Top Contributing Factors)", section_title_style))
    
    # Sort SHAP values by absolute value
    abs_shaps = np.abs(np.array(shap_values))
    sorted_idx = np.argsort(abs_shaps)[::-1][:10]
    
    table_data = [["Rank", "Clinical Feature", "Patient Value", "SHAP Impact", "Direction"]]
    
    for rank, idx in enumerate(sorted_idx, 1):
        feat_name = feature_names[idx]
        shap_val = shap_values[idx]
        val = patient_data.get(feat_name, "N/A")
        
        # Format feature value
        if isinstance(val, float):
            val_str = f"{val:.2f}"
        else:
            val_str = str(val)
            
        clean_name = feat_name.replace("_", " ").title()
        dir_str = "↑ Increases Risk" if shap_val > 0 else "↓ Decreases Risk"
        dir_color = '#EF4444' if shap_val > 0 else '#10B981'
        
        dir_cell = Paragraph(f"<font color='{dir_color}'><b>{dir_str}</b></font>", body_style)
        shap_cell = Paragraph(f"<font color='{dir_color}'><b>{shap_val:+.4f}</b></font>", body_style)
        
        table_data.append([
            Paragraph(str(rank), body_style),
            Paragraph(clean_name, body_style),
            Paragraph(val_str, body_style),
            shap_cell,
            dir_cell
        ])
        
    factors_table = Table(table_data, colWidths=[40, 160, 90, 90, 150])
    factors_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1E293B')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
    ]))
    
    # Style Header text
    header_style = ParagraphStyle(
        name='HeaderStyle',
        fontName='Helvetica-Bold',
        fontSize=9.5,
        textColor=colors.white
    )
    for col in range(5):
        factors_table._cellvalues[0][col] = Paragraph(table_data[0][col], header_style)
        
    story.append(factors_table)
    story.append(Spacer(1, 20))
    
    # 6. Disclaimer Footer
    story.append(Paragraph(
        "Generated by Clinical Risk Engine v1.0 — For clinical decision support only, "
        "not a substitute for clinical judgment.", 
        disclaimer_style
    ))
    
    # Build PDF doc
    doc.build(story)
    return pdf_path
