import re
from fpdf import FPDF


def _clean(text) -> str:
    """Make text safe for the built-in Helvetica font (latin-1 only, no markdown/emoji)."""
    text = str(text)
    text = text.replace("**", "").replace("*", "")
    for src, dst in {"•": "-", "–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "…": "..."}.items():
        text = text.replace(src, dst)
    text = text.encode("latin-1", "ignore").decode("latin-1")   # drops emoji
    return re.sub(r"[ \t]+\n", "\n", text).strip()


class ChatReportPDF(FPDF):
    def header(self):
        self.set_font('Helvetica', 'B', 15)
        self.set_text_color(30, 41, 59)
        self.cell(0, 10, 'Student Mental Health Chat Transcript & Assessment Report', new_x='LMARGIN', new_y='NEXT', align='C')
        self.set_font('Helvetica', 'I', 9)
        self.set_text_color(100, 116, 139)
        self.cell(0, 5, 'Confidential - Student AI Chat Assistant & Clinical Referral System', new_x='LMARGIN', new_y='NEXT', align='C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(148, 163, 184)
        self.cell(0, 10, f'Page {self.page_no()}', align='C')


def _risk_colour(level):
    if level == "High Risk":
        return (225, 29, 72)
    if level == "Moderate Risk":
        return (217, 119, 6)
    return (16, 185, 129)


def _text(pdf, h, txt):
    """multi_cell that always returns the cursor to the left margin."""
    pdf.multi_cell(0, h, _clean(txt), new_x='LMARGIN', new_y='NEXT')


def generate_pdf_report(student_name, student_id, city, course, chat_history,
                        max_risk_level, max_risk_score, hospitals, condition=None):
    pdf = ChatReportPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # --- Student details card -------------------------------------------------
    pdf.set_fill_color(241, 245, 249)
    pdf.rect(10, 30, 190, 24, 'F')
    pdf.set_xy(15, 33)
    pdf.set_font('Helvetica', 'B', 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, _clean(f"Student Name: {student_name}  |  ID: {student_id}"), new_x='LMARGIN', new_y='NEXT')
    pdf.set_x(15)
    pdf.cell(0, 6, _clean(f"City / Region: {city}  |  Course: {course}"), new_x='LMARGIN', new_y='NEXT')
    pdf.set_x(15)
    pdf.set_text_color(*_risk_colour(max_risk_level))
    pdf.cell(0, 6, _clean(f"Peak Risk Level: {max_risk_level} (Peak Score: {max_risk_score}/100)"),
             new_x='LMARGIN', new_y='NEXT')
    pdf.set_y(58)

    # --- Condition summary ----------------------------------------------------
    if condition and not condition.get("no_data"):
        pdf.set_font('Helvetica', 'B', 12)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 8, "Assessed Condition (from this conversation)", new_x='LMARGIN', new_y='NEXT')

        pdf.set_font('Helvetica', 'B', 11)
        pdf.set_text_color(*_risk_colour(condition["risk_level"]))
        pdf.cell(0, 6, _clean(f"{condition['label']}  -  score {condition['score']}/100"), new_x='LMARGIN', new_y='NEXT')

        pdf.set_font('Helvetica', '', 9)
        pdf.set_text_color(51, 65, 85)
        _text(pdf, 5, condition["meaning"])
        if condition.get("trend_text"):
            _text(pdf, 5, "Trend: " + condition["trend_text"])

        if condition.get("profile"):
            pdf.ln(2)
            pdf.set_font('Helvetica', 'B', 10)
            pdf.set_text_color(15, 23, 42)
            pdf.cell(0, 6, "Stress profile:", new_x='LMARGIN', new_y='NEXT')
            pdf.set_font('Helvetica', '', 9)
            pdf.set_text_color(51, 65, 85)
            for dim, val in condition["profile"].items():
                _text(pdf, 5, f"  - {dim}: {int(val)}%")

        if condition.get("steps"):
            pdf.ln(2)
            pdf.set_font('Helvetica', 'B', 10)
            pdf.set_text_color(15, 23, 42)
            pdf.cell(0, 6, "Suggested next steps:", new_x='LMARGIN', new_y='NEXT')
            pdf.set_font('Helvetica', '', 9)
            pdf.set_text_color(51, 65, 85)
            for step in condition["steps"]:
                _text(pdf, 5, f"  - {step}")

        pdf.ln(2)
        pdf.set_font('Helvetica', 'I', 8)
        pdf.set_text_color(100, 116, 139)
        _text(pdf, 4, "This is an automated screening based on the words used in the chat. It is not a medical "
                      "diagnosis. Please consult a qualified professional for a proper assessment.")
        pdf.ln(5)

    # --- Chat transcript ------------------------------------------------------
    pdf.set_font('Helvetica', 'B', 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, "Conversation Transcript:", new_x='LMARGIN', new_y='NEXT')

    for msg in chat_history:
        is_student = msg['role'] == 'user'
        pdf.set_font('Helvetica', 'B', 10)
        pdf.set_text_color(*((30, 41, 59) if is_student else (37, 99, 235)))
        pdf.cell(0, 6, "Student:" if is_student else "AI Companion:", new_x='LMARGIN', new_y='NEXT')
        pdf.set_font('Helvetica', '', 9)
        pdf.set_text_color(71, 85, 105)
        _text(pdf, 5, msg['content'])
        pdf.ln(2)

    pdf.ln(4)

    # --- Facilities -----------------------------------------------------------
    pdf.set_font('Helvetica', 'B', 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, _clean(f"Recommended Medical Centers & Helplines in {city}:"), new_x='LMARGIN', new_y='NEXT')
    pdf.set_font('Helvetica', '', 9)
    pdf.set_text_color(30, 41, 59)
    for h in hospitals:
        _text(pdf, 5, f"  [+] {h}")

    return bytes(pdf.output())
