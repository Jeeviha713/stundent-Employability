try:
    import pypdf
except ImportError:
    pypdf = None

def extract_text_from_pdf(file):
    """Extract text from PDF using pypdf library"""
    if pypdf is None:
        return "pypdf not installed. Please install: pip install pypdf"
    
    text = ""
    try:
        pdf_reader = pypdf.PdfReader(file)
        for page in pdf_reader.pages:
            text += page.extract_text()
    except Exception as e:
        return f"Error reading PDF: {str(e)}"
    
    return text