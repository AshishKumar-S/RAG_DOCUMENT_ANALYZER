import io
import fitz  # PyMuPDF - reads PDFs and can also render pages as images
import pytesseract  # Python wrapper around the Tesseract OCR engine
from PIL import Image
from langchain_core.documents import Document

# A page needs at least this many characters of extracted text before we
# trust it as "real text". Scanned pages / photographed pages / pages that
# are just an embedded picture usually extract to 0 (or a few junk) characters
# here, which tells us to fall back to OCR instead.
MIN_TEXT_LENGTH = 30


def load_pdf(file_path):
    """
    Loads a PDF and returns a list of LangChain Document objects, one per page.

    Two extraction strategies are combined so BOTH normal PDFs and
    image-based PDFs work:

      1. Native text extraction (fast): works when the PDF has a real,
         selectable text layer (e.g. exported from Word, Google Docs, etc.)

      2. OCR fallback (slower, but necessary): triggers automatically when
         a page's native text is too short. This covers scanned documents,
         photographed pages, and PDFs where a page is just one big image
         (e.g. a screenshot pasted into the PDF).
    """
    documents = []
    pdf = fitz.open(file_path)

    for page_number in range(len(pdf)):
        page = pdf[page_number]

        # --- Strategy 1: native text extraction ---
        text = page.get_text().strip()

        # --- Strategy 2: OCR fallback for image-only pages ---
        if len(text) < MIN_TEXT_LENGTH:
            text = ocr_page(page)

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    # Keeping the page number lets us later tell the user
                    # exactly which page an answer came from.
                    metadata={"source": file_path, "page": page_number + 1},
                )
            )

    pdf.close()
    return documents


def ocr_page(page, zoom=2):
    """
    Converts one PDF page into a picture, then runs OCR (Optical Character
    Recognition) on that picture to read out any text it contains.

    OCR = the technology that looks at pixels in an image and recognizes
    which pixels form letters/words, effectively "reading" a picture the
    way a human would.

    zoom=2 renders the page at roughly double resolution (about 144 DPI
    instead of the default 72 DPI). Higher resolution = sharper letters =
    much more accurate OCR, especially for small fonts.
    """
    matrix = fitz.Matrix(zoom, zoom)
    pixmap = page.get_pixmap(matrix=matrix)          # render page -> image
    image = Image.open(io.BytesIO(pixmap.tobytes("png")))
    return pytesseract.image_to_string(image)         # image -> text