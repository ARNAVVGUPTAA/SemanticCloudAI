"""Document ingestion shared by the HTTP API, Downloads and WhatsApp."""
import functools
from pathlib import Path
import shutil
import subprocess
import threading

from scan import fragmented, scan_page

LIMIT = 32 * 1024**2
EXTENSIONS = frozenset({'.pdf', '.txt', '.md', '.jpg', '.jpeg', '.png'})


def read_upload(request):
    size = int(request.headers.get('Content-Length', 0))
    if not 0 < size <= LIMIT:
        raise ValueError('Select a nonempty file up to 32 MiB')
    data = request.rfile.read(size)
    if len(data) != size:
        raise ValueError('Incomplete file')
    return data


@functools.cache
def ocr():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        raise ValueError('OCR unavailable. Install dependencies with setup.sh')
    return RapidOCR()


def read_image(data):
    lines, _ = ocr()(data)
    return '\n'.join(line[1] for line in lines or [])


_extract_lock = threading.Lock()


def extract(name,data):
    # PyMuPDF and the single OCR session are shared by HTTP and the scanner.
    with _extract_lock:
        return _extract(name,data)


def _extract(name,data):
    ext = Path(name).suffix.lower()
    if ext in ('.txt','.md'):
        text = data.decode('utf-8-sig')
    elif ext in ('.png','.jpg','.jpeg'):
        text = read_image(data)
    elif ext == '.pdf':
        try:
            import pymupdf
        except ImportError:
            if not shutil.which('pdftotext'):
                raise ValueError('Install PyMuPDF or pdftotext')
            proc = subprocess.run(['pdftotext','-','-'],input=data,capture_output=True,timeout=60)
            if proc.returncode:
                raise ValueError('Cannot read PDF')
            text = proc.stdout.decode()
        else:
            with pymupdf.open(stream=data,filetype='pdf') as pdf:
                pages = []
                for page in pdf:
                    content = page.get_text()
                    if not content.strip() or fragmented(content):
                        try:
                            content = scan_page(page,content,ocr())
                        except (ImportError,ValueError):
                            if not content.strip():
                                raise
                    pages.append(content)
                text = '\n'.join(pages)
    else:
        raise ValueError('Unsupported file type')
    if not text.strip() or '\x00' in text:
        raise ValueError('No readable text found. Scans require OCR.')
    return text.strip()
