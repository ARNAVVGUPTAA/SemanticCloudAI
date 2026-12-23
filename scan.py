"""Detect fragmented OCR layers and enhance scanned paper before recognition."""
import re
import numpy as np


def fragmented(text):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    fragments = sum(1 for s in lines if 2 <= len(s) <= 8 and s.isupper() and s.isalpha())
    return (fragments >= 15 and fragments >= len(lines)*.13) or text.count('\ufffd') > 10


def suppress_background(gray):
    import cv2
    # Estimate nearby paper brightness, then retain dark ink with a soft transition.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31))
    background = cv2.blur(cv2.dilate(gray,kernel),(31,31))
    contrast = cv2.subtract(background,gray).astype('int16')
    return np.clip(255-(contrast-60)*5,0,255).astype('uint8')


def reading_order(lines):
    rows = []
    for box,text,confidence in sorted(lines,key=lambda line:np.mean(np.array(line[0])[:,1])):
        coords = np.asarray(box)
        y = coords[:,1].mean()
        height = np.ptp(coords[:,1])
        if not rows or y-center > .75*min(height,last_height):
            rows.append([])
            center,last_height = y,height
        rows[-1].append((coords[:,0].min(),text))
    return '\n'.join('   '.join(text for _,text in sorted(row)) for row in rows)


def scan_page(page,original,recognizer):
    import pymupdf
    import cv2
    scale = 1800/max(page.rect.width,page.rect.height)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale,scale),colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width)
    def recognize(image):
        lines,_ = recognizer(cv2.cvtColor(image,cv2.COLOR_GRAY2BGR))
        return reading_order(lines or [])
    if not original.strip():
        original = recognize(gray)
        if not fragmented(original):
            return original
    clean = recognize(suppress_background(gray))
    if fragmented(clean) or len(re.findall(r'\w',clean)) < max(30,len(re.findall(r'\w',original))*.18):
        return original
    return clean
