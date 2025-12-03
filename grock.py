import os, io, sys, tempfile, shutil, logging, hashlib, math, re
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import pytesseract
from pytesseract import Output
import easyocr
import fitz
import pdfplumber
from pdf2image import convert_from_path
from docx import Document
from docx.shared import Inches, Pt
import layoutparser as lp
from tqdm import tqdm
import torch

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("pdf2doc_optimized")

# ============= БЛОК 3: ПАРАМЕТРЫ =============
USE_GPU = torch.cuda.is_available()
print(f"GPU доступен: {USE_GPU}")

if USE_GPU:
    DPI_RENDER = 400
    MIN_GRAPHIC_AREA = 2000
    EXPAND_PX = 10
else:
    DPI_RENDER = 300
    MIN_GRAPHIC_AREA = 3000
    EXPAND_PX = 8

IOU_MERGE_THRESH = 0.35
SKIP_FULLPAGE_RATIO = 0.95

# ============= БЛОК 4: ИНИЦИАЛИЗАЦИЯ OCR =============
try:
    easy_reader = easyocr.Reader(['ru', 'en'], gpu=USE_GPU)
    print(f"EasyOCR инициализирован (GPU: {USE_GPU})")
except Exception as e:
    print(f"EasyOCR ошибка: {e}")
    easy_reader = None

# ============= БЛОК 5: ИНИЦИАЛИЗАЦИЯ LAYOUTPARSER =============
LAYOUT_MODEL = None
candidates = [
    "lp://efficientdet/PubLayNet",
    "lp://Palaute/Palaute-Paddledetection",
    "lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config"
]
for uri in candidates:
    try:
        print(f"Trying: {uri}")
        LAYOUT_MODEL = lp.AutoLayoutModel(uri)
        print(f"Loaded LAYOUT_MODEL from {uri}")
        break
    except Exception as e:
        print(f"Failed: {uri}, {type(e).__name__}")


if LAYOUT_MODEL is None:
    print("LAYOUT_MODEL не загружен (будет использован fallback)")

# ============= БЛОК 6: УТИЛИТЫ =============
_re_control = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+')


def clean_text_for_docx(text):
    if text is None: return ""
    if not isinstance(text, str):
        try:
            text = str(text)
        except:
            return ""
    text = _re_control.sub(" ", text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    lines = [ln.rstrip() for ln in text.splitlines()]
    return "\n".join(lines).strip()


def pil_to_cv(pil):
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def cv_to_pil(cvimg):
    if cvimg.ndim == 2:
        return Image.fromarray(cvimg)
    return Image.fromarray(cv2.cvtColor(cvimg, cv2.COLOR_BGR2RGB))


def file_md5_bytes(b: bytes):
    h = hashlib.md5()
    h.update(b)
    return h.hexdigest()


# ============= БЛОК 8: ОБЪЕДИНЕНИЕ БОКСОВ =============
def merge_boxes_xywh(boxes, iou_thresh=IOU_MERGE_THRESH):
    if not boxes: return []
    rects = [(x, y, x + w, y + h) for (x, y, w, h) in boxes]
    picked = []
    rects = sorted(rects, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)

    while rects:
        bx1, by1, bx2, by2 = rects.pop(0)
        rest = []
        for rx1, ry1, rx2, ry2 in rects:
            i_x1 = max(bx1, rx1)
            i_y1 = max(by1, ry1)
            i_x2 = min(bx2, rx2)
            i_y2 = min(by2, ry2)

            if i_x2 <= i_x1 or i_y2 <= i_y1:
                inter = 0
            else:
                inter = (i_x2 - i_x1) * (i_y2 - i_y1)

            area_a = (bx2 - bx1) * (by2 - by1)
            area_b = (rx2 - rx1) * (ry2 - ry1)
            iou = inter / float(area_a + area_b - inter + 1e-9)

            if iou > iou_thresh:
                bx1 = min(bx1, rx1)
                by1 = min(by1, ry1)
                bx2 = max(bx2, rx2)
                by2 = max(by2, ry2)
            else:
                rest.append((rx1, ry1, rx2, ry2))

        picked.append((bx1, by1, bx2, by2))
        rects = rest

    return [(x1, y1, x2 - x1, y2 - y1) for (x1, y1, x2, y2) in picked]


# ============= БЛОК 9: ОБНАРУЖЕНИЕ ГРАФИКИ =============
def detect_graphic_regions_local(pil_img, min_area=MIN_GRAPHIC_AREA, expand_px=EXPAND_PX, debug_dir=None):
    img = np.array(pil_img.convert('RGB'))[:, :, ::-1].copy()
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h_param = 7 if max(h, w) < 2000 else 10
    gray = cv2.fastNlMeansDenoising(gray, None, h_param, 7, 21)

    text_mask = np.ones((h, w), dtype=np.uint8) * 255
    try:
        data = pytesseract.image_to_data(
            Image.fromarray(img[:, :, ::-1]),
            output_type=Output.DICT,
            config='--psm 3'
        )
        n = len(data.get('level', []))
        for i in range(n):
            conf_s = data['conf'][i]
            try:
                conf = int(conf_s) if str(conf_s).isdigit() else int(float(conf_s))
            except:
                conf = -1

            bw = int(data['width'][i])
            bh = int(data['height'][i])

            if conf >= 30 and bw * bh > 100:
                x = int(data['left'][i])
                y = int(data['top'][i])
                pad = 2
                cv2.rectangle(
                    text_mask,
                    (max(0, x - pad), max(0, y - pad)),
                    (min(w, x + bw + pad), min(h, y + bh + pad)),
                    0, -1
                )
    except Exception as e:
        logger.warning(f"Text masking failed: {e}")

    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = 255 - th
    non_text = cv2.bitwise_and(inv, inv, mask=(text_mask > 0).astype('uint8') * 255)

    kernel_size = max(5, min(15, int(min(h, w) * 0.003)))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    closed = cv2.morphologyEx(non_text, cv2.MORPH_CLOSE, kernel_close)
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []

    min_width_ratio = 0.02
    min_height_ratio = 0.02

    for cnt in contours:
        x, y, bw_box, bh_box = cv2.boundingRect(cnt)
        area = bw_box * bh_box

        if area < min_area:
            continue

        if bw_box < min_width_ratio * w or bh_box < min_height_ratio * h:
            continue

        aspect_ratio = max(bw_box, bh_box) / min(bw_box, bh_box)
        if aspect_ratio > 20:
            continue

        x0 = max(0, x - expand_px)
        y0 = max(0, y - expand_px)
        x1 = min(w, x + bw_box + expand_px)
        y1 = min(h, y + bh_box + expand_px)
        boxes.append((x0, y0, x1 - x0, y1 - y0))

    boxes = merge_boxes_xywh(boxes, iou_thresh=IOU_MERGE_THRESH)

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        vis = img.copy()
        for (x, y, ww, hh) in boxes:
            cv2.rectangle(vis, (x, y), (x + ww, y + hh), (0, 255, 0), 3)
        cv2.imwrite(os.path.join(debug_dir, "detected_graphics.png"), vis)

    return boxes


# ============= БЛОК 10: LAYOUTPARSER ДЕТЕКЦИЯ =============
def detect_layout_lp(img_bgr):
    global LAYOUT_MODEL
    if LAYOUT_MODEL is None:
        return None
    try:
        layout = LAYOUT_MODEL.detect(img_bgr)
        blocks = []
        for lb in layout:
            lbl = getattr(lb, "type", getattr(lb, "label", "text")).lower()
            coords = tuple(map(int, map(round, lb.coordinates)))
            blocks.append({'type': lbl, 'bbox': coords})
        return sorted(blocks, key=lambda b: b['bbox'][1])
    except Exception as e:
        logger.warning(f"layout detect failed: {e}")
        return None


# ============= БЛОК 11: OCR ФУНКЦИИ =============
def post_process_ocr_text(text):
    if not text:
        return ""

    replacements = {
        'А́': 'А', 'а́': 'а', 'Е́': 'Е', 'е́': 'е',
        'И́': 'И', 'и́': 'и', 'О́': 'О', 'о́': 'о',
        'У́': 'У', 'у́': 'у', 'Ы́': 'Ы', 'ы́': 'ы',
        'Э́': 'Э', 'э́': 'э', 'Ю́': 'Ю', 'ю́': 'ю',
        'Я́': 'Я', 'я́': 'я',
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    lines = text.split('\n')
    cleaned_lines = [line for line in lines if len(line.strip()) > 1]

    return '\n'.join(cleaned_lines)


def adaptive_group_words_to_lines(pytess_data, y_tol_ratio=0.6, conf_thresh=10):
    n = len(pytess_data.get('level', []))
    words = []
    for i in range(n):
        text = pytess_data['text'][i].strip()
        if not text: continue
        try:
            conf = float(pytess_data['conf'][i])
        except:
            conf = -1.0
        if conf < conf_thresh: continue

        left = int(pytess_data['left'][i])
        top = int(pytess_data['top'][i])
        width = int(pytess_data['width'][i])
        height = int(pytess_data['height'][i])
        cy = top + height / 2
        words.append({
            'text': text, 'left': left, 'top': top,
            'width': width, 'height': height, 'cy': cy
        })

    if not words: return []

    heights = [w['height'] for w in words if w['height'] > 0]
    h_med = int(np.median(heights)) if heights else 12
    y_tol = max(3, int(h_med * y_tol_ratio))

    groups = []
    words_sorted = sorted(words, key=lambda w: w['cy'])
    for w in words_sorted:
        placed = False
        for g in groups:
            if abs(g['cy_med'] - w['cy']) <= y_tol:
                g['words'].append(w)
                g['cy_med'] = np.median([x['cy'] for x in g['words']])
                placed = True
                break
        if not placed:
            groups.append({'words': [w], 'cy_med': w['cy']})

    lines = []
    groups_sorted = sorted(groups, key=lambda g: g['cy_med'])
    for g in groups_sorted:
        parts = [x['text'] for x in sorted(g['words'], key=lambda z: z['left'])]
        lines.append(" ".join(parts))

    return lines


def ocr_block_with_tesseract(pil_crop, lang="rus+eng", conf_thresh=8, psm=6, expand_px=6):
    try:
        W, H = pil_crop.size
        img_array = np.array(pil_crop)
        if img_array.ndim == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        enhanced = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)
        enhanced_pil = Image.fromarray(enhanced)

        config = f'--oem 3 --psm {psm}'
        data = pytesseract.image_to_data(
            enhanced_pil,
            lang=lang,
            output_type=Output.DICT,
            config=config
        )

        lines = adaptive_group_words_to_lines(data, y_tol_ratio=0.7, conf_thresh=conf_thresh)

        joined = "\n".join(lines).strip()
        if len(joined) < 6:
            lines2 = adaptive_group_words_to_lines(data, y_tol_ratio=0.9, conf_thresh=max(3, conf_thresh - 5))
            joined = "\n".join(lines2).strip()

        if len(joined) >= 6:
            logger.info("OCR: Used pytesseract (data mode)")
            return post_process_ocr_text(joined)

        text = pytesseract.image_to_string(enhanced_pil, lang=lang, config=config)
        if text and len(text.strip()) > 5:
            logger.info("OCR: Used pytesseract (string mode)")
            return post_process_ocr_text(text)

        if easy_reader:
            try:
                results = easy_reader.readtext(np.array(pil_crop)[:, :, ::-1])
                text = "\n".join([r[1] for r in results if r[2] > 0.25])
                if text and len(text.strip()) > 5:
                    logger.info("OCR: Used easyocr fallback")
                    return post_process_ocr_text(text)
            except Exception as e:
                logger.warning(f"EasyOCR fallback failed: {e}")

        logger.info("OCR: No text extracted")
        return ""
    except Exception as e:
        logger.warning(f"OCR error: {e}")
        return ""


def extract_text_using_layoutparser(page_pil, page_cv_bgr, lp_blocks, lang="rus+eng"):
    block_texts = []
    if lp_blocks:
        text_blocks = [b for b in lp_blocks if b['type'] in ('text', 'title', 'list', 'paragraph')]
        if not text_blocks:
            text_blocks = [b for b in lp_blocks if b['type'] not in ('figure', 'image', 'graphic', 'table')]

        text_blocks = sorted(text_blocks, key=lambda b: (b['bbox'][1], b['bbox'][0]))

        for b in text_blocks:
            x1, y1, x2, y2 = b['bbox']
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(page_pil.width, x2)
            y2 = min(page_pil.height, y2)

            if x2 <= x1 or y2 <= y1: continue

            crop = page_pil.crop((x1, y1, x2, y2))
            bw = x2 - x1
            psm = 4 if bw < page_pil.width * 0.4 else 6
            text = ocr_block_with_tesseract(crop, lang=lang, conf_thresh=10, psm=psm)
            text = clean_text_for_docx(text)
            if text:
                block_texts.append(text)

        if block_texts:
            return "\n\n".join(block_texts)

    # Fallback: OCR full page with masking graphics if possible
    figure_rois = detect_graphic_regions_local(page_pil)
    if figure_rois:
        # Mask graphics for better OCR
        masked_pil = page_pil.copy()
        draw = Image.new('RGB', masked_pil.size, (255, 255, 255))
        for (x, y, w, h) in figure_rois:
            masked_pil.paste(draw.crop((x, y, x + w, y + h)), (x, y, x + w, y + h))
        raw = ocr_block_with_tesseract(masked_pil, lang=lang, conf_thresh=8, psm=6)
    else:
        raw = ocr_block_with_tesseract(page_pil, lang=lang, conf_thresh=8, psm=6)
    return clean_text_for_docx(raw)


# ============= БЛОК 12: ВСТАВКА ТАБЛИЦ =============
def insert_table_docx(doc, table_data):
    if not table_data or not any(table_data):
        return

    cleaned_data = []
    for row in table_data:
        if row is None:
            continue
        cleaned_row = []
        for cell in row:
            if cell is None:
                cleaned_row.append("")
            else:
                cleaned_row.append(clean_text_for_docx(str(cell)))
        if any(cleaned_row):
            cleaned_data.append(cleaned_row)

    if not cleaned_data:
        return

    num_cols = max(len(row) for row in cleaned_data)

    try:
        table = doc.add_table(rows=len(cleaned_data), cols=num_cols)
        table.style = 'Table Grid'

        for i, row_data in enumerate(cleaned_data):
            row = table.rows[i]
            for j, cell_text in enumerate(row_data):
                if j < len(row.cells):
                    row.cells[j].text = cell_text

        doc.add_paragraph()
    except Exception as e:
        logger.warning(f"Не удалось вставить таблицу: {e}")


_seen_img_hashes = set()


def insert_image_bytes_to_doc(doc, img_bytes, width_in_inches=5):
    global _seen_img_hashes
    md5 = file_md5_bytes(img_bytes)
    if md5 in _seen_img_hashes:
        return False
    _seen_img_hashes.add(md5)

    bio = io.BytesIO(img_bytes)
    try:
        if hasattr(width_in_inches, 'emu') or getattr(width_in_inches, '__class__', None).__name__ == 'Length':
            doc.add_picture(bio, width=width_in_inches)
            return True
        else:
            w = float(width_in_inches)
            doc.add_picture(bio, width=Inches(w))
            return True
    except Exception:
        return False


# ---- МОДИФИКАЦИЯ: extract_images_fitz -> фильтрация полноразмерных картинок ----------
def extract_images_fitz(pdf_path, page_index, page_wh=None):
    doc = fitz.open(pdf_path)
    out = []
    seen = set()
    try:
        page = doc[page_index]
        image_list = page.get_images(full=True)
        for i, img in enumerate(image_list):
            xref = img[0]
            try:
                base = doc.extract_image(xref)
                img_bytes = base.get("image")
                if not img_bytes: continue
                md5 = file_md5_bytes(img_bytes)
                if md5 in seen: continue
                seen.add(md5)
                ext = base.get("ext", "png")

                # проверка размера изображения: если почти вся страница — пропускаем
                if page_wh and base.get("width") and base.get("height"):
                    iw, ih = int(base.get("width")), int(base.get("height"))
                    pw, ph = page_wh
                    if iw >= pw * SKIP_FULLPAGE_RATIO and ih >= ph * SKIP_FULLPAGE_RATIO:
                        continue

                out.append(img_bytes)
            except Exception as e:
                logger.warning(f"extract_images_fitz skip image {i}: {e}")
    finally:
        doc.close()
    return out


def detect_table_by_lines(gray_cv):
    try:
        thresh = cv2.adaptiveThreshold(gray_cv, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
        horizontal = thresh.copy()
        vertical = thresh.copy()
        cols = horizontal.shape[1]
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, cols // 30), 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, horizontal.shape[0] // 30)))
        horizontal = cv2.erode(horizontal, horizontal_kernel, iterations=1)
        horizontal = cv2.dilate(horizontal, horizontal_kernel, iterations=1)
        vertical = cv2.erode(vertical, vertical_kernel, iterations=1)
        vertical = cv2.dilate(vertical, vertical_kernel, iterations=1)
        grid = cv2.bitwise_and(horizontal, vertical)
        cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        if w * h < MIN_GRAPHIC_AREA:
            return None
        return (x, y, w, h)
    except Exception:
        return None


# ---- НОВАЯ: build_sequential_blocks без lp fallback на graphics only + full text ----
def build_sequential_blocks(page_pil, page_cv_bgr, lp_blocks, figure_rois_xyxy):
    blocks = []
    if lp_blocks:
        for b in lp_blocks:
            lbl = b.get('type', 'text')
            x1, y1, x2, y2 = b['bbox']
            if lbl in ('figure', 'image', 'graphic', 'table'):
                blocks.append({'type': 'graphic', 'bbox': (x1, y1, x2, y2), 'lp': b})
            else:
                blocks.append({'type': 'text', 'bbox': (x1, y1, x2, y2), 'lp': b})
    else:
        # Fallback: add full page as text block + graphics as graphic
        blocks.append({'type': 'text', 'bbox': (0, 0, page_pil.width, page_pil.height), 'lp': None})

    for (gx1, gy1, gx2, gy2) in figure_rois_xyxy:
        blocks.append({'type': 'graphic', 'bbox': (gx1, gy1, gx2, gy2), 'lp': None})

    blocks_sorted = sorted(blocks, key=lambda b: (b['bbox'][1], b['bbox'][0]))
    return blocks_sorted


# ============= БЛОК 14: ГЛАВНАЯ ФУНКЦИЯ ОБРАБОТКИ =============
def process_pdf_unified(pdf_path, output_docx, dpi=DPI_RENDER, min_graphic_area=MIN_GRAPHIC_AREA, expand_px=EXPAND_PX):
    global _seen_img_hashes
    _seen_img_hashes = set()
    tmp = tempfile.mkdtemp(prefix="pdf2doc_unified_")
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(12)

    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages = len(pdf.pages)
            for p_i, page in enumerate(pdf.pages):
                logger.info(f"Page {p_i + 1}/{pages}")

                page_text = page.extract_text()
                page_wh = None
                pil = None
                cv_img = None
                lp_blocks = None
                figure_rois = []

                if page_text and page_text.strip():
                    doc.add_paragraph(f"--- Page {p_i + 1} ---")
                    doc.add_paragraph(clean_text_for_docx(page_text))
                else:
                    imgs = convert_from_path(pdf_path, dpi=dpi, first_page=p_i + 1, last_page=p_i + 1)
                    pil = imgs[0]
                    page_wh = (pil.width, pil.height)
                    cv_img = pil_to_cv(pil)
                    lp_blocks = detect_layout_lp(cv_img)
                    if lp_blocks:
                        for b in lp_blocks:
                            if b['type'] in ('figure', 'image', 'graphic'):
                                x1, y1, x2, y2 = b['bbox']
                                figure_rois.append((x1, y1, x2, y2))

                    if not figure_rois:
                        figure_rois = detect_graphic_regions_local(pil, min_area=min_graphic_area, expand_px=expand_px)

                    blocks_seq = build_sequential_blocks(pil, cv_img, lp_blocks, figure_rois)

                    doc.add_paragraph(f"--- Page {p_i + 1} ---")
                    for b in blocks_seq:
                        x1, y1, x2, y2 = map(int, b['bbox'])
                        x1 = max(0, x1 - expand_px)
                        y1 = max(0, y1 - expand_px)
                        x2 = min(page_wh[0], x2 + expand_px)
                        y2 = min(page_wh[1], y2 + expand_px)
                        if x2 <= x1 or y2 <= y1:
                            continue

                        if b['type'] == 'text':
                            crop = pil.crop((x1, y1, x2, y2))
                            bw = x2 - x1
                            psm = 4 if bw < pil.width * 0.4 else 6
                            text = ocr_block_with_tesseract(crop, lang="rus+eng", conf_thresh=8, psm=psm, expand_px=4)
                            text = clean_text_for_docx(text)
                            if text:
                                doc.add_paragraph(text)
                        else:
                            try:
                                crop = pil.crop((x1, y1, x2, y2))
                                bbuf = io.BytesIO()
                                crop.save(bbuf, format='JPEG', quality=90)
                                img_bytes = bbuf.getvalue()
                                width_calc = (x2 - x1) / page_wh[0] * 5
                                if insert_image_bytes_to_doc(doc, img_bytes, width_in_inches=width_calc):
                                    doc.add_paragraph(f"[Graphic on page {p_i + 1}]")
                            except Exception as e:
                                logger.warning(f"can't insert crop: {e}")

                tables = page.extract_tables()
                for t in tables:
                    insert_table_docx(doc, t)

                if not tables and pil:
                    gray_cv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
                    table_bbox = detect_table_by_lines(gray_cv)
                    if table_bbox:
                        x, y, w_box, h_box = table_bbox
                        crop = pil.crop((x, y, x + w_box, y + h_box))
                        bbuf = io.BytesIO()
                        crop.save(bbuf, format='JPEG', quality=90)
                        img_bytes = bbuf.getvalue()
                        if insert_image_bytes_to_doc(doc, img_bytes, width_in_inches=5):
                            doc.add_paragraph(f"[Detected table on page {p_i + 1}]")

                img_bytes_list = extract_images_fitz(pdf_path, p_i, page_wh=page_wh)
                for img_bytes in img_bytes_list:
                    if insert_image_bytes_to_doc(doc, img_bytes, width_in_inches=5):
                        doc.add_paragraph(f"[Image on page {p_i + 1}]")

                if p_i < pages - 1:
                    doc.add_page_break()

        doc.save(output_docx)
        logger.info(f"Saved %s", output_docx)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============= БЛОК 15: АНАЛИЗ PDF =============
def analyze_pdf_quality(pdf_path):
    print("=" * 60)
    print("АНАЛИЗ PDF")
    print("=" * 60)

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        text_pages = 0
        ocr_pages = 0

        print(f"Всего страниц: {total_pages}")

        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text and len(text.strip()) > 50:
                text_pages += 1
            else:
                ocr_pages += 1

        print(f"Страниц с текстовым слоем: {text_pages}")
        print(f"Страниц требующих OCR: {ocr_pages}")
        print(f"Рекомендуемое время обработки: ~{ocr_pages * 30} секунд")
        print("=" * 60)


# 16. ИСПОЛЬЗОВАНИЕ
if __name__ == "__main__":
    pdf_file = "files/kniga_test-1-7.pdf"
    output_file = "kniga_short_g1.docx"

    print("🚀 Начало обработки...")
    analyze_pdf_quality(pdf_file)
    process_pdf_unified(pdf_file, output_file, dpi=400)
    print("✅ Готово!")
