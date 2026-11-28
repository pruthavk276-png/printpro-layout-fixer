"""
layout_engine.py  -  AI Layout & Readability Fixer for PrintPro
================================================================

What this module does
---------------------
1. analyze_pdf(pdf_path)  -> finds layout / readability problems in a PDF
2. fix_pdf(in, out, mode) -> repairs them and saves a new PDF
     * mode="auto"  : keeps the original look, only repairs problem pages
     * mode="fixed"  : reflows text into a clean standard layout and keeps
                       images / diagrams intact

A tiny scikit-learn decision tree (trained on synthetic data the first time
it is needed) decides whether each text block is a "heading" or "body".

Install the requirements with:
    pip install pymupdf scikit-learn numpy

How unusual pages are handled
-----------------------------
* A page is "blank" only if it has almost no text AND no images, no drawings
  and no annotations. Pages with pictures or diagrams are never removed.
* Scanned pages (a big image covering most of the page, often with an
  invisible OCR text layer) and rotated pages are "protected": they are
  analyzed for blankness only, and never rewritten. In "fixed" mode they are
  copied intact, scaled to fit inside the margins.
* Every page is fixed inside its own try/except. If anything goes wrong on
  one page, that page is copied into the output unchanged instead of
  crashing the whole request.

Known limits (good to mention in your project report):
    * Rewritten text uses the built-in Helvetica font, which only supports
      Latin characters (English, Spanish, French, ...).
    * Reading order is guessed from position (top-to-bottom, left-to-right),
      so complicated multi-column pages may be re-ordered imperfectly.
    * In "fixed" mode, figures are drawn as 150 dpi pictures (so the text
      inside a diagram is no longer selectable) and annotations / links
      are not carried over.
"""

import os

# PyMuPDF can be imported as "pymupdf" (new) or "fitz" (old). Support both.
try:
    import pymupdf as fitz
except ImportError:
    import fitz

import numpy as np
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# Settings (all sizes are in PDF points; 72 pt = 1 inch)
# ---------------------------------------------------------------------------

# Thresholds used when ANALYZING a PDF
TINY_FONT_PT = 9.5          # body text smaller than this is "tiny"
MIN_MARGIN_PT = 36          # text closer than this to a page edge is a problem
BLANK_PAGE_CHARS = 15       # fewer characters than this = "nearly empty text"
SCANNED_PAGE_FRACTION = 0.6  # an image covering this much of a page = scanned page

# Settings for fix_pdf(mode="auto")
AUTO_MIN_BODY_PT = 10.5     # smallest body font allowed after fixing
AUTO_SAFE_MARGIN_PT = 45    # text is kept inside this margin
AUTO_LINE_SPACING = 1.3     # line height = font size * this
AUTO_BLOCK_GAP_PT = 4       # small gap used when pushing blocks apart
PARAGRAPH_GAP_PT = 8        # space after a paragraph

# Settings for fix_pdf(mode="fixed")
FIXED_MARGIN_PT = 54
FIXED_BODY_PT = 11
FIXED_HEADING_PT = 15
FIXED_LINE_SPACING = 1.4        # body line height multiplier
FIXED_HEADING_SPACING = 1.25    # heading line height multiplier
HEADING_SPACE_BEFORE_PT = 10    # space above a heading
HEADING_SPACE_AFTER_PT = 6      # space below a heading
FIGURE_GAP_PT = 8               # space above and below a figure
FIGURE_DPI = 150                # resolution used to copy figures

# Figure detection (fixed mode)
FIGURE_MIN_DRAWING_PT = 40       # drawings smaller than this are just lines/rules
FIGURE_MAX_PAGE_FRACTION = 0.85  # a "figure" bigger than this is treated as the whole page
TEXT_IN_FIGURE_FRACTION = 0.5    # text this much inside a figure belongs to the figure
MAX_DRAWINGS_TO_GROUP = 1500     # pages with more vector paths are kept intact
MAX_FIGURES_PER_PAGE = 30        # pages with more figures are kept intact

# Page sizes (width, height) in points
A4_SIZE = (595.28, 841.89)
LETTER_SIZE = (612.0, 792.0)

# Built-in PDF fonts: "helv" = Helvetica, "hebo" = Helvetica-Bold
BODY_FONT = "helv"
BOLD_FONT = "hebo"


# ---------------------------------------------------------------------------
# Part 1: the heading / body classifier (scikit-learn)
# ---------------------------------------------------------------------------

_CLASSIFIER = None  # built once, then reused


def _get_classifier():
    """Train (once) and return a small decision tree: 1 = heading, 0 = body.

    Features per text block:
        [font size in pt, block width / page width, block top / page height]
    The training data is synthetic: random numbers that follow what headings
    and body text usually look like (headings are bigger and narrower).
    """
    global _CLASSIFIER
    if _CLASSIFIER is not None:
        return _CLASSIFIER

    rng = np.random.RandomState(42)  # fixed seed -> same result every run
    n = 400

    headings = np.column_stack([
        rng.uniform(13, 30, n),      # large font
        rng.uniform(0.05, 0.75, n),  # not full width
        rng.uniform(0.0, 0.95, n),   # anywhere on the page
    ])
    body = np.column_stack([
        rng.uniform(5, 13.5, n),     # normal or small font
        rng.uniform(0.25, 0.98, n),  # usually wide
        rng.uniform(0.0, 1.0, n),    # anywhere on the page
    ])

    features = np.vstack([headings, body])
    labels = np.array([1] * n + [0] * n)

    model = DecisionTreeClassifier(max_depth=4, random_state=0)
    model.fit(features, labels)
    _CLASSIFIER = model
    return _CLASSIFIER


# ---------------------------------------------------------------------------
# Part 2: small geometry helpers
# ---------------------------------------------------------------------------

def _clip_to(rect, bounds):
    """Intersection of two rectangles, or None if they do not overlap."""
    x0 = max(rect.x0, bounds.x0)
    y0 = max(rect.y0, bounds.y0)
    x1 = min(rect.x1, bounds.x1)
    y1 = min(rect.y1, bounds.y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return fitz.Rect(x0, y0, x1, y1)


def _overlap_fraction(inner, outer):
    """How much of `inner` (0..1) lies inside `outer`."""
    part = _clip_to(inner, outer)
    if part is None:
        return 0.0
    inner_area = max((inner.x1 - inner.x0) * (inner.y1 - inner.y0), 0.01)
    return ((part.x1 - part.x0) * (part.y1 - part.y0)) / inner_area


def _merge_rects(rects, gap):
    """Merge rectangles that overlap or are closer than `gap` points."""
    pending = [fitz.Rect(r) for r in rects]
    merged = []
    while pending:
        current = pending.pop()
        changed = True
        while changed:
            changed = False
            for other in pending[:]:
                touching = (
                    current.x0 - gap <= other.x1 and current.x1 + gap >= other.x0 and
                    current.y0 - gap <= other.y1 and current.y1 + gap >= other.y0
                )
                if touching:
                    current = fitz.Rect(
                        min(current.x0, other.x0), min(current.y0, other.y0),
                        max(current.x1, other.x1), max(current.y1, other.y1),
                    )
                    pending.remove(other)
                    changed = True
        merged.append(current)
    return merged


def _edge_distance(rect, page_width, page_height):
    """Distance from a rectangle to the closest page edge (negative = off page)."""
    return min(rect.x0, rect.y0, page_width - rect.x1, page_height - rect.y1)


# ---------------------------------------------------------------------------
# Part 3: reading a PDF page (text blocks and graphics)
# ---------------------------------------------------------------------------

def _int_to_rgb(color_int):
    """Convert PyMuPDF's integer colour (0xRRGGBB) to an (r, g, b) tuple of 0-1."""
    return (
        ((color_int >> 16) & 255) / 255.0,
        ((color_int >> 8) & 255) / 255.0,
        (color_int & 255) / 255.0,
    )


def _extract_blocks(page):
    """Return a list of text blocks on a page.

    Each block is a dict with:
        text, bbox (fitz.Rect), size (average font size), bold (bool),
        color (r, g, b), n_chars, is_heading
    """
    blocks = []
    for raw in page.get_text("dict")["blocks"]:
        if raw.get("type") != 0:      # 0 = text block, 1 = image block
            continue

        line_texts = []
        size_total = 0.0              # sum of (font size * characters)
        char_total = 0
        bold_chars = 0
        color = 0
        color_found = False

        for line in raw.get("lines", []):
            pieces = []
            for span in line.get("spans", []):
                if span.get("size", 0) < 1:
                    continue          # ignore zero-size (invisible) text
                text = span.get("text", "")
                pieces.append(text)
                n = len(text.strip())
                if n == 0:
                    continue
                size_total += span["size"] * n
                char_total += n
                is_bold = bool(span.get("flags", 0) & 16) or \
                    "bold" in span.get("font", "").lower()
                if is_bold:
                    bold_chars += n
                if not color_found:
                    color = span.get("color", 0)
                    color_found = True
            line_text = "".join(pieces).strip()
            if line_text:
                line_texts.append(line_text)

        if char_total == 0:
            continue                  # skip blocks that only hold spaces

        blocks.append({
            # Lines of one block are joined with spaces so we can re-wrap them.
            "text": " ".join(line_texts),
            "bbox": fitz.Rect(raw["bbox"]),
            "size": size_total / char_total,
            "bold": bold_chars > char_total / 2,
            "color": _int_to_rgb(color),
            "n_chars": char_total,
            "is_heading": False,      # filled in by _classify_blocks
        })
    return blocks


def _classify_blocks(blocks, page_width, page_height):
    """Label every block as heading or body using the scikit-learn model."""
    if not blocks:
        return
    features = np.array([
        [b["size"], b["bbox"].width / page_width, b["bbox"].y0 / page_height]
        for b in blocks
    ])
    predictions = _get_classifier().predict(features)
    for block, label in zip(blocks, predictions):
        # Safety rule: a long paragraph is never a heading.
        block["is_heading"] = bool(label == 1) and block["n_chars"] <= 150


def _reading_order(block):
    """Sort key for blocks: top-to-bottom, then left-to-right."""
    return (round(block["bbox"].y0), block["bbox"].x0)


def _page_graphics(page):
    """Find the pictures, vector drawings and annotations on a page.

    Returns a dict:
        image_rects        - visible rectangles of the images on the page
        has_images         - True if the page shows any image at all
        has_drawings       - True if the page contains any vector drawing
        drawing_rects      - bounding boxes of the drawings (capped)
        too_many_drawings  - True if the page has a huge number of drawings
        has_annots         - True if the page has annotations (stamps, notes...)
    """
    page_rect = page.rect
    result = {
        "image_rects": [],
        "has_images": False,
        "has_drawings": False,
        "drawing_rects": [],
        "too_many_drawings": False,
        "has_annots": False,
    }

    # Images that are actually shown on the page.
    try:
        for item in page.get_image_info():
            result["has_images"] = True
            rect = _clip_to(fitz.Rect(item["bbox"]), page_rect)
            if rect is not None and rect.x1 - rect.x0 >= 4 and rect.y1 - rect.y0 >= 4:
                result["image_rects"].append(rect)
    except Exception:
        try:
            result["has_images"] = len(page.get_images()) > 0
        except Exception:
            pass

    # Vector drawings (lines, shapes, charts, diagrams).
    try:
        drawings = page.get_drawings()
        result["has_drawings"] = len(drawings) > 0
        result["too_many_drawings"] = len(drawings) > MAX_DRAWINGS_TO_GROUP
        for drawing in drawings[:MAX_DRAWINGS_TO_GROUP]:
            rect = drawing.get("rect")
            if rect is not None:
                result["drawing_rects"].append(fitz.Rect(rect))
    except Exception:
        pass

    # Annotations (stamps, notes, form fields). Hyperlinks do not count.
    try:
        result["has_annots"] = page.first_annot is not None
    except Exception:
        pass

    return result


# ---------------------------------------------------------------------------
# Part 4: scanning a whole PDF (shared by analyze_pdf and fix_pdf)
# ---------------------------------------------------------------------------

def _scan_pdf(pdf_path):
    """Read every page, detect problems and compute the readability score.

    Returns a dict with: n_pages, pages (per-page details), issues, score.
    """
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(pdf_path)
    pages = []
    issues = []

    # Counters used for the readability score
    body_chars = 0
    tiny_chars = 0
    total_blocks = 0
    clipped_blocks = 0
    blank_pages = 0

    try:
        if doc.needs_pass:
            raise ValueError("This PDF is password protected.")

        n_pages = len(doc)
        for index in range(n_pages):
            page = doc[index]
            width, height = page.rect.width, page.rect.height
            page_area = max(width * height, 1.0)

            # Text (any failure here just means "no readable text").
            try:
                blocks = _extract_blocks(page)
                _classify_blocks(blocks, width, height)
                char_count = len("".join(page.get_text().split()))
            except Exception:
                blocks = []
                char_count = 0

            graphics = _page_graphics(page)

            # Truly blank = almost no text AND nothing else on the page.
            is_blank = (
                char_count < BLANK_PAGE_CHARS
                and not graphics["has_images"]
                and not graphics["has_drawings"]
                and not graphics["has_annots"]
            )

            # Scanned page = one image covers most of the page.
            scanned = any(
                (r.x1 - r.x0) * (r.y1 - r.y0) >= SCANNED_PAGE_FRACTION * page_area
                for r in graphics["image_rects"]
            )
            rotated = page.rotation != 0

            info = {
                "index": index,
                "size": (width, height),
                "blocks": blocks,
                "words": sum(len(b["text"].split()) for b in blocks),
                "blank": is_blank,
                "scanned": scanned,
                "rotated": rotated,
                # Protected pages are never rewritten (scans carry an invisible
                # OCR text layer, rotated pages use different coordinates).
                "protected": scanned or rotated,
                "image_rects": graphics["image_rects"],
                "drawing_rects": graphics["drawing_rects"],
                "too_many_drawings": graphics["too_many_drawings"],
                "tiny_blocks": 0,
                "clipped_blocks": 0,   # closer than 36 pt to an edge
                "unsafe_blocks": 0,    # closer than 45 pt (used by auto mode)
            }
            pages.append(info)

            if is_blank:
                blank_pages += 1
                issues.append(
                    f"Page {index + 1}: blank or nearly empty "
                    f"({char_count} characters of text, no images or drawings)."
                )
                continue
            if info["protected"]:
                continue  # text checks make no sense for scans / rotated pages

            # --- tiny body text ---
            tiny = [b for b in blocks
                    if not b["is_heading"] and b["size"] < TINY_FONT_PT]
            info["tiny_blocks"] = len(tiny)
            body_chars += sum(b["n_chars"] for b in blocks if not b["is_heading"])
            tiny_chars += sum(b["n_chars"] for b in tiny)
            if tiny:
                smallest = min(b["size"] for b in tiny)
                issues.append(
                    f"Page {index + 1}: {len(tiny)} body text block(s) use tiny "
                    f"font (smallest {smallest:.1f} pt, minimum is {TINY_FONT_PT} pt)."
                )

            # --- margins ---
            distances = [_edge_distance(b["bbox"], width, height) for b in blocks]
            clipped = [d for d in distances if d < MIN_MARGIN_PT]
            info["clipped_blocks"] = len(clipped)
            info["unsafe_blocks"] = len([d for d in distances if d < AUTO_SAFE_MARGIN_PT])
            total_blocks += len(blocks)
            clipped_blocks += len(clipped)
            if clipped:
                issues.append(
                    f"Page {index + 1}: {len(clipped)} text block(s) are too close "
                    f"to the page edge (closest is {min(clipped):.1f} pt, "
                    f"minimum is {MIN_MARGIN_PT} pt)."
                )
    finally:
        doc.close()

    # Readability score: start at 100 and subtract penalties (each 0..1 ratio).
    tiny_ratio = tiny_chars / body_chars if body_chars else 0.0
    clipped_ratio = clipped_blocks / total_blocks if total_blocks else 0.0
    blank_ratio = blank_pages / n_pages if n_pages else 0.0
    score = 100 - 40 * tiny_ratio - 30 * clipped_ratio - 30 * blank_ratio
    score = round(max(0.0, min(100.0, score)), 1)

    return {"n_pages": n_pages, "pages": pages, "issues": issues, "score": score}


def analyze_pdf(pdf_path: str) -> dict:
    """Analyze a PDF and report layout / readability problems.

    Returns:
        {
          "original_pages": int,
          "readability_score_before": float (0-100),
          "issues_found": [str, ...]
        }
    """
    scan = _scan_pdf(pdf_path)
    return {
        "original_pages": scan["n_pages"],
        "readability_score_before": scan["score"],
        "issues_found": scan["issues"],
    }


# ---------------------------------------------------------------------------
# Part 5: text drawing helpers
# ---------------------------------------------------------------------------

def _text_width(text, fontname, fontsize):
    """Width of a string in points when drawn with a built-in font."""
    return fitz.get_text_length(text, fontname=fontname, fontsize=fontsize)


def _wrap_text(text, fontname, fontsize, max_width):
    """Split text into lines that fit inside max_width. Words are never changed
    (a single word wider than the line is the only thing that gets cut)."""
    lines = []
    current = ""
    for word in text.split():
        candidate = word if not current else current + " " + word
        if _text_width(candidate, fontname, fontsize) <= max_width:
            current = candidate
            continue

        if current:                       # finish the current line first
            lines.append(current)
            current = ""

        # Extremely long word (for example a URL): break it by characters.
        while _text_width(word, fontname, fontsize) > max_width and len(word) > 1:
            cut = len(word)
            while cut > 1 and _text_width(word[:cut], fontname, fontsize) > max_width:
                cut -= 1
            lines.append(word[:cut])
            word = word[cut:]
        current = word

    if current:
        lines.append(current)
    return lines


def _add_redaction(page, rect):
    """Mark a rectangle for text removal, without painting a white box over it
    (so backgrounds and pictures behind the text survive)."""
    try:
        page.add_redact_annot(rect, fill=False)
    except Exception:
        page.add_redact_annot(rect, fill=(1, 1, 1))  # older PyMuPDF: white box


def _apply_redactions_keep_graphics(page):
    """Erase the text marked for redaction but keep images and line art."""
    try:
        page.apply_redactions(
            images=fitz.PDF_REDACT_IMAGE_NONE,
            graphics=fitz.PDF_REDACT_LINE_ART_NONE,
        )
    except (TypeError, AttributeError):
        # Older PyMuPDF versions do not know the "graphics" option.
        page.apply_redactions()


# ---------------------------------------------------------------------------
# Part 6: mode="auto"  (repair problem pages, keep everything else)
# ---------------------------------------------------------------------------

def _first_free_y(y, x0, x1, height, blockers, gap):
    """Move y downward until a block (x0..x1, height) overlaps nothing in `blockers`."""
    moved = True
    while moved:
        moved = False
        for rect in blockers:
            overlaps_sideways = x0 < rect.x1 and x1 > rect.x0
            overlaps_vertically = y < rect.y1 and y + height > rect.y0
            if overlaps_sideways and overlaps_vertically:
                y = rect.y1 + gap
                moved = True
    return y


def _reflow_page_auto(doc, blocks, image_rects, counters):
    """Rewrite the text of page 0 of `doc` (a one-page scratch document).

    Fixes: tiny body text is enlarged, text stays inside the safe margins,
    and blocks are pushed down if the bigger text would overlap other text
    or a picture. If everything no longer fits, continuation pages are added.
    Images and drawings are never touched.
    """
    page = doc[0]
    page_w, page_h = page.rect.width, page.rect.height
    left = AUTO_SAFE_MARGIN_PT
    right = page_w - AUTO_SAFE_MARGIN_PT
    top = AUTO_SAFE_MARGIN_PT
    bottom = page_h - AUTO_SAFE_MARGIN_PT
    usable_width = right - left

    # Step 1: erase the old text (images and drawings stay).
    for block in blocks:
        _add_redaction(page, block["bbox"])
    _apply_redactions_keep_graphics(page)

    # Step 2: write every block again, in reading order.
    target = page                  # page we are currently drawing on
    insert_at = 1                  # where the next continuation page goes
    placed = []                    # rectangles already drawn on `target`
    picture_rects = list(image_rects)  # text should not be pushed onto pictures
    flowing = False                # True once a continuation page was started
    cursor_y = top                 # next free y while "flowing"

    for block in sorted(blocks, key=_reading_order):
        original = block["bbox"]
        size = block["size"]
        if not block["is_heading"] and size < AUTO_MIN_BODY_PT:
            size = AUTO_MIN_BODY_PT
            counters["enlarged"] += 1
        font = BOLD_FONT if (block["is_heading"] or block["bold"]) else BODY_FONT
        line_h = size * AUTO_LINE_SPACING

        # Horizontal position: stay inside the safe margins.
        width = min(usable_width, max(original.width, 120))
        x0 = min(max(original.x0, left), right - width)
        if _edge_distance(original, page_w, page_h) < AUTO_SAFE_MARGIN_PT:
            counters["margin"] += 1

        lines = _wrap_text(block["text"], font, size, width)
        height = len(lines) * line_h

        # Vertical position.
        wanted_y = max(original.y0, top)
        if flowing:
            y = max(top, cursor_y)
        elif original.y1 >= bottom - 1:
            # Footer-like text that sat in the bottom margin: pull it up.
            y = max(top, min(wanted_y, bottom - height))
        else:
            # Text that originally overlapped a picture (a caption on a photo)
            # may stay there; other pictures are obstacles.
            blockers = placed + [r for r in picture_rects if not r.intersects(original)]
            y = _first_free_y(wanted_y, x0, x0 + width, height, blockers, AUTO_BLOCK_GAP_PT)
            if y > wanted_y + 0.5:
                counters["pushed"] += 1

        start_y = y
        for line in lines:
            # Out of room? Continue on a fresh page right after this one.
            if y + line_h > bottom and y > top + 1:
                target = doc.new_page(pno=insert_at, width=page_w, height=page_h)
                insert_at += 1
                counters["added"] += 1
                placed = []
                picture_rects = []
                flowing = True
                y = top
                start_y = top
            target.insert_text(
                (x0, y + size), line,
                fontname=font, fontsize=size, color=block["color"],
            )
            y += line_h

        placed.append(fitz.Rect(x0, start_y, x0 + width, y))
        cursor_y = y + PARAGRAPH_GAP_PT


def _fix_auto(input_path, scan):
    """Auto mode: skip truly blank pages and repair only pages with problems.

    Every page is handled on its own. Pages without problems are copied
    unchanged; if repairing a page fails, the original page is copied instead.
    Returns (new_document, fixes, expected_word_count).
    """
    pages = scan["pages"]
    fixes = []
    skipped = []
    failed = []
    untouched = 0
    reflowed = 0
    expected_words = 0
    counters = {"enlarged": 0, "margin": 0, "pushed": 0, "added": 0}

    src = fitz.open(input_path)
    out = fitz.open()
    try:
        for info in pages:
            number = info["index"]
            if info["blank"]:
                skipped.append(number + 1)
                continue
            expected_words += info["words"]

            needs_fix = (not info["protected"]) and \
                (info["tiny_blocks"] > 0 or info["unsafe_blocks"] > 0)
            if not needs_fix:
                out.insert_pdf(src, from_page=number, to_page=number)
                untouched += 1
                continue

            # Work on a scratch copy so a failure cannot damage the output.
            scratch = fitz.open()
            try:
                scratch.insert_pdf(src, from_page=number, to_page=number)
                local = {"enlarged": 0, "margin": 0, "pushed": 0, "added": 0}
                _reflow_page_auto(scratch, info["blocks"], info["image_rects"], local)
                out.insert_pdf(scratch)
                for key in counters:
                    counters[key] += local[key]
                reflowed += 1
            except Exception:
                out.insert_pdf(src, from_page=number, to_page=number)
                failed.append(number + 1)
            finally:
                scratch.close()

        if len(out) == 0:
            out.insert_pdf(src, from_page=0, to_page=0)  # a PDF needs one page
            fixes.append("All pages looked blank, so the first page was kept "
                         "to avoid an empty PDF.")
        elif skipped:
            fixes.append(
                f"Skipped {len(skipped)} truly blank page(s) "
                f"(original page number(s): {', '.join(map(str, skipped))})."
            )
    finally:
        src.close()

    if counters["enlarged"]:
        fixes.append(f"Raised {counters['enlarged']} tiny body text block(s) "
                     f"to at least {AUTO_MIN_BODY_PT} pt.")
    if counters["margin"]:
        fixes.append(f"Moved {counters['margin']} text block(s) inside the "
                     f"{AUTO_SAFE_MARGIN_PT} pt safe margins.")
    if counters["pushed"]:
        fixes.append(f"Shifted {counters['pushed']} text block(s) down so the "
                     f"larger text does not overlap other content.")
    if counters["added"]:
        fixes.append(f"Added {counters['added']} continuation page(s) because the "
                     f"larger text no longer fit on its original page.")
    if reflowed:
        fixes.append(f"Repaired {reflowed} page(s) with problems; images and "
                     f"drawings on them were left in place.")
    fixes.append(f"Left {untouched} page(s) exactly as they were.")
    if failed:
        fixes.append(
            f"Could not repair page(s) {', '.join(map(str, failed))} cleanly, "
            f"so they were kept unchanged."
        )
    return out, fixes, expected_words


# ---------------------------------------------------------------------------
# Part 7: mode="fixed"  (clean standard layout, figures kept intact)
# ---------------------------------------------------------------------------

def _pick_page_size(first_page_size):
    """Choose A4 or Letter, whichever is closer to the original first page."""
    width, height = sorted(first_page_size)  # ignore orientation
    a4_distance = abs(width - A4_SIZE[0]) + abs(height - A4_SIZE[1])
    letter_distance = abs(width - LETTER_SIZE[0]) + abs(height - LETTER_SIZE[1])
    if a4_distance <= letter_distance:
        return A4_SIZE, "A4"
    return LETTER_SIZE, "Letter"


def _find_figures(info):
    """Find the pictures and diagrams on a page.

    Returns a list of rectangles (may be empty), or None when the page is
    basically one big figure and should be kept intact as a whole.
    """
    width, height = info["size"]
    page_area = width * height
    if info["too_many_drawings"]:
        return None

    # Group nearby vector drawings into diagrams; ignore small rules and lines.
    diagrams = []
    for rect in _merge_rects(info["drawing_rects"], gap=4):
        rect_w, rect_h = rect.x1 - rect.x0, rect.y1 - rect.y0
        if rect_w < FIGURE_MIN_DRAWING_PT or rect_h < FIGURE_MIN_DRAWING_PT:
            continue
        if rect_w * rect_h >= FIGURE_MAX_PAGE_FRACTION * page_area:
            continue  # page frame or background, not a diagram
        diagrams.append(rect)

    # Merge diagrams and images that touch each other into single figures.
    figures = _merge_rects(list(info["image_rects"]) + diagrams, gap=4)
    page_rect = fitz.Rect(0, 0, width, height)
    result = []
    for rect in figures:
        clipped = _clip_to(rect, page_rect)
        if clipped is None:
            continue
        if (clipped.x1 - clipped.x0) * (clipped.y1 - clipped.y0) >= \
                FIGURE_MAX_PAGE_FRACTION * page_area:
            return None
        result.append(clipped)

    if len(result) > MAX_FIGURES_PER_PAGE:
        return None
    return result


class _FixedPlan:
    """Plans (and later draws) the clean fixed layout.

    Planning only records "operations" in a list, so if something fails while
    planning one source page we can simply undo that page (snapshot/restore).
    render() then draws everything into a new PDF.
    """

    def __init__(self, page_size):
        self.page_w, self.page_h = page_size
        self.left = FIXED_MARGIN_PT
        self.usable_w = self.page_w - 2 * FIXED_MARGIN_PT
        self.usable_h = self.page_h - 2 * FIXED_MARGIN_PT
        self.bottom = self.page_h - FIXED_MARGIN_PT
        self.ops = []          # drawing operations (tuples)
        self.page_count = 1    # number of output pages planned so far
        self.y = FIXED_MARGIN_PT

    # --- undo support ---
    def snapshot(self):
        return (len(self.ops), self.page_count, self.y)

    def restore(self, snapshot):
        del self.ops[snapshot[0]:]
        self.page_count = snapshot[1]
        self.y = snapshot[2]

    # --- helpers ---
    def _at_top(self):
        return self.y <= FIXED_MARGIN_PT + 0.01

    def _new_page(self):
        self.page_count += 1
        self.y = FIXED_MARGIN_PT

    # --- planning ---
    def add_text(self, text, is_heading):
        """Plan one heading or one paragraph."""
        if is_heading:
            font, size = BOLD_FONT, FIXED_HEADING_PT
            line_h = size * FIXED_HEADING_SPACING
            space_before, space_after = HEADING_SPACE_BEFORE_PT, HEADING_SPACE_AFTER_PT
        else:
            font, size = BODY_FONT, FIXED_BODY_PT
            line_h = size * FIXED_LINE_SPACING
            space_before, space_after = 0, PARAGRAPH_GAP_PT

        lines = _wrap_text(text, font, size, self.usable_w)

        if not self._at_top():
            self.y += space_before

        # Never leave a heading alone at the bottom of a page.
        if is_heading:
            needed = len(lines) * line_h + 2 * FIXED_BODY_PT * FIXED_LINE_SPACING
            if self.y + needed > self.bottom and not self._at_top():
                self._new_page()

        for line in lines:
            if self.y + line_h > self.bottom and not self._at_top():
                self._new_page()
            self.ops.append(
                ("text", self.page_count - 1, self.left, self.y + size, line, font, size)
            )
            self.y += line_h

        self.y += space_after

    def add_region(self, src_pno, clip):
        """Plan a figure (a rectangle of a source page), scaled down to fit."""
        clip_w, clip_h = clip.x1 - clip.x0, clip.y1 - clip.y0
        scale = min(1.0, self.usable_w / clip_w, self.usable_h / clip_h)
        w, h = clip_w * scale, clip_h * scale

        if not self._at_top():
            self.y += FIGURE_GAP_PT
        if self.y + h > self.bottom and not self._at_top():
            self._new_page()

        x = self.left + (self.usable_w - w) / 2
        rect = fitz.Rect(x, self.y, x + w, self.y + h)
        self.ops.append(("region", self.page_count - 1, rect, src_pno, fitz.Rect(clip)))
        self.y += h + FIGURE_GAP_PT

    def add_source_page(self, src_pno, src_w, src_h):
        """Plan a whole source page, copied intact and scaled to fit the margins."""
        if not self._at_top():
            self._new_page()
        scale = min(1.0, self.usable_w / src_w, self.usable_h / src_h)
        w, h = src_w * scale, src_h * scale
        x = self.left + (self.usable_w - w) / 2
        rect = fitz.Rect(x, FIXED_MARGIN_PT, x + w, FIXED_MARGIN_PT + h)
        self.ops.append(("page", self.page_count - 1, rect, src_pno))
        self.y = self.bottom + 1  # this page is full: next content starts a new page

    # --- drawing ---
    @staticmethod
    def _draw_region(page, src_doc, src_pno, rect, clip):
        """Copy a figure as a picture; fall back to a vector copy if that fails."""
        try:
            pixmap = src_doc[src_pno].get_pixmap(clip=clip, dpi=FIGURE_DPI)
            page.insert_image(rect, pixmap=pixmap)
        except Exception:
            page.show_pdf_page(rect, src_doc, src_pno, clip=clip)

    def render(self, out_doc, src_doc):
        """Draw all planned operations into out_doc. Returns a list of warnings."""
        warnings = []
        pages = [
            out_doc.new_page(width=self.page_w, height=self.page_h)
            for _ in range(self.page_count)
        ]
        for op in self.ops:
            kind = op[0]
            try:
                page = pages[op[1]]
                if kind == "text":
                    _, _, x, y, line, font, size = op
                    page.insert_text((x, y), line, fontname=font,
                                     fontsize=size, color=(0, 0, 0))
                elif kind == "region":
                    _, _, rect, src_pno, clip = op
                    self._draw_region(page, src_doc, src_pno, rect, clip)
                elif kind == "page":
                    _, _, rect, src_pno = op
                    page.show_pdf_page(rect, src_doc, src_pno, keep_proportion=True)
            except Exception as error:
                warnings.append(f"A {kind} element could not be drawn ({error}).")
        return warnings


def _plan_page_fixed(plan, info):
    """Plan one source page. Returns a dict of what was planned."""
    number = info["index"]
    width, height = info["size"]
    blocks = info["blocks"]
    result = {"headings": 0, "paragraphs": 0, "figures": 0, "intact": False, "words": 0}

    # Scans, rotated pages and pages without text are copied intact.
    figures = None
    if not info["protected"] and blocks:
        figures = _find_figures(info)
    if figures is None:
        plan.add_source_page(number, width, height)
        result["intact"] = True
        result["words"] = info["words"]
        return result

    # Text inside a figure (diagram labels) stays part of the figure.
    elements = []
    for block in blocks:
        inside = any(
            _overlap_fraction(block["bbox"], fig) >= TEXT_IN_FIGURE_FRACTION
            for fig in figures
        )
        if not inside:
            elements.append((block["bbox"], block))
    for figure in figures:
        elements.append((figure, None))

    elements.sort(key=lambda item: (round(item[0].y0), item[0].x0))
    for rect, block in elements:
        if block is None:
            plan.add_region(number, rect)
            result["figures"] += 1
        else:
            plan.add_text(block["text"], block["is_heading"])
            result["words"] += len(block["text"].split())
            if block["is_heading"]:
                result["headings"] += 1
            else:
                result["paragraphs"] += 1
    return result


def _fix_fixed(input_path, scan):
    """Fixed mode: reflow text into a clean layout and keep figures intact.

    Returns (new_document, fixes, expected_word_count).
    """
    pages = scan["pages"]
    page_size, size_name = _pick_page_size(pages[0]["size"])
    plan = _FixedPlan(page_size)

    totals = {"headings": 0, "paragraphs": 0, "figures": 0, "words": 0}
    reflowed_pages = 0
    intact_pages = 0
    skipped_blank = 0
    fallback_pages = []

    for info in pages:
        if info["blank"]:
            skipped_blank += 1
            continue

        snapshot = plan.snapshot()
        try:
            result = _plan_page_fixed(plan, info)
        except Exception:
            # Undo whatever was planned for this page and keep it intact.
            plan.restore(snapshot)
            plan.add_source_page(info["index"], info["size"][0], info["size"][1])
            result = {"headings": 0, "paragraphs": 0, "figures": 0,
                      "intact": True, "words": info["words"]}
            fallback_pages.append(info["index"] + 1)

        for key in totals:
            totals[key] += result[key]
        if result["intact"]:
            intact_pages += 1
        else:
            reflowed_pages += 1

    src = fitz.open(input_path)
    out = fitz.open()
    try:
        warnings = plan.render(out, src)
    finally:
        src.close()

    fixes = [
        f"Reflowed text into a clean {size_name} layout with "
        f"{FIXED_MARGIN_PT} pt margins on every side.",
        f"Set body text to {FIXED_BODY_PT} pt and headings to bold "
        f"{FIXED_HEADING_PT} pt with consistent line and paragraph spacing.",
        f"Placed {totals['headings']} heading(s) and {totals['paragraphs']} "
        f"paragraph(s) from {reflowed_pages} page(s).",
    ]
    if totals["figures"]:
        fixes.append(f"Kept {totals['figures']} image/diagram figure(s) intact "
                     f"and scaled them to fit the margins.")
    if intact_pages:
        fixes.append(f"Kept {intact_pages} page(s) intact (scanned, rotated or "
                     f"mostly graphics) and scaled them to fit the margins.")
    if skipped_blank:
        fixes.append(f"Skipped {skipped_blank} truly blank page(s).")
    if fallback_pages:
        fixes.append(
            f"Could not reflow page(s) {', '.join(map(str, fallback_pages))} "
            f"cleanly, so they were kept intact."
        )
    for warning in warnings[:5]:
        fixes.append("Warning: " + warning)
    return out, fixes, totals["words"]


# ---------------------------------------------------------------------------
# Part 8: the public fix function
# ---------------------------------------------------------------------------

def fix_pdf(input_path: str, output_path: str, mode: str = "auto") -> dict:
    """Fix layout/readability problems and save the result to output_path.

    mode="auto"  : enlarge tiny body text (>= 10.5 pt), keep text inside 45 pt
                   margins, skip truly blank pages; pages without problems are
                   copied untouched.
    mode="fixed" : reflow text into a standard A4/Letter layout (54 pt margins,
                   11 pt body, bold 15 pt headings) and keep images/diagrams.

    Returns:
        {
          "updated_pages": int,
          "readability_score_after": float (0-100),
          "fixes_applied": [str, ...]
        }
    """
    mode = str(mode).strip().lower()
    if mode not in ("auto", "fixed"):
        raise ValueError('mode must be "auto" or "fixed"')

    scan = _scan_pdf(input_path)

    if mode == "auto":
        doc, fixes, expected_words = _fix_auto(input_path, scan)
    else:
        doc, fixes, expected_words = _fix_fixed(input_path, scan)

    # Save through memory so input_path and output_path may even be the same file.
    try:
        updated_pages = len(doc)
        pdf_bytes = doc.tobytes(garbage=3, deflate=True)
    finally:
        doc.close()

    folder = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(folder, exist_ok=True)
    with open(output_path, "wb") as file:
        file.write(pdf_bytes)

    # Check that the user's words are still there and score the new file.
    try:
        out_doc = fitz.open(output_path)
        try:
            actual_words = sum(len(p.get_text().split()) for p in out_doc)
        finally:
            out_doc.close()
        if expected_words > 0:
            if actual_words >= expected_words:
                fixes.append(f"Verified: all {expected_words} words were preserved.")
            else:
                fixes.append(
                    f"Warning: word count changed from {expected_words} to "
                    f"{actual_words} (this can happen with non-Latin characters)."
                )
        score_after = _scan_pdf(output_path)["score"]
    except Exception:
        score_after = scan["score"]
        fixes.append("Warning: the new PDF could not be re-checked, so the "
                     "score shown is the original score.")

    return {
        "updated_pages": updated_pages,
        "readability_score_after": score_after,
        "fixes_applied": fixes,
    }


# ---------------------------------------------------------------------------
# Part 9: demo / self-test  (run with:  python layout_engine.py)
# ---------------------------------------------------------------------------

def _create_messy_sample(path):
    """Build a deliberately bad PDF: tiny fonts, text near the edges, a blank
    page, a picture + diagram page, and a page with only a drawing."""
    paragraph_a = (
        "This report summarises the safety checks carried out in the chemistry "
        "laboratory during the autumn term. Every fume cupboard was tested, all "
        "emergency showers were flushed, and the staff completed their refresher "
        "training. No serious incidents were recorded this term."
    )
    paragraph_b = (
        "Several pieces of older equipment need to be replaced before the spring "
        "term begins. The department has requested funding for new goggles, "
        "replacement gloves and two additional fire blankets for the main room."
    )
    paragraph_c = (
        "Next steps include a full audit of chemical storage, a review of the "
        "emergency evacuation plan and a short practice drill for all students."
    )
    caption = (
        "Figure 1: the sample is processed by the checker and then written to "
        "the report. The picture above is a placeholder photo."
    )

    doc = fitz.open()

    # Page 1: heading too close to the corner, tiny text running to the edges.
    page = doc.new_page(width=612, height=792)
    page.insert_text((20, 30), "Annual Lab Safety Report", fontname="hebo", fontsize=18)
    page.insert_textbox(fitz.Rect(14, 55, 598, 200), paragraph_a, fontname="helv", fontsize=7)
    page.insert_text((20, 230), "1. Equipment Checks", fontname="hebo", fontsize=14)
    page.insert_textbox(fitz.Rect(14, 255, 598, 380), paragraph_b, fontname="helv", fontsize=7.5)

    # Page 2: completely blank (this one SHOULD be removed).
    doc.new_page(width=612, height=792)

    # Page 3: another heading and tiny text that touches the right edge.
    page = doc.new_page(width=612, height=792)
    page.insert_text((22, 28), "2. Next Steps", fontname="hebo", fontsize=16)
    page.insert_textbox(fitz.Rect(12, 55, 600, 200), paragraph_c, fontname="helv", fontsize=8)

    # Page 4: heading, a picture, a small diagram and a tiny caption.
    page = doc.new_page(width=612, height=792)
    page.insert_text((22, 30), "3. Process Overview", fontname="hebo", fontsize=16)
    picture = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 120), False)
    picture.clear_with(190)
    page.insert_image(fitz.Rect(150, 70, 450, 250), pixmap=picture)
    page.draw_rect(fitz.Rect(100, 300, 250, 360))
    page.draw_rect(fitz.Rect(350, 300, 500, 360))
    page.draw_line((250, 330), (350, 330))
    page.insert_text((140, 335), "Sample", fontname="helv", fontsize=11)
    page.insert_text((390, 335), "Report", fontname="helv", fontsize=11)
    page.insert_textbox(fitz.Rect(14, 400, 598, 470), caption, fontname="helv", fontsize=7)

    # Page 5: no text at all, only a drawing (this one must NOT be removed).
    page = doc.new_page(width=612, height=792)
    page.draw_rect(fitz.Rect(100, 150, 400, 350))
    page.draw_line((100, 150), (400, 350))

    doc.save(path)
    doc.close()


def _print_analysis(title, result):
    print(f"--- {title} ---")
    print(f"Pages: {result['original_pages']}")
    print(f"Readability score: {result['readability_score_before']}")
    print("Issues found:")
    if result["issues_found"]:
        for issue in result["issues_found"]:
            print(f"  - {issue}")
    else:
        print("  (none)")
    print()


def _print_fix(title, result):
    print(f"--- {title} ---")
    print(f"Pages in new PDF: {result['updated_pages']}")
    print(f"Readability score after: {result['readability_score_after']}")
    print("Fixes applied:")
    for fix in result["fixes_applied"]:
        print(f"  - {fix}")
    print()


if __name__ == "__main__":
    sample_path = "sample_messy.pdf"
    auto_path = "sample_fixed_auto.pdf"
    fixed_path = "sample_fixed_layout.pdf"

    _create_messy_sample(sample_path)
    print(f"Created messy sample PDF: {sample_path}\n")

    _print_analysis("Analysis of the messy PDF", analyze_pdf(sample_path))

    _print_fix('fix_pdf(mode="auto")', fix_pdf(sample_path, auto_path, mode="auto"))
    _print_analysis("Analysis of the auto-fixed PDF", analyze_pdf(auto_path))

    _print_fix('fix_pdf(mode="fixed")', fix_pdf(sample_path, fixed_path, mode="fixed"))
    _print_analysis("Analysis of the fixed-layout PDF", analyze_pdf(fixed_path))

    print(f"Open {auto_path} and {fixed_path} to compare the results.")