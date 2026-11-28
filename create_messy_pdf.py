import fitz

doc = fitz.open()

# Page 1: Tiny 6.5 pt text + pushed right up against the top/left edge
p1 = doc.new_page(width=595, height=842)  # A4 size in points
tiny_text = (
    "PrintPro Stress Test Document - Tiny & Edge-Clipped Text. "
    "This paragraph is intentionally written with a very small 6.5 pt font "
    "near the edge of the page to test whether the layout analyzer flags "
    "readability and margin issues properly. " * 6
)
p1.insert_text((8, 14), tiny_text[:260], fontsize=6.5)
p1.insert_text((8, 45), tiny_text[260:520], fontsize=6.5)
p1.insert_text((8, 76), tiny_text[520:780], fontsize=6.5)

# Page 2: Long dense run-on block with no breaks + tiny 7 pt font
p2 = doc.new_page(width=595, height=842)
dense_text = (
    "Section 2 Dense Unformatted Notes Without Proper Breaks: "
    + "Students often upload dense lecture notes or scanned handouts with tiny fonts "
    "and crowded lines that are hard to read after printing. " * 12
)
p2.insert_textbox(fitz.Rect(15, 20, 580, 820), dense_text, fontsize=7.0)

# Page 3: Completely blank page (wasted print page)
doc.new_page(width=595, height=842)

# Page 4: Almost empty page (just 1 tiny stray character/word)
p4 = doc.new_page(width=595, height=842)
p4.insert_text((20, 20), "x", fontsize=6.0)

doc.save("worst_test.pdf")
doc.close()
print("Created worst_test.pdf (4 pages: tiny text, edge margins, blank page, near-empty page)")