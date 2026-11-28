"""
main.py  -  FastAPI backend for PrintPro
========================================

Run with:
    pip install fastapi uvicorn python-multipart pymupdf scikit-learn numpy
    uvicorn main:app --reload

Then open http://127.0.0.1:8000

For .docx uploads, LibreOffice must be installed on the server
(https://www.libreoffice.org/download/).
"""

import logging
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from layout_engine import analyze_pdf, fix_pdf

logger = logging.getLogger("printpro")

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
UI_FILE = BASE_DIR / "ui.html"

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024     # 50 MB
LIBREOFFICE_TIMEOUT_SEC = 120

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)   # create outputs/ automatically

app = FastAPI(title="PrintPro Layout & Readability Fixer")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_mode(mode: str) -> str:
    """Accept 'auto' or 'fixed' (case-insensitive). Anything else is an error."""
    value = (mode or "auto").strip().lower()
    if value == "auto":
        return "auto"
    if value.startswith("fixed"):
        return "fixed"
    raise HTTPException(
        status_code=400,
        detail='Invalid mode. Use "auto" or "fixed".',
    )


def _safe_stem(filename: str) -> str:
    """Make a file name part that is safe to use on disk and in a URL."""
    stem = Path(filename).stem
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return stem[:60] or "document"


def _save_upload(upload: UploadFile, destination: Path) -> int:
    """Copy the uploaded file to `destination`. Returns the size in bytes."""
    size = 0
    with open(destination, "wb") as out:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File is too large (limit is "
                           f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
                )
            out.write(chunk)
    return size


def _find_libreoffice():
    """Return the path of the LibreOffice command, or None if not installed."""
    for name in ("soffice", "libreoffice"):
        found = shutil.which(name)
        if found:
            return found

    # Common install locations that are often not on PATH.
    candidates = [
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
        "/usr/bin/soffice",
        "/usr/local/bin/soffice",
        "/opt/libreoffice/program/soffice",
    ]
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


def _convert_docx_to_pdf(docx_path: Path, work_dir: Path) -> Path:
    """Convert a .docx file to PDF with LibreOffice (headless).

    Raises HTTPException with a clear message if LibreOffice is missing or
    the conversion fails.
    """
    executable = _find_libreoffice()
    if executable is None:
        raise HTTPException(
            status_code=500,
            detail=(
                "LibreOffice is not installed on the server, so .docx files "
                "cannot be converted. Install LibreOffice "
                "(https://www.libreoffice.org/download/) or upload a PDF instead."
            ),
        )

    # A private profile folder avoids lock problems if LibreOffice is already
    # open, or if two conversions run at the same time.
    profile_dir = work_dir / "lo_profile"
    profile_dir.mkdir(exist_ok=True)

    command = [
        executable,
        f"-env:UserInstallation={profile_dir.as_uri()}",
        "--headless",
        "--convert-to", "pdf",
        "--outdir", str(work_dir),
        str(docx_path),
    ]

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=LIBREOFFICE_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=500,
            detail=f"Converting the .docx file timed out after "
                   f"{LIBREOFFICE_TIMEOUT_SEC} seconds.",
        )
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail=f"LibreOffice could not be started: {error}",
        )

    pdf_path = work_dir / (docx_path.stem + ".pdf")
    if completed.returncode != 0 or not pdf_path.is_file():
        details = (completed.stderr or completed.stdout or "").strip()
        logger.error("LibreOffice conversion failed: %s", details)
        message = "LibreOffice could not convert this .docx file to PDF."
        if details:
            message += f" Details: {details[:300]}"
        raise HTTPException(status_code=500, detail=message)

    return pdf_path


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def home():
    """Serve the web page."""
    if not UI_FILE.is_file():
        raise HTTPException(status_code=404, detail="ui.html was not found.")
    return FileResponse(str(UI_FILE))


@app.get("/download/{filename}")
def download(filename: str):
    """Serve a processed file from outputs/."""
    # Path(...).name removes any folder parts, so "../" tricks cannot escape.
    safe_name = Path(filename).name
    file_path = (OUTPUT_DIR / safe_name).resolve()

    if file_path.parent != OUTPUT_DIR.resolve() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    return FileResponse(
        str(file_path),
        media_type="application/pdf",
        filename=safe_name,
    )


# A normal "def" (not "async def") so FastAPI runs it in a worker thread.
# PDF processing and LibreOffice are slow and must not block other requests.
@app.post("/process-pdf")
def process_pdf(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
):
    """Accept a .pdf or .docx upload, fix its layout, return a download link."""
    mode = _normalize_mode(mode)

    original_name = file.filename or ""
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a .pdf or .docx file.",
        )

    work_dir = Path(tempfile.mkdtemp(prefix="printpro_"))
    try:
        # 1) Save the upload under a simple, safe name.
        upload_path = work_dir / f"upload{extension}"
        size = _save_upload(file, upload_path)
        if size == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")

        # Quick sanity check that the content matches the extension.
        with open(upload_path, "rb") as handle:
            header = handle.read(5)
        if extension == ".pdf" and not header.startswith(b"%PDF"):
            raise HTTPException(
                status_code=400,
                detail="This file does not look like a valid PDF.",
            )
        if extension == ".docx" and not header.startswith(b"PK"):
            raise HTTPException(
                status_code=400,
                detail="This file does not look like a valid .docx document.",
            )

        # 2) .docx -> PDF (server-side, LibreOffice). A PDF is used as it is.
        if extension == ".docx":
            pdf_path = _convert_docx_to_pdf(upload_path, work_dir)
        else:
            pdf_path = upload_path

        # 3) Analyze and fix with layout_engine.py.
        output_name = f"{_safe_stem(original_name)}_{mode}_{uuid.uuid4().hex[:8]}.pdf"
        output_path = OUTPUT_DIR / output_name

        try:
            analysis = analyze_pdf(str(pdf_path))
            fixed = fix_pdf(str(pdf_path), str(output_path), mode=mode)
        except ValueError as error:
            # For example: password-protected PDF.
            raise HTTPException(status_code=422, detail=str(error))
        except FileNotFoundError as error:
            raise HTTPException(status_code=500, detail=str(error))
        except RuntimeError as error:
            # PyMuPDF raises RuntimeError subclasses for broken PDF data.
            logger.exception("The PDF could not be read")
            raise HTTPException(
                status_code=422,
                detail=f"The PDF could not be read. It may be damaged. ({error})",
            )
        except Exception as error:
            logger.exception("Unexpected error while fixing the PDF")
            raise HTTPException(
                status_code=500,
                detail=f"Something went wrong while fixing the PDF: {error}",
            )

        # 4) Send the result back to the page.
        return {
            "filename": output_name,
            "original_filename": original_name,
            "mode": mode,
            "converted_from_docx": extension == ".docx",
            "original_pages": analysis["original_pages"],
            "readability_score_before": analysis["readability_score_before"],
            "issues_found": analysis["issues_found"],
            "updated_pages": fixed["updated_pages"],
            "readability_score_after": fixed["readability_score_after"],
            "fixes_applied": fixed["fixes_applied"],
            "download_url": f"/download/{output_name}",
        }
    finally:
        file.file.close()
        shutil.rmtree(work_dir, ignore_errors=True)   # always remove temp files