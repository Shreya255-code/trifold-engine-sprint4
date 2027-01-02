"""Build claims.csv, procedures.csv and hospitals.csv from patient document folders.

Each patient folder holds a Discharge_Summary*.pdf and a Bill_of_Supply.png. Only
the structured tables are read; narrative text such as "Hospital Course" is not.
"""

import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

REFERENCE_DIR = Path(__file__).resolve().parents[1] / "reference"
AMOUNT = r"[\d,]+\.\d{2}"
BILL_LINE = re.compile(rf"\s(\d+)\s+({AMOUNT})\s+({AMOUNT})\s+({AMOUNT})\W*$")


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def _date(text: str) -> datetime:
    return datetime.strptime(text, "%d-%b-%Y")


def parse_summary(fields: dict[str, str], header: list[str]) -> dict:
    """Turn the discharge summary's label/value table and page header into a record."""
    flat = {label: " ".join((value or "").split()) for label, value in fields.items()}
    codes = re.findall(r"\(\s*([A-Z]{2,}(?:-[A-Z0-9]+)+)", flat.get("Procedure (Code)", ""))
    surgery = re.search(
        r"(\d{2}-\w{3}-\d{4}) (\d{2}:\d{2} [AP]M) - (\d{2}:\d{2} [AP]M)",
        flat.get("Surgery Date & Time", ""),
    )
    address = re.search(r",\s*([^,]+),\s*([A-Z]{2}) \d{6}", header[1])
    registration = re.search(r"Reg\. No: (\S+)", " ".join(header))
    if not (codes and address and registration):
        raise ValueError("procedure code, hospital address or registration number not found")

    def surgery_time(group: int) -> str | None:
        if not surgery:
            return None
        when = datetime.strptime(f"{surgery[1]} {surgery[group]}", "%d-%b-%Y %I:%M %p")
        return when.isoformat()

    return {
        "claim_id": flat["Claim Reference"],
        "procedure_code": codes[-1],
        "hospital_id": registration[1],
        "hospital_name": " ".join(header[0].split()),
        "district": address[1].strip(),
        "state": address[2],
        "admission_type": flat["Admission Type"],
        "admission_time": _date(flat["Admission Date"]).date().isoformat(),
        "discharge_time": _date(flat["Discharge Date"]).date().isoformat(),
        "surgery_start_time": surgery_time(2),
        "surgery_end_time": surgery_time(3),
    }


def read_summary(path: Path) -> dict:
    import pdfplumber

    with pdfplumber.open(path) as document:
        page = document.pages[0]
        header = page.extract_text().splitlines()[:3]
        rows = page.extract_tables()[0]
    fields = {row[i]: row[i + 1] for row in rows for i in range(0, len(row) - 1, 2)}
    try:
        return parse_summary(fields, header)
    except (KeyError, ValueError) as error:
        raise ValueError(f"Cannot read {path}: {error}") from error


def check_bill(text: str, grand_total: str) -> float:
    """Return the billed total, only if it agrees with the sum of the bill lines."""
    lines = [match for line in text.splitlines() if (match := BILL_LINE.search(line))]
    total = re.search(AMOUNT, grand_total)
    if not lines or not total:
        raise ValueError("bill lines or grand total not readable")
    line_sum = sum(_number(match[4]) for match in lines)
    if abs(line_sum - _number(total[0])) > 0.5:
        raise ValueError(f"bill lines add to {line_sum:,.2f} but grand total reads {total[0]}")
    return _number(total[0])


def read_bill(path: Path) -> dict:
    """OCR a bill. The grand total is white on a dark cell, so that cell is inverted."""
    import pytesseract
    from PIL import Image, ImageOps

    image = Image.open(path).convert("L")
    text = pytesseract.image_to_string(image, config="--psm 6")
    words = pytesseract.image_to_data(image, config="--psm 6", output_type=pytesseract.Output.DICT)
    label = next((i for i, word in enumerate(words["text"]) if word.startswith("(INR):")), None)
    if label is None:
        raise ValueError(f"Cannot read {path}: grand total label not found")
    left = words["left"][label] + words["width"][label]
    top, height = words["top"][label], words["height"][label]
    band = image.crop((left, top - height, image.width, top + 2 * height))
    cell = band.point(lambda p: 255 if p < 100 else 0).getbbox()
    if cell:
        left_edge, upper, right_edge, lower = cell
        band = ImageOps.invert(band.crop((left_edge + 2, upper + 2, right_edge - 2, lower - 2)))
        band = ImageOps.expand(band, border=20, fill=255)
    grand_total = pytesseract.image_to_string(band, config="--psm 7")

    reference = re.search(r"Claim Reference\W*(CLM-\d{4}-\d{4})", text)
    number = re.search(r"Bill Number:\s*(\S+)", text)
    try:
        amount = check_bill(text, grand_total)
    except ValueError as error:
        raise ValueError(f"Cannot read {path}: {error}") from error
    return {
        "claim_id": reference[1] if reference else None,
        "hospital_name": " ".join(text.strip().splitlines()[0].split()),
        "bill_number": number[1] if number else None,
        "package_amount_claimed": amount,
    }


def read_patient(folder: Path) -> tuple[dict, dict]:
    """One claim per patient: the admission at the billing hospital."""
    bill = read_bill(folder / "Bill_of_Supply.png")
    summaries = [read_summary(path) for path in sorted(folder.glob("Discharge_Summary*.pdf"))]
    billed = [s for s in summaries if s["hospital_name"] == bill["hospital_name"]]
    if len(billed) != 1:
        raise ValueError(f"{folder.name}: expected one discharge summary from {bill['hospital_name']}")
    summary = billed[0]
    if bill["claim_id"] != summary["claim_id"]:
        raise ValueError(f"{folder.name}: bill and discharge summary claim references differ")
    hospital = {key: summary.pop(key) for key in ("hospital_name", "district", "state")}
    hospital = {"hospital_id": summary["hospital_id"], **hospital}
    claim = {
        **summary,
        "package_amount_claimed": bill["package_amount_claimed"],
        "bill_number": bill["bill_number"],
        # Overlapping admissions are for the rule engine; only the count is kept here.
        "discharge_summaries": len(summaries),
    }
    return claim, hospital


def extract_dataset(
    documents: str | Path, output: str | Path, procedures: str | Path | None = None
) -> Path:
    """Write the tables that ``features.load_claims`` reads and return their folder."""
    documents, output = Path(documents), Path(output)
    folders = sorted(p.parent for p in documents.rglob("Bill_of_Supply.png"))
    if not folders:
        raise FileNotFoundError(f"No claims.csv or patient folders with bills in {documents}")
    claims, hospitals = zip(*(read_patient(folder) for folder in folders))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(claims).to_csv(output / "claims.csv", index=False)
    pd.DataFrame(hospitals).drop_duplicates("hospital_id").to_csv(output / "hospitals.csv", index=False)
    shutil.copyfile(procedures or REFERENCE_DIR / "procedures.csv", output / "procedures.csv")
    return output
