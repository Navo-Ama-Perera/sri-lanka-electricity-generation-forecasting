from __future__ import annotations

import csv
import re
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

import openpyxl
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ORIGINAL_DIR = BASE_DIR / "data" / "original_files"
PROCESSED_DIR = BASE_DIR / "data" / "processed_csv"
FINAL_DIR = BASE_DIR / "data" / "final_dataset"
REPORT_DIR = BASE_DIR / "reports"

for folder in (PROCESSED_DIR, FINAL_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATASET COLUMNS
# ============================================================

SOURCE_COLUMNS = [
    "Coal_MW",
    "Oil_CEB_MW",
    "Oil_IPP_MW",
    "Major_Hydro_MW",
    "Wind_MW",
    "Solar_MW",
    "Biomass_MW",
    "Mini_Hydro_MW",
]

REPORTED_COLUMN = "Reported_Total_MW"
RAW_COLUMNS = ["Datetime", *SOURCE_COLUMNS, REPORTED_COLUMN]

MASTER_COLUMNS = [
    "Datetime",
    *SOURCE_COLUMNS,
    REPORTED_COLUMN,
    "Calculated_Total_Generation_MW",
]

# Keep Reported_Total_MW in the modelling CSV to preserve the
# structure of the existing pipeline. It must NOT be used as an
# input feature during model training.
MODELLING_COLUMNS = [
    "Datetime",
    *SOURCE_COLUMNS,
    "Hour",
    "Day_Of_Week",
    "Is_Weekend",
    "Previous_Interval_Total_MW",
    "Next_Interval_Total_MW",
]


# ============================================================
# ATTRIBUTE ALIASES
# ============================================================

ATTRIBUTE_ALIASES = {
    "coal": "Coal_MW",
    "oilceb": "Oil_CEB_MW",
    "oilcebowned": "Oil_CEB_MW",
    "oilipp": "Oil_IPP_MW",
    "oilippowned": "Oil_IPP_MW",
    "majorhydro": "Major_Hydro_MW",
    "wind": "Wind_MW",
    "solar": "Solar_MW",
    "biomass": "Biomass_MW",
    "minihydro": "Mini_Hydro_MW",
    "cebippminihydro": "Mini_Hydro_MW",
    "totalmw": REPORTED_COLUMN,
}


# ============================================================
# MONTH MAPPING
# ============================================================

MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def normalize_label(value):
    if value is None:
        return ""
    return re.sub(r"[^a-z]", "", str(value).lower())


def workbook_month_year(filename):
    """Get reporting month and year from the workbook filename."""
    lower = filename.lower()

    year_match = re.search(r"(20\d{2})", lower)
    if not year_match:
        raise ValueError(f"Year not found in workbook name: {filename}")

    year = int(year_match.group(1))
    month = None

    for token, number in sorted(
        MONTHS.items(), key=lambda item: -len(item[0])
    ):
        if re.search(rf"(?<![a-z]){re.escape(token)}(?![a-z])", lower):
            month = number
            break

    if month is None:
        raise ValueError(f"Month not found in workbook name: {filename}")

    return month, year


# ============================================================
# DATE EXTRACTION
# ============================================================

def date_from_sheet_name(sheet_name, month, year):
    """
    Resolve sheet names used by the source workbooks.

    Supported examples:
      January: 05.01
      February: 02.05
      March: 05-03-2025

    The workbook filename determines the reporting month/year.
    """
    name = str(sheet_name).strip()

    # Full date format: DD-MM-YYYY or DD.MM.YYYY.
    full_match = re.fullmatch(
        r"(\d{1,2})[-.](\d{1,2})[-.](\d{4})",
        name
    )

    if full_match:
        day, sheet_month, sheet_year = map(int, full_match.groups())

        if sheet_month != month or sheet_year != year:
            return None

        try:
            return date(sheet_year, sheet_month, day)
        except ValueError:
            return None

    # Short formats: DD.MM, MM.DD, DD-MM, MM-DD.
    short_match = re.fullmatch(
        r"(\d{1,2})[.\s_-](\d{1,2})",
        name
    )

    if not short_match:
        return None

    first, second = map(int, short_match.groups())

    if first == month and 1 <= second <= 31:
        day = second
    elif second == month and 1 <= first <= 31:
        day = first
    else:
        return None

    try:
        return date(year, month, day)
    except ValueError:
        return None


def date_from_header(rows):
    """Find an explicit date in the worksheet's top header rows."""
    formats = (
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%y",
        "%d-%m-%y",
        "%d.%m.%y",
    )

    for row in rows[:8]:
        for value in row[:12]:
            if isinstance(value, datetime) and 2020 <= value.year <= 2030:
                return value.date()

            if isinstance(value, date) and 2020 <= value.year <= 2030:
                return value

            if isinstance(value, str):
                candidate = value.strip()

                for fmt in formats:
                    try:
                        parsed = datetime.strptime(candidate, fmt).date()
                        if 2020 <= parsed.year <= 2030:
                            return parsed
                    except ValueError:
                        pass

                match = re.search(
                    r"(?<!\d)(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})(?!\d)",
                    candidate
                )

                if match:
                    for fmt in formats:
                        try:
                            parsed = datetime.strptime(
                                match.group(1), fmt
                            ).date()
                            if 2020 <= parsed.year <= 2030:
                                return parsed
                        except ValueError:
                            pass

    return None


def resolve_report_date(sheet_name, rows, month, year):
    """Prefer worksheet-name dates; use header date only as fallback."""
    sheet_date = date_from_sheet_name(sheet_name, month, year)

    if sheet_date is not None:
        return sheet_date, "sheet_name"

    header_date = date_from_header(rows)
    if header_date is not None:
        return header_date, "header"

    return None, None


# ============================================================
# TIME EXTRACTION
# ============================================================

def parse_excel_time(value):
    if isinstance(value, datetime):
        return value.time().replace(second=0, microsecond=0)

    if isinstance(value, time):
        return value.replace(second=0, microsecond=0)

    if isinstance(value, timedelta):
        minutes = int(value.total_seconds() // 60) % 1440
        return time(minutes // 60, minutes % 60)

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if 0 <= float(value) < 1:
            minutes = round(float(value) * 1440) % 1440
            return time(minutes // 60, minutes % 60)

    if isinstance(value, str):
        for fmt in ("%H:%M", "%H:%M:%S"):
            try:
                return datetime.strptime(
                    value.strip(), fmt
                ).time().replace(second=0, microsecond=0)
            except ValueError:
                pass

    return None


def find_time_row(rows):
    """
    Find a row labelled Time in column A with 96 consecutive
    quarter-hour values. The daily-total column after the 96
    intervals is deliberately excluded.
    """
    for row_index, row in enumerate(rows):
        if not row or normalize_label(row[0]) != "time":
            continue

        for start in range(1, max(1, len(row) - 95)):
            candidate = row[start:start + 96]

            if len(candidate) != 96:
                continue

            parsed = [parse_excel_time(value) for value in candidate]
            if any(value is None for value in parsed):
                continue

            minutes = [
                value.hour * 60 + value.minute for value in parsed
            ]

            if all(
                (minutes[i] + 15) % 1440 == minutes[i + 1]
                for i in range(95)
            ):
                return list(range(start, start + 96)), parsed

    return None, None


# ============================================================
# NUMERIC VALUE EXTRACTION
# ============================================================

def numeric_value(value):
    """Keep blanks as missing; never manufacture zero readings."""
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, str):
        value = value.strip().replace(",", "")
        if not value or value in {"-", "—", "–", "N/A", "n/a"}:
            return None

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None

    return None


# ============================================================
# ATTRIBUTE ROW EXTRACTION
# ============================================================

def find_attribute_rows(rows):
    """
    Find the first matching generation-source label in column A.
    This avoids later duplicate labels overwriting source rows.
    """
    found = {}

    for row_index, row in enumerate(rows):
        if not row:
            continue

        column = ATTRIBUTE_ALIASES.get(normalize_label(row[0]))

        if column and column not in found:
            found[column] = row_index

    return found


# ============================================================
# WORKBOOK PROCESSING
# ============================================================

def process_workbook(path):
    workbook_month, workbook_year = workbook_month_year(path.name)

    workbook = openpyxl.load_workbook(
        path,
        read_only=True,
        data_only=True
    )

    output_rows = []
    processed_sheets = 0
    skipped_sheets = 0
    issues = []
    header_dates = 0
    inferred_dates = 0

    try:
        for sheet_name in workbook.sheetnames:
            worksheet = workbook[sheet_name]
            rows = list(worksheet.iter_rows(values_only=True))

            # Skip completely empty worksheets.
            if not any(
                value is not None
                for row in rows
                for value in row
            ):
                skipped_sheets += 1
                issues.append(f"{sheet_name}: empty sheet skipped")
                continue

            report_date, date_source = resolve_report_date(
                sheet_name,
                rows,
                workbook_month,
                workbook_year
            )

            if date_source == "sheet_name":
                inferred_dates += 1
            elif date_source == "header":
                header_dates += 1

            if report_date is None:
                skipped_sheets += 1
                issues.append(
                    f"{sheet_name}: report date could not be resolved"
                )
                continue

            time_columns, times = find_time_row(rows)

            if time_columns is None:
                skipped_sheets += 1
                issues.append(
                    f"{sheet_name}: no valid 96-point quarter-hour row"
                )
                continue

            attribute_rows = find_attribute_rows(rows)

            missing_labels = [
                col for col in SOURCE_COLUMNS
                if col not in attribute_rows
            ]

            if missing_labels:
                issues.append(
                    f"{sheet_name}: missing generation labels: "
                    f"{', '.join(missing_labels)}"
                )
                skipped_sheets += 1
                continue

            # Reported total is optional. Some 2025 sheets have an
            # unlabelled total row, so do not guess its meaning.
            if REPORTED_COLUMN not in attribute_rows:
                issues.append(
                    f"{sheet_name}: Reported_Total_MW label not found; "
                    "reported total left missing"
                )

            # Build timestamps, handling midnight rollover.
            timestamps = []
            day_offset = 0
            previous_minute = None

            for clock in times:
                current_minute = clock.hour * 60 + clock.minute

                if (
                    previous_minute is not None
                    and current_minute < previous_minute
                ):
                    day_offset += 1

                timestamps.append(
                    datetime.combine(
                        report_date + timedelta(days=day_offset),
                        clock
                    )
                )

                previous_minute = current_minute

            # Extract eight generation sources and optional reported total.
            for interval_index, timestamp in enumerate(timestamps):
                record = {
                    "Datetime": timestamp.strftime("%Y-%m-%d %H:%M:%S")
                }

                for column in [*SOURCE_COLUMNS, REPORTED_COLUMN]:
                    row_index = attribute_rows.get(column)

                    if row_index is None:
                        record[column] = None
                        continue

                    source_row = rows[row_index]
                    source_col = time_columns[interval_index]

                    cell_value = (
                        source_row[source_col]
                        if source_col < len(source_row)
                        else None
                    )

                    record[column] = numeric_value(cell_value)

                output_rows.append(record)

            processed_sheets += 1

    finally:
        workbook.close()

    output_path = PROCESSED_DIR / f"{path.stem}.csv"

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=RAW_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)

    return {
        "workbook": path.name,
        "processed_sheets": processed_sheets,
        "skipped_sheets": skipped_sheets,
        "records": len(output_rows),
        "header_dates": header_dates,
        "inferred_dates": inferred_dates,
        "issues": issues,
    }


# ============================================================
# DATASET DATE FILTER
# ============================================================

def date_is_in_scope(timestamp):
    """
    Available source coverage:
      January-October 2022
      All of 2023
      All of 2024
      January 1-March 18, 2025

    March 19 at 00:00 is included only because it represents
    the final 00:00 interval in the March 18 daily workbook.
    """

    if timestamp.year == 2022:
        return 1 <= timestamp.month <= 10

    if timestamp.year in (2023, 2024):
        return True

    if timestamp.year == 2025:
        if timestamp.month in (1, 2):
            return True

        if timestamp.month == 3:
            if timestamp.day <= 18:
                return True

            if (
                timestamp.day == 19
                and timestamp.hour == 0
                and timestamp.minute == 0
                and timestamp.second == 0
            ):
                return True

    return False


# ============================================================
# BUILD MASTER AND MODELLING DATASETS
# ============================================================

def build_datasets():
    files = sorted(PROCESSED_DIR.glob("*.csv"))

    if not files:
        raise RuntimeError("No intermediate CSV files were generated.")

    frames = []

    for file in files:
        frame = pd.read_csv(file)

        if not frame.empty:
            frame["Source_Workbook"] = file.stem
            frames.append(frame)

    if not frames:
        raise RuntimeError("All intermediate CSV files are empty.")

    data = pd.concat(frames, ignore_index=True)

    data["Datetime"] = pd.to_datetime(
        data["Datetime"],
        errors="coerce"
    )

    data = data.dropna(subset=["Datetime"])

    data = data[
        data["Datetime"].apply(date_is_in_scope)
    ].copy()

    for column in [*SOURCE_COLUMNS, REPORTED_COLUMN]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.sort_values(
        ["Datetime", "Source_Workbook"]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # DUPLICATE TIMESTAMP CHECK
    # --------------------------------------------------------

    duplicate_mask = data.duplicated("Datetime", keep=False)
    duplicate_rows = data.loc[duplicate_mask].copy()
    duplicate_path = REPORT_DIR / "duplicate_timestamps.csv"

    if not duplicate_rows.empty:
        duplicate_rows.to_csv(duplicate_path, index=False)

        comparison_columns = [*SOURCE_COLUMNS, REPORTED_COLUMN]
        conflicts = []

        for timestamp, group in duplicate_rows.groupby("Datetime"):
            if len(group[comparison_columns].drop_duplicates()) > 1:
                conflicts.append(timestamp)

        if conflicts:
            raise RuntimeError(
                f"{len(conflicts)} timestamps have conflicting readings. "
                f"Review {duplicate_path}; no final dataset was created."
            )

        # Remove only identical duplicate records.
        data = data.drop_duplicates("Datetime", keep="first")

    elif duplicate_path.exists():
        duplicate_path.unlink()

    data = data.sort_values("Datetime").reset_index(drop=True)

    # --------------------------------------------------------
    # CALCULATED TOTAL GENERATION
    # --------------------------------------------------------

    data["Calculated_Total_Generation_MW"] = data[SOURCE_COLUMNS].sum(
        axis=1,
        min_count=len(SOURCE_COLUMNS)
    )

    # --------------------------------------------------------
    # MASTER DATASET
    # --------------------------------------------------------

    master = data[
        [
            "Datetime",
            *SOURCE_COLUMNS,
            REPORTED_COLUMN,
            "Calculated_Total_Generation_MW",
        ]
    ].copy()

    master_path = FINAL_DIR / "Master_Electricity_Dataset.csv"
    master.to_csv(master_path, index=False)

    # --------------------------------------------------------
    # REPORTED TOTAL VALIDATION
    # --------------------------------------------------------

    comparable = data.dropna(
        subset=["Calculated_Total_Generation_MW", REPORTED_COLUMN]
    ).copy()

    comparison_stats = None

    if not comparable.empty:
        comparable["Difference_MW"] = (
            comparable["Calculated_Total_Generation_MW"]
            - comparable[REPORTED_COLUMN]
        ).abs()

        comparison_columns = [
            "Datetime",
            "Calculated_Total_Generation_MW",
            REPORTED_COLUMN,
            "Difference_MW",
        ]

        comparable[comparison_columns].to_csv(
            REPORT_DIR / "reported_total_comparison.csv",
            index=False
        )

        comparable.nlargest(
            20, "Difference_MW"
        )[comparison_columns].to_csv(
            REPORT_DIR / "largest_total_differences.csv",
            index=False
        )

        comparison_stats = comparable["Difference_MW"].describe(
            percentiles=[0.50, 0.90, 0.95, 0.99]
        )

    # --------------------------------------------------------
    # PREVIOUS AND NEXT INTERVAL TOTALS
    # --------------------------------------------------------

    previous_gap = data["Datetime"] - data["Datetime"].shift(1)
    next_gap = data["Datetime"].shift(-1) - data["Datetime"]

    previous_total = data["Calculated_Total_Generation_MW"].shift(1)
    next_total = data["Calculated_Total_Generation_MW"].shift(-1)

    data["Previous_Interval_Total_MW"] = previous_total.where(
        previous_gap == pd.Timedelta(minutes=15)
    )

    data["Next_Interval_Total_MW"] = next_total.where(
        next_gap == pd.Timedelta(minutes=15)
    )

    # --------------------------------------------------------
    # TIME FEATURES
    # --------------------------------------------------------

    data["Hour"] = data["Datetime"].dt.hour
    data["Day_Of_Week"] = data["Datetime"].dt.day_of_week
    data["Is_Weekend"] = (
        data["Day_Of_Week"] >= 5
    ).astype(int)

    # --------------------------------------------------------
    # FINAL MODELLING DATASET
    # --------------------------------------------------------

    # Preserve the original pipeline's target rule: records without
    # a valid next 15-minute target are excluded. Previous-interval
    # missing values remain visible for quality checking.
    modelling = data.dropna(
    subset=[
        "Previous_Interval_Total_MW",
        "Next_Interval_Total_MW"
    ]
).copy()

    modelling = modelling[MODELLING_COLUMNS]

    modelling_path = (
        FINAL_DIR
        / "Sri_Lanka_Electricity_Generation_15Min_2022_2025.csv"
    )

    modelling.to_csv(modelling_path, index=False)

    # --------------------------------------------------------
    # DATASET QUALITY REPORT
    # --------------------------------------------------------

    report_path = REPORT_DIR / "dataset_quality_report.txt"

    with report_path.open("w", encoding="utf-8") as report:
        report.write("SRI LANKA ELECTRICITY DATASET QUALITY REPORT\n")
        report.write("=" * 55 + "\n\n")

        report.write(f"Intermediate CSV files: {len(files)}\n")
        report.write(f"Master records: {len(master):,}\n")
        report.write(f"Final modelling records: {len(modelling):,}\n")
        report.write(
            f"Duplicate timestamp rows found: {len(duplicate_rows):,}\n"
        )
        report.write(
            "Rows without a valid next 15-minute target: "
            f"{len(master) - len(modelling):,}\n\n"
        )

        report.write(f"First timestamp: {master['Datetime'].min()}\n")
        report.write(f"Last timestamp: {master['Datetime'].max()}\n\n")

        report.write("Final modelling records by year:\n")
        years = pd.to_datetime(modelling["Datetime"]).dt.year
        report.write(years.value_counts().sort_index().to_string())

        report.write("\n\nMissing values in final modelling dataset:\n")
        report.write(modelling.isna().sum().to_string())

        report.write(
            "\n\nAbsolute difference: calculated total vs "
            "reported total (MW)\n"
        )

        if comparison_stats is not None:
            report.write(comparison_stats.to_string())
        else:
            report.write("No comparable records.\n")

        report.write(
            "\n\nPrevious-interval values are left missing when the "
            "preceding timestamp is not exactly 15 minutes earlier.\n"
        )
        report.write(
            "Reported_Total_MW is retained for validation, not as a "
            "model input. Missing reported totals are not imputed.\n"
        )
        report.write(
            "\n2025 coverage is limited to January 1 through March 18. "
            "The March workbook contains no later daily reports.\n"
        )

    return (
        master,
        modelling,
        master_path,
        modelling_path,
        report_path,
        len(duplicate_rows)
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    excel_files = sorted(
        file
        for file in ORIGINAL_DIR.glob("*.xlsx")
        if not file.name.startswith("~$")
    )

    if not ORIGINAL_DIR.exists() or not excel_files:
        print("Put the original Excel workbooks in:")
        print(ORIGINAL_DIR)
        sys.exit(1)

    expected_workbooks = 37

    if len(excel_files) != expected_workbooks:
        print(
            f"Expected {expected_workbooks} Excel workbooks, "
            f"but found {len(excel_files)}."
        )
        print(f"Check: {ORIGINAL_DIR}")
        sys.exit(1)

    # Confirm that all three 2025 workbooks are present.
    required_2025 = {
        "15-Minutes-Report-Jan-2025-31.xlsx",
        "15-Minutes-Report-Feb-2025.xlsx",
        "15-Minutes-Report-Mar-2025.xlsx",
    }

    actual_names = {file.name for file in excel_files}
    missing_2025 = required_2025 - actual_names

    if missing_2025:
        print("Missing required 2025 workbook(s):")
        for name in sorted(missing_2025):
            print(f"  - {name}")
        sys.exit(1)

    # Remove old intermediate CSVs to prevent stale files from
    # earlier runs leaking into the new dataset.
    for old_csv in PROCESSED_DIR.glob("*.csv"):
        old_csv.unlink()

    print("=" * 68)
    print("SRI LANKA ELECTRICITY GENERATION DATASET PIPELINE")
    print("=" * 68)
    print(f"Original Excel workbooks found: {len(excel_files)}\n")

    log = []
    fatal_errors = []

    # --------------------------------------------------------
    # PROCESS ALL 37 WORKBOOKS
    # --------------------------------------------------------

    for number, path in enumerate(excel_files, start=1):
        print(f"[{number}/{expected_workbooks}] {path.name}")

        try:
            result = process_workbook(path)
            log.append(result)

            print(
                f"  Processed sheets: {result['processed_sheets']} | "
                f"Skipped: {result['skipped_sheets']} | "
                f"Rows: {result['records']:,}"
            )

            for issue in result["issues"]:
                print(f"  WARNING: {issue}")

        except Exception as error:
            fatal_errors.append((path.name, str(error)))
            print(f"  ERROR: {error}")

    # --------------------------------------------------------
    # SAVE EXTRACTION LOG
    # --------------------------------------------------------

    log_rows = [
        {
            "Workbook": item["workbook"],
            "Processed_Sheets": item["processed_sheets"],
            "Skipped_Sheets": item["skipped_sheets"],
            "Extracted_Records": item["records"],
            "Dates_Read_From_Header": item["header_dates"],
            "Dates_Inferred_From_Sheet_Name": item["inferred_dates"],
            "Issues": " | ".join(item["issues"]),
        }
        for item in log
    ]

    pd.DataFrame(log_rows).to_csv(
        REPORT_DIR / "extraction_log.csv",
        index=False
    )

    generated_csv_count = len(list(PROCESSED_DIR.glob("*.csv")))

    print("\nExtraction completed.")
    print(f"Intermediate CSV files: {generated_csv_count}")
    print(f"Extraction log: {REPORT_DIR / 'extraction_log.csv'}")

    # --------------------------------------------------------
    # CHECK EXTRACTION ERRORS
    # --------------------------------------------------------

    if fatal_errors or generated_csv_count != expected_workbooks:
        print(
            "\nAt least one workbook failed. "
            "Review reports/extraction_log.csv."
        )
        print("The final dataset was not built.")

        if fatal_errors:
            print("\nWorkbook errors:")
            for filename, message in fatal_errors:
                print(f"  {filename}: {message}")

        sys.exit(1)

    # --------------------------------------------------------
    # BUILD FINAL DATASETS
    # --------------------------------------------------------

    print("\nBuilding master and final modelling datasets...")

    (
        master,
        modelling,
        master_path,
        modelling_path,
        report_path,
        duplicate_count
    ) = build_datasets()

    # --------------------------------------------------------
    # COMPLETION SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 68)
    print("DATASET PIPELINE COMPLETED")
    print("=" * 68)

    print(f"Master records: {len(master):,}")
    print(f"Final modelling records: {len(modelling):,}")
    print(f"Duplicate timestamp rows found: {duplicate_count:,}")
    print(f"Master dataset: {master_path}")
    print(f"Final modelling dataset: {modelling_path}")
    print(f"Quality report: {report_path}")

    print(
        "\nReview reports/extraction_log.csv "
        "and dataset_quality_report.txt."
    )


if __name__ == "__main__":
    main()
