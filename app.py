"""
AdeLab Inventory Hub
---------------------
A GitHub-backed cloud Streamlit app for managing a laboratory chemical database.
Every add, edit, or delete is saved permanently back to chemical_database.csv on GitHub.
"""

import io
import base64
import requests
import pandas as pd
import streamlit as st
from datetime import datetime, date

# ===============================
# 1D BARCODE SCANNER HELPERS
# ===============================
import re

try:
    import cv2
    import numpy as np
    from pyzbar.pyzbar import decode as pyzbar_decode, ZBarSymbol

    SCANNER_DEPENDENCIES_AVAILABLE = True
    SCANNER_IMPORT_ERROR = None

except Exception as e:
    cv2 = None
    np = None
    pyzbar_decode = None
    ZBarSymbol = None

    SCANNER_DEPENDENCIES_AVAILABLE = False
    SCANNER_IMPORT_ERROR = e


ALLOW_ALL_SYMBOLOGY_FALLBACK = True

def debug_decode_all(image_bytes):
    """
    Temporary diagnostic function.
    Decodes ALL barcode types, including QR codes, so you can see what the camera sees.
    """
    if not SCANNER_DEPENDENCIES_AVAILABLE:
        return [
            {
                "error": f"Scanner dependencies unavailable: {SCANNER_IMPORT_ERROR}"
            }
        ]

    if not image_bytes:
        return [{"error": "No image supplied."}]

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if img is None:
        return [{"error": "Could not decode image bytes."}]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    try:
        results = pyzbar_decode(gray)
    except Exception as e:
        return [{"error": f"pyzbar failed: {e}"}]

    decoded = []

    for result in results:
        decoded.append(
            {
                "type": get_symbol_type_name(result.type),
                "raw_data": result.data.decode("utf-8", errors="ignore"),
                "normalized": normalize_scanned_barcode(result.data),
            }
        )

    if not decoded:
        return [{"message": "Nothing detected by pyzbar on the raw image."}]

    return decoded

NON_1D_BARCODE_TYPES = {
    "QRCODE",
    "PDF417",
    "SQCODE",
    "COMPOSITE",
}


def get_one_d_zbar_symbols():
    if not SCANNER_DEPENDENCIES_AVAILABLE:
        return None

    wanted = [
        "CODE128",
        "CODE39",
        "CODE93",
        "EAN13",
        "EAN8",
        "UPCA",
        "UPCE",
        "I25",
        "CODABAR",
        "DATABAR",
        "DATABAR_EXP",
        "ISBN10",
        "ISBN13",
        "CODE25",
    ]

    symbols = []

    for name in wanted:
        symbol = getattr(ZBarSymbol, name, None)
        if symbol is not None:
            symbols.append(symbol)

    return symbols or None


def get_symbol_type_name(result_type):
    if isinstance(result_type, bytes):
        return result_type.decode("utf-8", errors="ignore").upper()

    if isinstance(result_type, str):
        return result_type.upper()

    if ZBarSymbol is not None:
        try:
            return ZBarSymbol(result_type).name
        except Exception:
            pass

    return str(result_type).upper()


def normalize_scanned_barcode(raw):
    if raw is None:
        return ""

    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")

    text = str(raw).strip().replace("\x00", "")

    # Remove common barcode start/stop characters and surrounding junk.
    text = text.strip("*[]{} \t\r\n")

    # Compact version removes spaces, hyphens, underscores, etc.
    compact = re.sub(r"[^A-Za-z0-9]+", "", text).upper()

    # Convert ADE variants to ADE-XXXX
    # Examples:
    # ADE0001 -> ADE-0001
    # ADE-0001 -> ADE-0001
    # ADE_0001 -> ADE-0001
    # ADE 0001 -> ADE-0001
    # ADE-1 -> ADE-0001
    ade_match = re.search(r"ADE0*(\d{1,})", compact)
    if ade_match:
        num = int(ade_match.group(1))
        return f"ADE-{num:04d}"

    # If the whole scan is a short number, treat it as an ADE number.
    # Example:
    # 0001 -> ADE-0001
    # 1 -> ADE-0001
    #
    # This intentionally does NOT convert long UPC/EAN numbers.
    numeric_match = re.fullmatch(r"0*(\d{1,6})", compact)
    if numeric_match:
        num = int(numeric_match.group(1))
        if num > 0:
            return f"ADE-{num:04d}"

    # For non-ADE codes, preserve readable text but clean whitespace.
    cleaned = re.sub(r"\s+", " ", text).strip().upper()
    return cleaned


def run_pyzbar_on_gray(gray_img, symbols):
    if symbols:
        results = pyzbar_decode(gray_img, symbols=symbols)
    else:
        results = pyzbar_decode(gray_img)

    for result in results:
        type_name = get_symbol_type_name(result.type)

        if type_name in NON_1D_BARCODE_TYPES:
            continue

        # Handle both bytes and string data types
        if isinstance(result.data, bytes):
            value = result.data.decode("utf-8", errors="ignore").strip()
        else:
            value = str(result.data).strip()
        
        value = normalize_scanned_barcode(value)

        if value:
            return value, type_name

    return "", ""


def rotate_grayscale(gray_img, angle):
    h, w = gray_img.shape[:2]
    center = (w / 2.0, h / 2.0)

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])

    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]

    return cv2.warpAffine(
        gray_img,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def decode_1d_barcode_from_bytes(image_bytes):
    if not SCANNER_DEPENDENCIES_AVAILABLE:
        return "", f"Scanner dependencies unavailable: {SCANNER_IMPORT_ERROR}"

    if not image_bytes:
        return "", "No image supplied."

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if img is None:
        return "", "Could not decode the image bytes."

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    max_dim = 1600
    h, w = gray.shape[:2]

    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

    min_dim = 900
    h, w = gray.shape[:2]

    if max(h, w) < min_dim:
        scale = min_dim / float(max(h, w))
        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )

    candidates = [
        ("original", gray),
    ]

    try:
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )
        candidates.append(("CLAHE", clahe.apply(gray)))
    except Exception:
        pass

    try:
        min_side = min(gray.shape[:2])

        if min_side > 120:
            block_size = 31
        elif min_side > 15:
            block_size = 15
        else:
            block_size = 3

        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            10,
        )
        candidates.append(("adaptive", adaptive))
    except Exception:
        pass

    try:
        _, otsu = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        candidates.append(("otsu", otsu))
    except Exception:
        pass

    try:
        blur = cv2.GaussianBlur(gray, (0, 0), 3)
        sharp = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)
        candidates.append(("sharp", sharp))
    except Exception:
        pass

    # Try with NO symbol restrictions first when fallback is enabled
    errors = []

    # If fallback is enabled, try decoding with ALL symbologies first (no filtering)
    if ALLOW_ALL_SYMBOLOGY_FALLBACK:
        for candidate_name, candidate_img in candidates:
            try:
                value, symbology = run_pyzbar_on_gray(candidate_img, None)
                if value:
                    return value, f"{symbology} / {candidate_name} / all-unrestricted"
            except Exception as e:
                errors.append(f"all-unrestricted/{candidate_name}: {e}")

        for angle in (90, 180, 270):
            try:
                rotated = rotate_grayscale(gray, angle)
                value, symbology = run_pyzbar_on_gray(rotated, None)
                if value:
                    return value, f"{symbology} / rotated-{angle} / all-unrestricted"
            except Exception as e:
                errors.append(f"all-unrestricted/rotated-{angle}: {e}")

    # Then try with restricted 1D symbols only
    restricted_symbols = get_one_d_zbar_symbols()

    symbol_sets = []

    if restricted_symbols:
        symbol_sets.append((restricted_symbols, "1D-only"))

    for symbols, mode in symbol_sets:
        for candidate_name, candidate_img in candidates:
            try:
                value, symbology = run_pyzbar_on_gray(candidate_img, symbols)
                if value:
                    return value, f"{symbology} / {candidate_name} / {mode}"
            except Exception as e:
                errors.append(f"{mode}/{candidate_name}: {e}")

        for angle in (90, 180, 270):
            try:
                rotated = rotate_grayscale(gray, angle)
                value, symbology = run_pyzbar_on_gray(rotated, symbols)
                if value:
                    return value, f"{symbology} / rotated-{angle} / {mode}"
            except Exception as e:
                errors.append(f"{mode}/rotated-{angle}: {e}")

    message = (
        "No 1D barcode detected. Move closer, improve lighting, reduce glare, "
        "and make the barcode fill the frame. "
        "Tip: ADE-XXXX barcodes are typically Code 128 or Code 39. Ensure your barcode is printed clearly and try different angles."
    )

    if errors:
        message += f" Last decoder error: {errors[-1]}"

    return "", message
# --- GITHUB CONFIGURATION ---
GITHUB_REPO = "pratyushhesi10-hash/adelab-inventory"
GITHUB_BRANCH = "main"                         
GITHUB_FILE_PATH = "chemical_database.csv"
GITHUB_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{GITHUB_FILE_PATH}"

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(page_title="AdeLab Inventory Hub", page_icon="🧪", layout="wide")

COLUMNS = [
    "Barcode #",
    "Material",
    "Remarks",
    "Location",
    "Lot #",
    "CAS #",
    "Container size",
    "Unit of measure",
    "Physical state",
    "Storage device",
    "Date received",
    "Qty",
]

LOCATION_PRESETS = (
    ["Acid Cabinet", "Base cabinet", "Flammable Cabinet", "Fridge", "Glovebox", "Solvent GB", "Vacuum Box"]
    + [f"Bin {i}" for i in range(1, 12)]
    + ["Other (type below)"]
)
STATE_PRESETS = [
    "liquid", "solid", "powder", "pellets", "flakes", "granules", "sheets", "gas",
    "Other (type below)",
]
UNIT_PRESETS = ["g", "kg", "mg", "ML", "LT", "mL", "L", "oz", "lb", "each", "Other (type below)"]


# ============================================================
# DATA HELPERS
# ============================================================
def load_data() -> pd.DataFrame:
    # No authentication needed for public repo reads
    headers = {
        "Accept": "application/vnd.github+json"
    }
    try:
        response = requests.get(GITHUB_API_URL, headers=headers, params={"ref": GITHUB_BRANCH})
        if response.status_code == 200:
            content_b64 = response.json()["content"]
            csv_bytes = base64.b64decode(content_b64)
            df = pd.read_csv(io.BytesIO(csv_bytes), dtype=str, keep_default_na=False)
        elif response.status_code == 404:
            st.sidebar.info("ℹ️ File not found on GitHub yet. Loading from local CSV.")
            # Fall back to local CSV file
            try:
                df = pd.read_csv("chemical_database.csv", dtype=str, keep_default_na=False)
            except FileNotFoundError:
                st.sidebar.warning("⚠️ No local CSV found either. Starting fresh.")
                df = pd.DataFrame(columns=COLUMNS)
        else:
            st.error(f"⚠️ GitHub API error while loading data ({response.status_code})")
            # Fall back to local CSV file on GitHub error
            try:
                df = pd.read_csv("chemical_database.csv", dtype=str, keep_default_na=False)
            except FileNotFoundError:
                df = pd.DataFrame(columns=COLUMNS)
    except Exception as e:
        st.sidebar.error(f"⚠️ Could not reach GitHub: {e}")
        # Fall back to local CSV file on exception
        try:
            df = pd.read_csv("chemical_database.csv", dtype=str, keep_default_na=False)
        except FileNotFoundError:
            df = pd.DataFrame(columns=COLUMNS)

    for col in COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[COLUMNS].reset_index(drop=True)
    return df


def save_data(df: pd.DataFrame) -> None:
    # For public repos, you'll need a token to write. 
    # If no token is available, show a warning.
    github_token = st.secrets.get("GITHUB_TOKEN", "")
    
    if not github_token:
        st.error("⚠️ Cannot save to GitHub: No GITHUB_TOKEN configured. Add it to Streamlit secrets to enable write access.")
        return
    
    headers = {
        "Authorization": f"token {github_token}",
        "Accept": "application/vnd.github+json"
    }
    
    get_resp = requests.get(GITHUB_API_URL, headers=headers, params={"ref": GITHUB_BRANCH})
    sha = get_resp.json().get("sha") if get_resp.status_code == 200 else None
    
    csv_content = df[COLUMNS].to_csv(index=False)
    content_b64 = base64.b64encode(csv_content.encode("utf-8")).decode("utf-8")
    
    payload = {
        "message": f"Update chemical_database.csv via AdeLab Inventory Hub ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})",
        "content": content_b64,
        "branch": GITHUB_BRANCH
    }
    if sha:
        payload["sha"] = sha
        
    put_resp = requests.put(GITHUB_API_URL, headers=headers, json=payload)
    if put_resp.status_code not in (200, 201):
        st.error(f"⚠️ GitHub API Error saving data: {put_resp.json().get('message', put_resp.text)}")


def generate_next_barcode(df: pd.DataFrame) -> str:
    """Finds the largest ADE-XXXX number and returns the next one sequentially."""
    barcodes = df["Barcode #"].astype(str).str.strip()
    ade_codes = barcodes[barcodes.str.startswith("ADE-", na=False)]
    
    highest_num = 0
    for code in ade_codes:
        try:
            num_part = int(code.split("-")[1])
            if num_part > highest_num:
                highest_num = num_part
        except:
            continue
            
    return f"ADE-{(highest_num + 1):04d}"


# ============================================================
# SESSION STATE INIT
# ============================================================
if "df" not in st.session_state:
    st.session_state.df = load_data()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.title("🧪 AdeLab Inventory Hub")
page = st.sidebar.radio(
    "Navigate",
    ["📋 Inventory Master", "📸 Barcode Scanner", "🔍 Chemical Safety Details Lookup", "➕ Quick Add"],
)

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Reload from GitHub Server", use_container_width=True):
    st.session_state.df = load_data()
    st.sidebar.success("Synced with GitHub cloud storage.")

st.sidebar.caption(f"📦 Total records in database: **{len(st.session_state.df)}**")

# Developer Credit
st.sidebar.markdown("---")
st.sidebar.markdown("**Developed By Pratyush Hesi**")

# --- DATE TRACKING RADAR ---
st.sidebar.markdown("---")
st.sidebar.subheader("📅 Date Tracking Radar")

try:
    radar_df = st.session_state.df.copy()
    
    # Calculate one year ago timestamp baseline
    one_year_ago = pd.Timestamp.now() - pd.DateOffset(years=1)
    
    # Safely convert to date timestamps
    radar_df["Parsed_Date"] = pd.to_datetime(radar_df["Date received"], errors='coerce')
    
    cond_missing = radar_df["Parsed_Date"].isna()
    cond_old = radar_df["Parsed_Date"] < one_year_ago
    
    # Isolate master pools
    missing_master = radar_df[cond_missing]
    old_master = radar_df[cond_old]
    total_flagged = len(missing_master) + len(old_master)
    
    if total_flagged > 0:
        st.sidebar.warning(f"⚠️ {total_flagged} items need review")
        
        # --- SMART WORKFLOW UPGRADE: DYNAMIC LOCATION AUDIT FILTER ---
        # Gather clean, alphabetical lists of storage areas where flagged items sit
        flagged_pool = radar_df[cond_missing | cond_old]
        unique_locations = sorted(list(set(flagged_pool["Location"].astype(str).str.strip())))
        if "" in unique_locations: 
            unique_locations.remove("")
        
        location_options = ["🔍 All Lab Locations"] + unique_locations
        selected_audit_loc = st.sidebar.selectbox(
            "Filter Audit by Cabinet/Bin:", 
            location_options, 
            key="radar_location_filter"
        )
        
        # Apply the layout location filter if they don't want to see "All"
        if selected_audit_loc != "🔍 All Lab Locations":
            missing_display = missing_master[missing_master["Location"].astype(str).str.strip() == selected_audit_loc]
            old_display = old_master[old_master["Location"].astype(str).str.strip() == selected_audit_loc]
        else:
            missing_display = missing_master
            old_display = old_master

        # --- COMPACT TABBED INTERFACE ---
        with st.sidebar.expander("📋 View Action Items List", expanded=False):
            tab_missing, tab_old = st.tabs([
                f"❌ Missing ({len(missing_display)})", 
                f"⏳ Expired ({len(old_display)})"
            ])
            
            with tab_missing:
                if missing_display.empty:
                    st.write("Clean slate here! 🎉")
                else:
                    # Render with small caption font and cap loop iterations at 100 for site performance
                    for _, row in missing_display.head(100).iterrows():
                        mat = str(row["Material"]).strip() or "(Unnamed)"
                        bc = str(row["Barcode #"]).strip() or "No Barcode"
                        st.caption(f"• **{mat}** `{bc}`")
                    
                    if len(missing_display) > 100:
                        st.caption(f"*...and {len(missing_display) - 100} more items below tracking limits.*")
                        
            with tab_old:
                if old_display.empty:
                    st.write("No expired items here! 👍")
                else:
                    for _, row in old_display.head(100).iterrows():
                        mat = str(row["Material"]).strip() or "(Unnamed)"
                        bc = str(row["Barcode #"]).strip() or "No Barcode"
                        date_received_str = row["Parsed_Date"].strftime('%Y-%m-%d')
                        st.caption(f"• **{mat}** `{bc}` ({date_received_str})")
                        
                    if len(old_display) > 100:
                        st.caption(f"*...and {len(old_display) - 100} more items below tracking limits.*")
    else:
        st.sidebar.success("✅ All stock dates are recent and logged.")

except Exception as radar_err:
    st.sidebar.error(f"⚠️ Date tracking radar delay: {radar_err}")
# ============================================================
# PAGE 1 — INVENTORY MASTER
# ============================================================
if page == "📋 Inventory Master":
    st.title("📋 Inventory Master")
    st.caption("Search, sort, edit cells directly, or generate missing sequential barcode tracking numbers below.")

    master_df = st.session_state.df.copy()

    # --- AUTOMATIC MASS LEGACY BARCODE GENERATION BUTTON ---
    blanks_mask = (master_df["Barcode #"].astype(str).str.strip() == "") | (master_df["Barcode #"].isna())
    num_blanks = blanks_mask.sum()

    if num_blanks > 0:
        st.info(f"💡 Found **{num_blanks}** chemicals without an assigned barcode identification number.")
        if st.button("⚡ Automatically Generate Missing Barcodes for Legacy Stock", type="secondary"):
            current_next_num = 1
            
            # Find current highest barcode baseline if any exist
            barcodes = master_df["Barcode #"].astype(str).str.strip()
            ade_codes = barcodes[barcodes.str.startswith("ADE-", na=False)]
            for code in ade_codes:
                try:
                    num_part = int(code.split("-")[1])
                    if num_part >= current_next_num:
                        current_next_num = num_part + 1
                except:
                    continue

            # Assign sequentially to blanks
            for idx in master_df[blanks_mask].index:
                master_df.loc[idx, "Barcode #"] = f"ADE-{current_next_num:04d}"
                current_next_num += 1

            st.session_state.df = master_df
            save_data(master_df)
            st.success(f"🎉 Successfully generated and saved {num_blanks} barcodes (starting at ADE-{current_next_num - num_blanks:04d})!")
            st.rerun()

    # --- COMBINED SEARCH & SORT CONTROL PANEL ---
    col_search, col_sort = st.columns([2, 1])
    
    with col_search:
        search_query = st.text_input("🔍 Search by Barcode #, Material, Location, or CAS #")
        
    with col_sort:
        sort_col = st.selectbox("Sort database by:", master_df.columns, index=0)
        sort_order = st.radio("Order Direction:", ["Ascending 🔼", "Descending 🔽"], horizontal=True)

    # 1. Apply Search Filter First
    if search_query.strip():
        q = search_query.strip()
        mask = (
            master_df["Barcode #"].astype(str).str.contains(q, case=False, na=False)
            | master_df["Material"].astype(str).str.contains(q, case=False, na=False)
            | master_df["Location"].astype(str).str.contains(q, case=False, na=False)
            | master_df["CAS #"].astype(str).str.contains(q, case=False, na=False)
        )
        processed_df = master_df[mask]
    else:
        processed_df = master_df

    # 2. Apply Sort Ordering Second (Pandas preserves original structural indexes)
    is_ascending = True if "Ascending" in sort_order else False
    try:
        processed_df = processed_df.sort_values(by=sort_col, ascending=is_ascending, na_position='last')
    except Exception as sort_err:
        st.warning(f"⚠️ Could not sort on '{sort_col}' due to mixed cell values. Showing default layout.")

    # 3. Render Data Editor with filtered and sorted results
    edited_df = st.data_editor(
        processed_df, 
        num_rows="dynamic", 
        use_container_width=True, 
        height=520, 
        key="inventory_editor",
        hide_index=True
    )

    # --- EXPORTS & SAVE ACTION BAR ---
    col_dl_csv, _ = st.columns([1, 2])
    with col_dl_csv:
        st.download_button(
            label="💾 Download Current View as CSV",
            data=processed_df.to_csv(index=False).encode('utf-8'),
            file_name="AdeLab_Inventory_Export.csv",
            mime="text/csv",
            use_container_width=True
        )

    if st.button("💾 Save Table Changes", type="primary"):
        processed_indices = list(processed_df.index)
        edited_indices = list(edited_df.index)

        existing_edited = [i for i in edited_indices if i in processed_indices]
        new_rows_idx = [i for i in edited_indices if i not in processed_indices]
        deleted_idx = [i for i in processed_indices if i not in edited_indices]

        updated_master = master_df.copy()

        for idx in existing_edited:
            updated_master.loc[idx] = edited_df.loc[idx]

        if deleted_idx:
            updated_master = updated_master.drop(index=deleted_idx, errors="ignore")

        if new_rows_idx:
            new_rows = edited_df.loc[new_rows_idx].copy()
            start_id = (updated_master.index.max() + 1) if len(updated_master) > 0 else 0
            new_rows.index = range(start_id, start_id + len(new_rows))
            updated_master = pd.concat([updated_master, new_rows])

        updated_master = updated_master[COLUMNS]
        
        non_empty_barcodes = updated_master["Barcode #"].astype(str).str.strip()
        non_empty_barcodes = non_empty_barcodes[non_empty_barcodes != ""]
        
        if non_empty_barcodes.duplicated().any():
            st.error("❌ Data Corruption Prevented: Duplicate barcode entries detected. Numbers must remain unique.")
        else:
            st.session_state.df = updated_master
            save_data(updated_master)
            st.success("✅ Changes successfully pushed and synced with GitHub database!")
            st.rerun()
# ============================================================
# PAGE 2 — BARCODE SCANNER (1D & QR)
# ============================================================
elif page == "📸 Barcode Scanner":
    st.title("📸 1D Barcode Verification")
    st.caption(
        "Optimized for 1D barcodes: Code128, Code39, EAN-13, UPC, etc. "
        "QR codes are ignored."
    )

    if "Barcode #" not in st.session_state.df.columns:
        st.error(
            "❌ The loaded database does not have a 'Barcode #' column. "
            "Fix COLUMNS so it exactly matches the CSV header, then reload."
        )
        st.stop()

    if not SCANNER_DEPENDENCIES_AVAILABLE:
        st.error(
            "❌ Barcode scanner dependencies are missing. "
            "Install `opencv-python-headless` and `pyzbar`, "
            "and ensure `packages.txt` contains `libzbar0`. "
            f"Details: {SCANNER_IMPORT_ERROR}"
        )

    image_bytes = None
    scanned_code = ""
    scan_debug = ""

    col_cam, col_manual = st.columns([2, 1])

    with col_cam:
        camera_image = st.camera_input("Take a photo of the 1D barcode label")

        uploaded_image = st.file_uploader(
            "Or upload a barcode image",
            type=["png", "jpg", "jpeg"],
        )

        if camera_image:
            image_bytes = camera_image.getvalue()
        elif uploaded_image:
            image_bytes = uploaded_image.getvalue()

    with col_manual:
        manual_code = st.text_input(
            "Manual barcode fallback",
            placeholder="ADE-0004",
            key="manual_barcode_input",
        )

        if manual_code.strip():
            scanned_code = normalize_scanned_barcode(manual_code)
            scan_debug = "manual entry"

    if image_bytes and not scanned_code:
        with st.spinner("Decoding 1D barcode..."):
            scanned_code, scan_debug = decode_1d_barcode_from_bytes(image_bytes)

    if image_bytes and not manual_code.strip():
        if scanned_code:
            st.success(f"🎯 Scanned: **{scanned_code}** ({scan_debug})")
        else:
            st.warning(scan_debug)

    with st.expander("🛠 Scanner diagnostics", expanded=False):
        st.write("Scanner dependencies available:", SCANNER_DEPENDENCIES_AVAILABLE)

        if SCANNER_IMPORT_ERROR:
            st.exception(SCANNER_IMPORT_ERROR)

        st.write("Last scan debug:", scan_debug or "No scan attempted yet.")

    if scanned_code:
        clean_code = normalize_scanned_barcode(scanned_code)

        if not clean_code:
            st.warning("Scanned value was empty. Try again.")

        else:
            master_df = st.session_state.df

            barcode_series = (
                master_df["Barcode #"]
                .astype(str)
                .str.strip()
                .str.upper()
            )

            # Exact match first.
            match = master_df[barcode_series == clean_code]

            # If someone scans only the numeric part, try ADE-####.
            if match.empty and clean_code.isdigit():
                guessed_code = f"ADE-{clean_code.zfill(4)}"
                match = master_df[barcode_series == guessed_code]

                if not match.empty:
                    clean_code = guessed_code

            # Fallback substring match for ADE codes.
            if match.empty and clean_code.startswith("ADE-"):
                match = master_df[
                    barcode_series.str.contains(
                        re.escape(clean_code),
                        na=False,
                        regex=True,
                    )
                ]

            if match.empty:
                st.error(f"❌ Barcode `{clean_code}` was not found in the inventory.")

            else:
                if len(match) > 1:
                    st.warning(
                        f"⚠️ {len(match)} records match `{clean_code}`. "
                        "Barcodes should be unique. Showing the first match only."
                    )

                row_idx = match.index[0]
                item = match.iloc[0]

                with st.container(border=True):
                    material_name = str(item.get("Material", "")).strip()
                    if not material_name:
                        material_name = "(Unnamed material)"

                    st.subheader(f"🧪 {material_name}")

                    c1, c2 = st.columns(2)

                    with c1:
                        st.write(f"**Barcode #:** {item.get('Barcode #', '')}")
                        st.write(f"**Location:** {item.get('Location', '')}")
                        st.write(f"**Storage device:** {item.get('Storage device', '')}")
                        st.write(f"**Lot #:** {item.get('Lot #', '')}")

                    with c2:
                        st.write(f"**Current Qty:** {item.get('Qty', '')}")
                        st.write(f"**CAS #:** {item.get('CAS #', '')}")
                        st.write(f"**Physical state:** {item.get('Physical state', '')}")
                        st.write(f"**Date received:** {item.get('Date received', '')}")

                b1, b2, b3 = st.columns(3)

                with b1:
                    if st.button(
                        "📦 Confirm Present (Qty = 1)",
                        type="primary",
                        use_container_width=True,
                        key=f"present_{row_idx}",
                    ):
                        st.session_state.df.loc[row_idx, "Qty"] = "1"
                        save_data(st.session_state.df)
                        st.session_state.pop("manual_barcode_input", None)
                        st.success("Saved Qty = 1 to GitHub.")
                        st.rerun()

                with b2:
                    if st.button(
                        "⚠️ Mark Empty (Qty = 0)",
                        use_container_width=True,
                        key=f"empty_{row_idx}",
                    ):
                        st.session_state.df.loc[row_idx, "Qty"] = "0"
                        save_data(st.session_state.df)
                        st.session_state.pop("manual_barcode_input", None)
                        st.success("Saved Qty = 0 to GitHub.")
                        st.rerun()

                with b3:
                    current_qty_raw = str(item.get("Qty", "")).strip()

                    try:
                        current_qty_value = float(current_qty_raw)
                    except Exception:
                        current_qty_value = 1.0

                    new_qty = st.number_input(
                        "Custom Qty",
                        min_value=0.0,
                        value=current_qty_value,
                        step=1.0,
                        format="%.2f",
                        key=f"custom_qty_{row_idx}",
                    )

                    if st.button(
                        "💾 Save Custom Qty",
                        use_container_width=True,
                        key=f"save_custom_qty_{row_idx}",
                    ):
                        if float(new_qty).is_integer():
                            qty_to_save = str(int(new_qty))
                        else:
                            qty_to_save = str(new_qty)

                        st.session_state.df.loc[row_idx, "Qty"] = qty_to_save
                        save_data(st.session_state.df)
                        st.session_state.pop("manual_barcode_input", None)
                        st.success(f"Saved Qty = {qty_to_save} to GitHub.")
                        st.rerun()
# ============================================================
# PAGE 3 — Chemical Safety Details Lookup
# ============================================================
elif page == "🔍 Chemical Safety Details Lookup":
    st.title("🔍 Chemical Safety Details Lookup")
    search_query = st.text_input(
        "Search Chemical Safety Records", 
        placeholder="Search by Chemical Name / Material, CAS #, Barcode #, or Location..."
    )

    if search_query.strip():
        q = search_query.strip()
        df = st.session_state.df

        # Flexible search across Material Name, CAS #, Barcode, Location, and Remarks
        mask = (
            df["Material"].astype(str).str.contains(q, case=False, na=False, regex=False)
            | df["CAS #"].astype(str).str.contains(q, case=False, na=False, regex=False)
            | df["Barcode #"].astype(str).str.contains(q, case=False, na=False, regex=False)
            | df["Location"].astype(str).str.contains(q, case=False, na=False, regex=False)
            | df["Remarks"].astype(str).str.contains(q, case=False, na=False, regex=False)
        )
        results = df[mask]

        if len(results) == 0:
            st.warning(f"No inventory records found matching '{q}'.")
        else:
            st.success(f"Found {len(results)} matching record(s).")
            for idx, row in results.iterrows():
                with st.container(border=True):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.subheader(row["Material"] if str(row["Material"]).strip() else "(Unnamed material)")
                        st.write(f"**Barcode #:** {row['Barcode #'] or '—'}")
                        st.write(f"**CAS #:** {row['CAS #'] or '—'}")
                        st.write(f"**Physical State:** {row['Physical state'] or '—'}")
                        st.write(f"**Location:** {row['Location'] or '—'}")
                        st.write(f"**Storage Device:** {row['Storage device'] or '—'}")
                        if str(row["Remarks"]).strip():
                            st.write(f"**Remarks:** {row['Remarks']}")

                    with col2:
                        # Extract CAS number first (handles comma-separated entries if present)
                        cas_raw = str(row["CAS #"]).strip()
                        first_cas = cas_raw.split(",")[0].strip() if cas_raw and cas_raw.lower() != "nan" else ""

                        # Determine the query target for PubChem
                        if first_cas:
                            pubchem_query = first_cas
                            btn_label = f"🔗 View on PubChem (CAS: {first_cas})"
                        elif str(row["Material"]).strip():
                            pubchem_query = str(row["Material"]).strip()
                            btn_label = f"🔗 View on PubChem ({pubchem_query})"
                        else:
                            pubchem_query = q
                            btn_label = f"🔗 Search on PubChem ({q})"

                        st.link_button(
                            btn_label,
                            f"https://pubchem.ncbi.nlm.nih.gov/#query={pubchem_query}",
                            use_container_width=True
                        )

                    # Automated hazard flags based on location keywords
                    loc = str(row["Location"]).lower()
                    if "flammable" in loc:
                        st.error("🔥 **FLAMMABLE HAZARD** — stored in a flammables cabinet. Keep away from ignition sources.")
                    if "acid" in loc:
                        st.warning("🧪 **ACID HAZARD** — stored in the acid cabinet. Use PPE and separate from bases/oxidizers.")
                    if "base" in loc:
                        st.warning("⚠️ **BASE / CAUSTIC HAZARD** — stored in the base cabinet. Separate from acids.")
    else:
        st.info("Enter a Chemical Name, CAS #, Barcode, or Location above to look up safety records.")
# ============================================================
# PAGE 4 — QUICK ADD (AUTOMATED GENERATION)
# ============================================================
elif page == "➕ Quick Add":
    st.title("➕ Quick Add")
    st.caption("The database automatically calculates and reserves the next sequential barcode tracking key for this new entry.")

    # Calculate what the barcode will be ahead of form submission
    next_up_barcode = generate_next_barcode(st.session_state.df)

    with st.form("quick_add_form", clear_on_submit=True):
        col1, col2 = st.columns(2)

        with col1:
            # Locked display so user knows the ID beforehand
            st.info(f"🏷️ Assigned Barcode ID Sequence: **{next_up_barcode}**")
            material = st.text_input("Material Name *", placeholder="e.g. Acetone")
            remarks = st.text_input("Remarks / Notes")

            location_choice = st.selectbox("Location Setup", LOCATION_PRESETS)
            location_other = st.text_input("Custom location name") if location_choice == "Other (type below)" else ""

            lot_number = st.text_input("Lot #")
            cas_number = st.text_input("CAS #")
            container_size = st.number_input("Container size", min_value=0.0, step=1.0, format="%.2f")

        with col2:
            unit_choice = st.selectbox("Unit of measure", UNIT_PRESETS)
            unit_other = st.text_input("Custom unit type") if unit_choice == "Other (type below)" else ""

            state_choice = st.selectbox("Physical state", STATE_PRESETS)
            state_other = st.text_input("Custom physical state") if state_choice == "Other (type below)" else ""

            storage_device = st.text_input("Storage device package")
            date_received_input = st.date_input("Date received", value=date.today())
            date_unknown = st.checkbox("Unknown reception timeline (save as 'NA')")
            qty = st.number_input("Starting Quantity", min_value=0.0, step=1.0, format="%.2f")

        submitted = st.form_submit_button("➕ Add to Cloud Inventory", type="primary", use_container_width=True)

        if submitted:
            if not material.strip():
                st.error("❌ Material name is required.")
            else:
                # Re-calculate inside submission block to avoid race condition anomalies
                final_barcode = generate_next_barcode(st.session_state.df)

                new_row = {
                    "Barcode #": final_barcode,
                    "Material": material.strip(),
                    "Remarks": remarks.strip(),
                    "Location": location_other.strip() if location_choice == "Other (type below)" else location_choice,
                    "Lot #": lot_number.strip(),
                    "CAS #": cas_number.strip(),
                    "Container size": str(container_size),
                    "Unit of measure": unit_other.strip() if unit_choice == "Other (type below)" else unit_choice,
                    "Physical state": state_other.strip() if state_choice == "Other (type below)" else state_choice,
                    "Storage device": storage_device.strip(),
                    "Date received": "NA" if date_unknown else date_received_input.strftime("%Y-%m-%d"),
                    "Qty": str(qty),
                }

                master_df = st.session_state.df
                new_idx = (master_df.index.max() + 1) if len(master_df) > 0 else 0
                new_row_df = pd.DataFrame([new_row], index=[new_idx])
                updated_master = pd.concat([master_df, new_row_df])[COLUMNS]

                st.session_state.df = updated_master
                save_data(updated_master)

                st.success(f"✅ '{material}' successfully assigned to ID {final_barcode} and pushed to GitHub cloud storage!")
                st.rerun()
