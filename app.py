from pathlib import Path
from io import BytesIO
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="Airbnb Predictive App",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#FF2B70"
DARK = "#102D4D"

CLASSIFIER_PATH = Path("models/summer_availability_classifier.joblib")
REGRESSOR_PATH = Path("models/nightly_price_regressor.joblib")
METADATA_PATH = Path("models/model_metadata.json")

st.markdown(
    f"""
    <style>
    .stApp {{ background: #FFFFFF; }}
    [data-testid="stSidebar"] {{
        background: #F0F2F6;
        border-right: 1px solid #E5E7EB;
    }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.2rem; }}
    .block-container {{ padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1500px; }}
    h1, h2, h3 {{ color: #20232B; font-weight: 600; }}
    [data-testid="stMetricLabel"] {{ color: {ACCENT}; font-weight: 650; }}
    [data-testid="stExpander"] {{
        border: 0; border-bottom: 1px solid #E5E7EB; border-radius: 0;
    }}
    .stButton > button, .stDownloadButton > button {{
        background: {ACCENT}; color: white; border: 0; border-radius: 5px;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        background: #E91E63; color: white; border: 0;
    }}
    hr {{ border-color: #E5E7EB; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# 2. DATA FILES AND SNAPSHOT LOADING

def find_file(candidates):
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    return None


LISTINGS_PATH = find_file([
    "data/listings.csv.gz", "data/listings.csv",
    "listings.csv.gz", "listings.csv",
    "listings(1).csv.gz", "listings(1).csv",
])
CALENDAR_PATH = find_file([
    "data/calendar.csv.gz", "data/calendar.csv",
    "calendar.csv.gz", "calendar.csv", "calendar(1).csv.gz",
])

# A fresh session starts with the project's bundled CSVs. Uploaded files only
# replace them after the user explicitly imports a new pair of datasets.
for _session_key in [
    "imported_listings_bytes", "imported_listings_name",
    "imported_calendar_bytes", "imported_calendar_name",
    "imported_country", "imported_city",
]:
    st.session_state.setdefault(_session_key, None)


def detect_dataset_location(dataframe):
    """Detect location only from explicit listing metadata; never trust manual text."""
    def most_common_value(candidates):
        for column in candidates:
            if column in dataframe.columns:
                values = dataframe[column].dropna().astype("string").str.strip()
                values = values[values.ne("") & values.str.lower().ne("nan")]
                if not values.empty:
                    return str(values.value_counts().index[0])
        return None

    country = most_common_value(["country", "country_name", "country_code"])
    city = most_common_value(["city", "market", "municipality", "town"])

    # Convert common ISO country codes to readable names when supplied.
    country_codes = {
        "au": "Australia", "aus": "Australia",
        "nl": "Netherlands", "nld": "Netherlands",
        "us": "United States", "usa": "United States",
        "gb": "United Kingdom", "gbr": "United Kingdom",
        "fr": "France", "de": "Germany", "es": "Spain",
        "it": "Italy", "pt": "Portugal", "ca": "Canada",
        "nz": "New Zealand", "jp": "Japan", "ph": "Philippines",
    }
    if country:
        country = country_codes.get(country.strip().casefold(), country)
    return country, city


# 2A. SIDEBAR NAVIGATION + CSV IMPORT
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:4px 0 12px 0;">
            <div style="font-size:32px;font-weight:750;color:{DARK};line-height:1.1;">ITFE3 Final</div>
            <div style="font-size:25px;font-weight:750;color:{ACCENT};line-height:1.1;">3A Group 4</div>
            <div style="font-size:11px;color:#555;margin-top:8px;">SUMMER AVAILABILITY PREDICTION</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("### Navigation")
    page = st.segmented_control(
        "Navigate",
        options=["Dashboard", "ML Prediction", "Property Recommendations", "Import CSV"],
        default="Dashboard",
        label_visibility="collapsed",
    )

if page == "Import CSV":
    st.title("Import datasets")
    st.caption(
        "Upload a listings file and its matching calendar file to update the data "
        "used throughout the app."
    )

    # Keep the import page visually organized without changing its data workflow.
    st.markdown(
        """
        <style>
        .import-step {
            background: #F7F8FA;
            border: 1px solid #E6E8EC;
            border-radius: 12px;
            padding: 16px 18px;
            min-height: 112px;
        }
        .import-step-number {
            color: #FF2B70;
            font-size: 12px;
            font-weight: 750;
            letter-spacing: .08em;
            text-transform: uppercase;
            margin-bottom: 6px;
        }
        .import-step-title {
            color: #172B4D;
            font-size: 17px;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .import-step-copy {
            color: #596579;
            font-size: 13px;
            line-height: 1.45;
        }
        .import-section-label {
            color: #172B4D;
            font-size: 18px;
            font-weight: 700;
            margin: 8px 0 4px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    step_cols = st.columns(3)
    step_content = [
        ("STEP 01", "Upload files", "Choose the listings CSV and matching calendar CSV."),
        ("STEP 02", "Set location", "Select the country and city represented by the files."),
        ("STEP 03", "Import", "The app checks required columns before activating the datasets."),
    ]
    for col, (number, title, copy) in zip(step_cols, step_content):
        with col:
            st.markdown(
                f"""
                <div class="import-step">
                    <div class="import-step-number">{number}</div>
                    <div class="import-step-title">{title}</div>
                    <div class="import-step-copy">{copy}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")
    st.markdown('<div class="import-section-label">1. Upload your CSV files</div>', unsafe_allow_html=True)
    listings_col, calendar_col = st.columns(2, gap="large")

    with listings_col:
        st.markdown("**Listings dataset**")
        st.caption("Listing details and the nightly price target.")
        uploaded_listings = st.file_uploader(
            "Choose listings CSV",
            type=["csv", "gz"],
            help="Upload listings.csv or listings.csv.gz.",
            key="import_listings_csv",
        )
        st.caption("Required columns: `id`, `price`")

    with calendar_col:
        st.markdown("**Calendar dataset**")
        st.caption("Daily availability records used to construct the seasonal target.")
        uploaded_calendar = st.file_uploader(
            "Choose calendar CSV",
            type=["csv", "gz"],
            help="Upload calendar.csv or calendar.csv.gz.",
            key="import_calendar_csv",
        )
        st.caption("Required columns: `listing_id`, `date`, `available`")

    with st.expander("Why are these columns required?", expanded=False):
        req_left, req_right = st.columns(2, gap="large")
        with req_left:
            st.markdown("**Listings CSV**")
            st.code("id, price", language="text")
            st.markdown(
                "- `id` matches each listing to its calendar records.\n"
                "- `price` is the nightly-price regression target.\n"
                "- Missing or invalid prices exclude a row from regression only.\n"
                "- Other listing attributes are optional at upload time; missing model "
                "inputs are aligned to the saved model schema and handled by its "
                "preprocessing pipeline."
            )
        with req_right:
            st.markdown("**Calendar CSV**")
            st.code("listing_id, date, available", language="text")
            st.markdown(
                "- `listing_id` must match listings `id`.\n"
                "- `date` determines whether an observation is in summer or non-summer.\n"
                "- `available` must contain interpretable true/false values, such as "
                "`t/f` or `true/false`.\n"
                "- `summer_concentrated` is generated by the app; do not add it manually."
            )

    st.markdown('<div class="import-section-label">2. Choose the dataset location</div>', unsafe_allow_html=True)
    st.caption(
        "Select the country first, then choose a city within that country. "
        "Make sure these selections match the uploaded listings."
    )

    # Global country/city reference data (independent of the uploaded CSV).
    # The user chooses a country first; then only that country's cities appear.
    @st.cache_data(show_spinner=False)
    def load_global_location_options():
        from countrystatecity_countries import get_countries

        def read_field(item, *names):
            for name in names:
                value = getattr(item, name, None)
                if value is not None:
                    return value
                if isinstance(item, dict) and item.get(name) is not None:
                    return item[name]
            return None

        countries = get_countries()
        country_lookup = {}
        for country in countries:
            country_name = read_field(country, "name")
            country_code = read_field(country, "iso2", "iso_code", "code")
            if country_name and country_code:
                country_lookup[str(country_name)] = str(country_code)

        country_names = sorted(country_lookup, key=str.casefold)
        return country_names, country_lookup

    @st.cache_data(show_spinner="Loading cities for the selected country...")
    def load_cities_for_country(country_code):
        from countrystatecity_countries import (
            get_states_of_country,
            get_cities_of_state,
        )

        def read_field(item, *names):
            for name in names:
                value = getattr(item, name, None)
                if value is not None:
                    return value
                if isinstance(item, dict) and item.get(name) is not None:
                    return item[name]
            return None

        states = get_states_of_country(country_code)
        city_names = set()
        for state in states:
            state_code = read_field(state, "iso2", "state_code", "code")
            if not state_code:
                continue
            for city in get_cities_of_state(country_code, str(state_code)):
                city_name = read_field(city, "name")
                if city_name:
                    city_names.add(str(city_name).strip())
        return sorted(city_names, key=str.casefold)

    selected_country = None
    selected_city = None
    try:
        country_options, country_lookup = load_global_location_options()
        if not country_options:
            raise ValueError("The location database returned no countries.")

        default_country = "Australia" if "Australia" in country_options else country_options[0]
        location_left, location_right = st.columns(2, gap="large")
        with location_left:
            selected_country = st.selectbox(
                "Country",
                options=country_options,
                index=country_options.index(default_country),
                key="csv_country_select",
                help="Search for and select a country first.",
            )

        selected_country_code = country_lookup[selected_country]
        city_options = load_cities_for_country(selected_country_code)
        with location_right:
            if city_options:
                default_city = (
                    "Hobart"
                    if selected_country == "Australia" and "Hobart" in city_options
                    else city_options[0]
                )
                selected_city = st.selectbox(
                    "City",
                    options=city_options,
                    index=city_options.index(default_city),
                    key=f"csv_city_select_{selected_country_code}",
                    help="Only cities belonging to the selected country are shown.",
                )
            else:
                st.warning("No cities are available for this country in the location database.")
    except Exception as location_error:
        selected_country = None
        selected_city = None
        st.error(
            "The country/city database could not be loaded. Install the "
            "`countrystatecity-countries` package and restart the app. "
            f"Details: {location_error}"
        )

    st.markdown('<div class="import-section-label">3. Review and import</div>', unsafe_allow_html=True)
    if uploaded_listings is not None and uploaded_calendar is not None:
        st.info(
            f"Files selected: **{uploaded_listings.name}** and **{uploaded_calendar.name}**"
        )
    elif uploaded_listings is not None or uploaded_calendar is not None:
        st.warning("Select both files before importing.")
    else:
        st.caption("No new files selected yet.")

    import_submitted = st.button(
        "Import datasets",
        type="primary",
        use_container_width=True,
    )

    if import_submitted:
        if uploaded_listings is None or uploaded_calendar is None:
            st.error("Please upload both the listings CSV and the calendar CSV.")
        else:
            try:
                listings_bytes = uploaded_listings.getvalue()
                calendar_bytes = uploaded_calendar.getvalue()
                listings_check = pd.read_csv(
                    BytesIO(listings_bytes),
                    compression="infer",
                    nrows=5,
                    low_memory=False,
                )
                missing_listings = {"id", "price"} - set(listings_check.columns)
                if missing_listings:
                    raise ValueError(
                        "The listings CSV is missing pipeline-required columns: "
                        + ", ".join(sorted(missing_listings))
                    )

                calendar_check = pd.read_csv(
                    BytesIO(calendar_bytes),
                    compression="infer",
                    usecols=lambda c: c in {"listing_id", "date", "available"},
                    nrows=5,
                    low_memory=False,
                )
                missing_calendar = {"listing_id", "date", "available"} - set(calendar_check.columns)
                if missing_calendar:
                    raise ValueError(
                        "The calendar CSV is missing: " + ", ".join(sorted(missing_calendar))
                    )

                if not selected_country or not selected_city:
                    raise ValueError(
                        "Please select both a country and a city that accurately "
                        "match the uploaded listings dataset."
                    )

                st.session_state["imported_listings_bytes"] = listings_bytes
                st.session_state["imported_listings_name"] = uploaded_listings.name
                st.session_state["imported_calendar_bytes"] = calendar_bytes
                st.session_state["imported_calendar_name"] = uploaded_calendar.name
                st.session_state["imported_country"] = selected_country
                st.session_state["imported_city"] = selected_city
                st.success("Both datasets passed the basic column checks. Applying them now...")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not import these files: {exc}")

    if st.session_state.get("imported_listings_bytes") is not None:
        st.divider()
        st.markdown("**Currently active imported datasets**")
        st.success(
            f"{st.session_state.get('imported_listings_name', 'listings CSV')}  ·  "
            f"{st.session_state.get('imported_calendar_name', 'calendar CSV')}"
        )
        if st.button("Remove imported datasets and use project files", use_container_width=True):
            for key in [
                "imported_listings_bytes", "imported_listings_name",
                "imported_calendar_bytes", "imported_calendar_name",
                "imported_country", "imported_city",
            ]:
                st.session_state.pop(key, None)
            st.rerun()

@st.cache_data(show_spinner="Loading Airbnb listings...")
def read_listings(path_or_name, file_bytes=None):
    source = BytesIO(file_bytes) if file_bytes is not None else path_or_name
    df = pd.read_csv(source, compression="infer", low_memory=False)
    if "id" not in df.columns:
        raise ValueError("The listings file must contain an 'id' column.")
    df["id"] = df["id"].astype("string")
    return df


@st.cache_data(show_spinner="Loading Airbnb calendar...")
def read_calendar(path_or_name, file_bytes=None):
    source = BytesIO(file_bytes) if file_bytes is not None else path_or_name
    required_columns = {"listing_id", "date", "available"}
    df = pd.read_csv(
        source, compression="infer",
        usecols=lambda column: column in required_columns,
        low_memory=False,
    )

    required = {"listing_id", "date", "available"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            "Calendar file is missing: " + ", ".join(sorted(missing))
        )

    df["listing_id"] = df["listing_id"].astype("string")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    availability_map = {
        "t": True, "true": True, "1": True,
        "f": False, "false": False, "0": False,
    }
    df["available_bool"] = (
        df["available"].astype("string").str.strip().str.lower()
        .map(availability_map)
    )
    return df.dropna(subset=["listing_id", "date", "available_bool"]).copy()


@st.cache_data(show_spinner="Calculating calendar availability labels...")
def make_availability_labels(_calendar_df, snapshot_cache_key):
    """
    Reproduce the pipeline's calendar target rule:
    exactly 90 observed summer dates and 275 observed non-summer dates;
    summer rate >= non-summer rate + 0.20.
    """
    df = _calendar_df[["listing_id", "date", "available_bool"]].copy()
    df = df.dropna(subset=["listing_id", "date", "available_bool"])
    # Calendar target construction counts distinct listing/date observations.
    df = df.drop_duplicates(["listing_id", "date"])
    df["season"] = np.where(
        df["date"].dt.month.isin([12, 1, 2]), "summer", "non_summer"
    )

    summary = (
        df.groupby(["listing_id", "season"], observed=True)
        .agg(
            available_days=("available_bool", "sum"),
            observed_days=("date", "nunique"),
        )
        .reset_index()
        .pivot(index="listing_id", columns="season",
               values=["available_days", "observed_days"])
    )
    summary.columns = [
        f"{metric}_{season}" for metric, season in summary.columns
    ]
    summary = summary.reset_index()

    required = [
        "available_days_summer", "observed_days_summer",
        "available_days_non_summer", "observed_days_non_summer",
    ]
    for col in required:
        if col not in summary:
            summary[col] = np.nan

    summary["summer_rate"] = (
        summary["available_days_summer"] / summary["observed_days_summer"]
    )
    summary["non_summer_rate"] = (
        summary["available_days_non_summer"]
        / summary["observed_days_non_summer"]
    )

    full_coverage = (
        summary["observed_days_summer"].eq(90)
        & summary["observed_days_non_summer"].eq(275)
    )
    summary["summer_concentrated"] = np.where(
        full_coverage,
        (
            summary["summer_rate"]
            >= summary["non_summer_rate"] + 0.20
        ).astype("int8"),
        np.nan,
    )
    summary["availability_classification"] = summary[
        "summer_concentrated"
    ].map({
        1.0: "Summer-concentrated availability",
        0.0: "Not summer-concentrated",
    })
    return summary


try:
    imported_listings_bytes = st.session_state.get("imported_listings_bytes")
    if imported_listings_bytes is not None:
        listings_bytes = imported_listings_bytes
        listings_name = st.session_state.get("imported_listings_name", "uploaded listings CSV")
        listings = read_listings(listings_name, listings_bytes)
        listings_source = listings_name
        listings_cache_key = hashlib.sha256(listings_bytes).hexdigest()
    elif LISTINGS_PATH is not None:
        listings = read_listings(str(LISTINGS_PATH))
        listings_source = str(LISTINGS_PATH)
        listings_cache_key = str(LISTINGS_PATH.stat().st_mtime_ns)
    else:
        st.error(
            "No listings dataset found. Upload a listings CSV or place "
            "listings.csv(.gz) in the project's data/ folder."
        )
        st.stop()

    imported_calendar_bytes = st.session_state.get("imported_calendar_bytes")
    if imported_calendar_bytes is not None:
        calendar_bytes = imported_calendar_bytes
        calendar_name = st.session_state.get("imported_calendar_name", "uploaded calendar CSV")
        calendar = read_calendar(calendar_name, calendar_bytes)
        calendar_source = calendar_name
        calendar_cache_key = hashlib.sha256(calendar_bytes).hexdigest()
    elif CALENDAR_PATH is not None:
        calendar = read_calendar(str(CALENDAR_PATH))
        calendar_source = str(CALENDAR_PATH)
        calendar_cache_key = str(CALENDAR_PATH.stat().st_mtime_ns)
    else:
        st.error(
            "No calendar dataset found. Upload a calendar CSV or place "
            "calendar.csv(.gz) in the project's data/ folder."
        )
        st.stop()

    snapshot_key = f"{listings_cache_key}-{calendar_cache_key}"

    if listings.empty or calendar.empty:
        st.error("The listings or calendar dataset is empty.")
        st.stop()

    availability = make_availability_labels(calendar, calendar_cache_key)

    @st.cache_data(show_spinner="Preparing listing dataset...")
    def cached_listing_merge(_listings, _availability, cache_key):
        merged = _listings.merge(
            _availability, left_on="id", right_on="listing_id",
            how="left", validate="one_to_one"
        )
        return merged.drop(columns=["listing_id"], errors="ignore")

    properties = cached_listing_merge(listings, availability, snapshot_key)

except Exception as exc:
    st.error(f"Unable to load/process the datasets: {exc}")
    st.stop()

calendar_min = calendar["date"].min()
calendar_max = calendar["date"].max()
calendar_days = calendar["date"].nunique()
listing_count = listings["id"].nunique()


def derive_dataset_context(listings_df, calendar_df):
    """Use the import-page location selection and actual calendar date coverage."""
    detected_country, detected_city = detect_dataset_location(listings_df)
    selected_country = st.session_state.get("imported_country") or detected_country
    selected_city = st.session_state.get("imported_city") or detected_city

    # The bundled project dataset is Tasmania, Australia. Use this as the
    # first-run default when no location metadata is present in its CSV files.
    # Imported datasets continue to use their explicitly selected/detected location.
    using_project_dataset = st.session_state.get("imported_listings_bytes") is None
    if using_project_dataset:
        selected_country = selected_country or "Australia"
        selected_city = selected_city or "Tasmania"

    location_parts = [
        value for value in [selected_city, selected_country]
        if value and str(value).strip()
    ]
    location_label = ", ".join(location_parts) if location_parts else "Location not identified"

    if not calendar_df.empty:
        first_date = calendar_df["date"].min()
        last_date = calendar_df["date"].max()
        if pd.notna(first_date) and pd.notna(last_date):
            snapshot_label = (
                f"{first_date:%d %b %Y} – {last_date:%d %b %Y}"
            )
        else:
            snapshot_label = "Calendar date range unavailable"
    else:
        snapshot_label = "Calendar date range unavailable"

    return location_label, snapshot_label


DATASET_LOCATION, DATASET_SNAPSHOT = derive_dataset_context(listings, calendar)
APP_LOCATION_TITLE = (
    st.session_state.get("imported_city")
    or (DATASET_LOCATION.split(",")[0] if DATASET_LOCATION != "Location not identified" else "Airbnb")
)


# 3. PIPELINE ARTIFACT LOADING AND FEATURE PREPARATION

@st.cache_resource
def load_research_models(classifier_path, regressor_path, metadata_path,
                         classifier_mtime, regressor_mtime, metadata_mtime):
    """Load the exact fitted pipelines exported by the Modeling notebook."""
    classifier = joblib.load(classifier_path)
    regressor = joblib.load(regressor_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return classifier, regressor, metadata


def get_pipeline_numeric_columns(pipeline):
    """Read numeric/categorical column assignments from fitted ColumnTransformer."""
    preprocessor = pipeline.named_steps["preprocessor"]
    numeric_cols, categorical_cols = [], []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "numeric":
            numeric_cols.extend(list(columns))
        elif name == "categorical":
            categorical_cols.extend(list(columns))
    return numeric_cols, categorical_cols


def clean_numeric(series):
    # Same currency cleanup used in DTPREP, including "$1,250.00".
    cleaned = (
        series.astype("string")
        .str.replace(r"[^0-9.\-]", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def prepare_listing_features(raw_df, feature_names, pipeline):
    """
    Reproduce the listing-level transformations from DTPREP, then align
    the result to the exact ordered feature names saved by Modeling.
    No calendar target/audit columns are used as model predictors.
    """
    frame = raw_df.copy()

    numeric_columns = [
        "hosts_time_as_user_years", "hosts_time_as_user_months",
        "hosts_time_as_host_years", "hosts_time_as_host_months",
        "host_listings_count", "host_total_listings_count",
        "accommodates", "bathrooms", "bedrooms", "beds",
        "minimum_nights", "maximum_nights", "minimum_minimum_nights",
        "maximum_minimum_nights", "minimum_maximum_nights",
        "maximum_maximum_nights", "minimum_nights_avg_ntm",
        "maximum_nights_avg_ntm", "number_of_reviews",
        "number_of_reviews_ltm", "number_of_reviews_l30d",
        "availability_30", "availability_60", "availability_90",
        "availability_365", "availability_eoy",
        "estimated_occupancy_l365d", "estimated_revenue_l365d",
        "review_scores_rating", "review_scores_accuracy",
        "review_scores_cleanliness", "review_scores_checkin",
        "review_scores_communication", "review_scores_location",
        "review_scores_value", "calculated_host_listings_count",
        "calculated_host_listings_count_entire_homes",
        "calculated_host_listings_count_private_rooms",
        "calculated_host_listings_count_shared_rooms",
        "reviews_per_month",
    ]
    for col in numeric_columns:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

    for col in ["host_response_rate", "host_acceptance_rate"]:
        if col in frame.columns:
            values = frame[col].astype("string").str.strip()
            has_percent = values.str.contains("%", na=False)
            parsed = pd.to_numeric(
                values.str.replace("%", "", regex=False), errors="coerce"
            )
            frame[col] = parsed.where(~has_percent, parsed / 100)
            frame[col] = frame[col].where(frame[col] <= 1, frame[col] / 100)

    for col in [
        "price", "price_quote_total_price", "price_quote_price_per_night"
    ]:
        if col in frame.columns:
            frame[col] = clean_numeric(frame[col])

    for col in [
        "host_is_superhost", "host_has_profile_pic",
        "host_identity_verified", "instant_bookable", "has_availability",
    ]:
        if col in frame.columns:
            values = frame[col].astype("string").str.strip().str.lower()
            frame[col] = values.map({
                "t": "yes", "f": "no", "true": "yes", "false": "no"
            }).astype("string")

    categorical_columns = [
        "host_response_time", "host_location", "host_neighbourhood",
        "neighbourhood", "neighbourhood_cleansed",
        "neighbourhood_group_cleansed", "property_type",
        "room_type", "bathrooms_text",
    ]
    for col in categorical_columns:
        if col in frame.columns:
            frame[col] = (
                frame[col].astype("string").str.strip().str.lower()
                .replace("", pd.NA)
            )

    for col in [
        "last_scraped", "host_since", "price_quote_checkin_date",
        "price_quote_checkout_date", "calendar_updated",
        "calendar_last_scraped", "first_review", "last_review",
    ]:
        if col in frame.columns:
            frame[col] = pd.to_datetime(frame[col], errors="coerce")

    if {"first_review", "last_scraped"}.issubset(frame.columns):
        frame["review_history_years"] = (
            (frame["last_scraped"] - frame["first_review"])
            .dt.days.div(365.25).clip(lower=0)
        )

    # Use the fitted pipeline's actual type assignments. This is critical:
    # e.g. DTPREP's price feature is numeric even if the source CSV stores "$150".
    numeric_model_cols, categorical_model_cols = (
        get_pipeline_numeric_columns(pipeline)
    )
    aligned = frame.reindex(columns=feature_names).copy()

    for col in numeric_model_cols:
        if col in aligned.columns:
            # Price and other numeric fields can arrive as formatted strings.
            if col == "price":
                aligned[col] = clean_numeric(aligned[col])
            else:
                aligned[col] = pd.to_numeric(aligned[col], errors="coerce")

    for col in categorical_model_cols:
        if col in aligned.columns:
            aligned[col] = (
                aligned[col].astype("object")
                .where(aligned[col].notna(), np.nan)
            )

    # Ensure feature order is exactly the same as the notebook's X matrix.
    return aligned.loc[:, feature_names]


def run_research_predictions(raw_df, classifier, regressor, metadata):
    cls_features = metadata["classification_features"]
    reg_features = metadata["regression_features"]

    X_cls = prepare_listing_features(raw_df, cls_features, classifier)
    X_reg = prepare_listing_features(raw_df, reg_features, regressor)

    threshold = float(metadata["classification_threshold"])
    probabilities = classifier.predict_proba(X_cls)
    classes = list(classifier.classes_)
    if 1 not in classes:
        raise ValueError("Saved classifier does not contain positive class 1.")
    summer_probability = probabilities[:, classes.index(1)]
    predicted_class = (summer_probability >= threshold).astype("int8")

    predicted_price = regressor.predict(X_reg)

    result = pd.DataFrame(index=raw_df.index)
    result["pipeline_summer_probability"] = summer_probability
    result["pipeline_summer_prediction"] = predicted_class
    result["pipeline_availability_classification"] = pd.Series(
        predicted_class, index=raw_df.index
    ).map({
        1: "Summer-concentrated availability",
        0: "Not summer-concentrated",
    })
    result["pipeline_predicted_price"] = predicted_price
    return result


def load_models_if_available():
    missing = [
        str(path) for path in
        [CLASSIFIER_PATH, REGRESSOR_PATH, METADATA_PATH]
        if not path.exists()
    ]
    if missing:
        return None, None, None, missing
    classifier, regressor, metadata = load_research_models(
        str(CLASSIFIER_PATH), str(REGRESSOR_PATH), str(METADATA_PATH),
        CLASSIFIER_PATH.stat().st_mtime_ns,
        REGRESSOR_PATH.stat().st_mtime_ns,
        METADATA_PATH.stat().st_mtime_ns,
    )
    return classifier, regressor, metadata, []


try:
    research_classifier, research_regressor, model_metadata, missing_models = (
        load_models_if_available()
    )
    if not missing_models:
        prediction_cache_key = (
            snapshot_key,
            CLASSIFIER_PATH.stat().st_mtime_ns,
            REGRESSOR_PATH.stat().st_mtime_ns,
            METADATA_PATH.stat().st_mtime_ns,
        )
        @st.cache_data(show_spinner="Running research models on the listings snapshot...")
        def cached_snapshot_predictions(cache_key, _raw_df, _classifier, _regressor, _metadata):
            # The explicit key changes whenever the uploaded snapshot or any
            # exported model artifact changes. Large data/model objects are
            # excluded from Streamlit's cache hashing.
            return run_research_predictions(
                _raw_df, _classifier, _regressor, _metadata
            )

        model_results = cached_snapshot_predictions(
            prediction_cache_key, listings,
            research_classifier, research_regressor, model_metadata
        )
        properties = properties.join(model_results)
except Exception as exc:
    research_classifier = research_regressor = model_metadata = None
    missing_models = []
    model_load_error = str(exc)
else:
    model_load_error = None

# 4. SIDEBAR NAVIGATION

@st.cache_data(show_spinner=False)
def available_values(cache_key, _df, column):
    if column not in _df.columns:
        return []
    return sorted(_df[column].dropna().astype(str).unique().tolist())


def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


with st.sidebar:
    with st.expander("Dataset information", expanded=False):
        st.caption(f"Listings: {listings_source}")
        st.caption(f"Calendar: {calendar_source}")
        st.write(f"Listings loaded: {listing_count:,}")
        st.write(f"Calendar dates: {calendar_days:,}")

# 5. DASHBOARD

if page == "Dashboard":
    st.title(f"{APP_LOCATION_TITLE} Airbnb Dashboard")
    st.caption(
        f"{DATASET_LOCATION} | Dataset snapshot: {DATASET_SNAPSHOT} | "
        "Listing characteristics, observed calendar labels, and research-model predictions"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Listings", f"{listing_count:,}")
    m2.metric("Calendar Days", f"{calendar_days:,}")
    m3.metric(
        "Property Types",
        f"{properties['property_type'].nunique():,}"
        if "property_type" in properties else "N/A",
    )
    m4.metric(
        "Neighbourhoods",
        f"{properties['neighbourhood_cleansed'].nunique():,}"
        if "neighbourhood_cleansed" in properties else "N/A",
    )

    with st.expander("How is the observed classification calculated?"):
        st.latex(r"S \\geq N + 0.20")
        st.write(
            "The observed target uses December–February as summer and all other "
            "months as non-summer. A listing is labelled only when its calendar "
            "contains all 90 summer dates and 275 non-summer dates."
        )

    st.markdown("### Deep Dive")
    left, right = st.columns(2)
    with left:
        st.markdown("**Property Type Distribution**")
        if "property_type" in properties:
            counts = (
                properties["property_type"].fillna("Unknown")
                .value_counts().head(12).rename_axis("Property Type")
                .reset_index(name="Listings")
            )
            fig = px.bar(counts, x="Property Type", y="Listings")
            fig.update_traces(marker_color=ACCENT)
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Property type is not available.")

    with right:
        st.markdown("**Room Type Distribution**")
        if "room_type" in properties:
            counts = (
                properties["room_type"].fillna("Unknown")
                .value_counts().rename_axis("Room Type")
                .reset_index(name="Listings")
            )
            fig = px.bar(counts, x="Room Type", y="Listings")
            fig.update_traces(marker_color=DARK)
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Room type is not available.")

    st.markdown("### Availability Classification Distribution")
    observed_col, predicted_col = st.columns(2)

    with observed_col:
        st.markdown("**Calendar-observed target**")
        observed = properties["availability_classification"].fillna(
            "Insufficient calendar coverage"
        ).value_counts().rename_axis("Classification").reset_index(name="Listings")
        fig = px.bar(observed, x="Classification", y="Listings", color="Classification")
        fig.update_layout(showlegend=False, height=340, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Calculated from calendar availability; requires complete 90/275-day coverage.")

    with predicted_col:
        st.markdown("**Research pipeline predictions**")
        if "pipeline_availability_classification" in properties:
            predicted = (
                properties["pipeline_availability_classification"]
                .value_counts().rename_axis("Predicted Classification")
                .reset_index(name="Listings")
            )
            fig = px.bar(
                predicted, x="Predicted Classification", y="Listings",
                color="Predicted Classification"
            )
            fig.update_layout(showlegend=False, height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "Predicted from listing attributes by the saved BU Random Forest "
                "using the validation-selected threshold."
            )
        else:
            st.warning(
                "Research model predictions are unavailable. Export the models "
                "from the Modeling notebook and place them in the models/ folder."
            )

    if "pipeline_predicted_price" in properties:
        st.markdown("### Predicted Nightly Price Distribution")
        price_data = properties["pipeline_predicted_price"].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if not price_data.empty:
            fig = px.histogram(
                price_data, nbins=40,
                labels={"value": "Predicted nightly price ($)", "count": "Listings"},
            )
            fig.update_xaxes(tickprefix="$")
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
            p1, p2, p3 = st.columns(3)
            p1.metric("Mean predicted price ($)", f"${price_data.mean():,.2f}")
            p2.metric("Median predicted price ($)", f"${price_data.median():,.2f}")
            p3.metric("Listings with price predictions", f"{len(price_data):,}")

# 6. ML PREDICTION

elif page == "ML Prediction":
    st.title(f"{APP_LOCATION_TITLE} — ML Prediction")
    st.caption(
        f"Using the active {DATASET_SNAPSHOT} dataset for {DATASET_LOCATION}. "
        "Choose a saved model and enter listing details to generate predictions."
    )

    if model_load_error:
        st.error(f"Could not load research models: {model_load_error}")
        st.stop()
    if missing_models:
        st.warning(
            "The model files are not present. Run the final model-export cell "
            "in the Modeling notebook and place the exported files in models/."
        )
        st.code(
            "models/\n"
            "├── summer_availability_classifier.joblib\n"
            "├── nightly_price_regressor.joblib\n"
            "└── model_metadata.json"
        )
        st.stop()

    # Discover model artifacts. Prefer the explicit task folders so root-level
    # compatibility copies do not appear as duplicate choices.
    def display_model_name(name):
        cleaned = str(name).replace("_", " ").replace("-", " ").strip()
        aliases = {
            "bu": "BU",
            "ml": "ML",
            "rmse": "RMSE",
        }
        return " ".join(
            aliases.get(word.lower(), word.capitalize())
            for word in cleaned.split()
        )

    def discover_model_files(task):
        folder_name = "classifiers" if task == "classification" else "regressors"
        folder = Path("models") / folder_name
        files = {}

        if folder.exists():
            for artifact in sorted(folder.glob("*.joblib")):
                files[display_model_name(artifact.stem)] = artifact

        # Keep the original selected-model artifacts as a fallback.
        base_path = CLASSIFIER_PATH if task == "classification" else REGRESSOR_PATH
        metadata_key = "classification_model" if task == "classification" else "regression_model"
        if base_path.exists() and not files:
            files[display_model_name(model_metadata.get(metadata_key, base_path.stem))] = base_path

        return files

    classifier_files = discover_model_files("classification")
    regressor_files = discover_model_files("regression")
    if not classifier_files or not regressor_files:
        st.error(
            "No fitted classifier or regressor artifacts were found. "
            "Export the models into models/classifiers/ and models/regressors/."
        )
        st.stop()

    classifier_names = list(classifier_files.keys())
    regressor_names = list(regressor_files.keys())

    # Prefer the selected models recorded in metadata.
    default_classifier_raw = str(model_metadata.get("classification_model", ""))
    default_regressor_raw = str(model_metadata.get("regression_model", ""))
    default_classifier_name = display_model_name(default_classifier_raw)
    default_regressor_name = display_model_name(default_regressor_raw)

    classifier_default_index = (
        classifier_names.index(default_classifier_name)
        if default_classifier_name in classifier_names else 0
    )
    regressor_default_index = (
        regressor_names.index(default_regressor_name)
        if default_regressor_name in regressor_names else 0
    )

    selector_col1, selector_col2 = st.columns(2)
    with selector_col1:
        selected_classifier_name = st.selectbox(
            "Classifier",
            classifier_names,
            index=classifier_default_index,
            key="ml_classifier_choice",
            help="Choose the fitted classification pipeline."
        )
    with selector_col2:
        selected_regressor_name = st.selectbox(
            "Regressor",
            regressor_names,
            index=regressor_default_index,
            key="ml_regressor_choice",
            help="Choose the fitted regression pipeline."
        )

    selected_classifier_path = classifier_files[selected_classifier_name]
    selected_regressor_path = regressor_files[selected_regressor_name]

    @st.cache_resource
    def load_selected_model(path_string, modified_time_ns):
        return joblib.load(path_string)

    try:
        selected_classifier = load_selected_model(
            str(selected_classifier_path), selected_classifier_path.stat().st_mtime_ns
        )
        selected_regressor = load_selected_model(
            str(selected_regressor_path), selected_regressor_path.stat().st_mtime_ns
        )
    except Exception as exc:
        st.error(f"Could not load the selected model: {exc}")
        st.stop()

    threshold_map = model_metadata.get("classification_thresholds", {})
    classifier_stem = selected_classifier_path.stem
    threshold = float(threshold_map.get(
        selected_classifier_name,
        threshold_map.get(
            classifier_stem,
            model_metadata.get("classification_threshold", 0.50)
            if selected_classifier_path.resolve() == CLASSIFIER_PATH.resolve()
            else 0.50
        )
    ))

    st.caption(f"Classification threshold: {threshold:.0%}")

    st.markdown("### Property attributes")
    st.caption(
        "Fill in the attributes you know. You can leave fields blank; "
        "the fitted pipeline will fill missing numeric values with training medians "
        "and missing categorical values with the most frequent training category."
    )

    cls_features = model_metadata["classification_features"]
    reg_features = model_metadata["regression_features"]
    # Keep these columns in the trained model schema, but hide inputs that are
    # redundant, aggregate listing statistics, or difficult for a user to know.
    # They are supplied as NaN at prediction time and handled by the fitted
    # pipeline's existing imputers.
    hidden_prediction_fields = {
        # Previously hidden fields
        "host_has_profile_pic",
        "number_of_reviews",

        # Host tenure: months duplicate the years-based tenure fields, while
        # time as a general user is less useful than time as an Airbnb host.
        "hosts_time_as_user_years",
        "hosts_time_as_user_months",
        "hosts_time_as_host_months",

        # Redundant host listing counts
        "host_listings_count",

        # Aggregate minimum/maximum restrictions across a host's listings;
        # these are not direct details a user normally enters for one property.
        "minimum_minimum_nights",
        "maximum_minimum_nights",
        "minimum_maximum_nights",
        "maximum_maximum_nights",
        "minimum_nights_avg_ntm",
        "maximum_nights_avg_ntm",

        # Breakdown of the host's listings by room/property type.
        "calculated_host_listings_count_entire_homes",
        "calculated_host_listings_count_private_rooms",
        "calculated_host_listings_count_shared_rooms",
    }
    all_features = [
        field for field in dict.fromkeys(cls_features + reg_features)
        if field not in hidden_prediction_fields
    ]

    # Infer each feature's type from the selected fitted pipelines.
    def pipeline_feature_types(pipeline):
        numeric, categorical = get_pipeline_numeric_columns(pipeline)
        return set(numeric), set(categorical)

    cls_numeric, cls_categorical = pipeline_feature_types(selected_classifier)
    reg_numeric, reg_categorical = pipeline_feature_types(selected_regressor)
    numeric_features = cls_numeric | reg_numeric
    categorical_features = cls_categorical | reg_categorical

    def friendly_label(field):
        custom_labels = {
            "price": "Nightly Price ($)",
            "estimated_revenue_l365d": "Estimated Revenue (Last 365 Days) ($)",
            "bathrooms_text": "Bathrooms",
        }
        return custom_labels.get(
            field, str(field).replace("_", " ").strip().title()
        )

    @st.cache_data(show_spinner=False)
    def cached_feature_options(cache_key, _listings, field):
        if field not in _listings.columns:
            return []
        values = _listings[field].dropna().astype(str).str.strip()
        return values[values.ne("")].value_counts().index.tolist()[:100]

    def options_for_feature(field):
        # host_location describes the host's residence, not the property location.
        return cached_feature_options(snapshot_key, listings, field)

    @st.cache_data(show_spinner=False)
    def cached_numeric_input_ranges(cache_key, _listings, feature_names):
        """Calculate robust input bounds once for each imported listings snapshot."""
        ranges = {}
        for feature in feature_names:
            if feature not in _listings.columns:
                continue

            values = clean_numeric(_listings[feature]).dropna()
            values = values[np.isfinite(values)]
            if values.empty:
                continue

            actual_min = float(values.min())
            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))
            iqr = q3 - q1

            if iqr > 0:
                lower_fence = q1 - 1.5 * iqr
                upper_fence = q3 + 1.5 * iqr
                typical = values[values.between(lower_fence, upper_fence)]
            else:
                lower_fence = float(values.quantile(0.01))
                upper_fence = float(values.quantile(0.99))
                typical = values[values.between(lower_fence, upper_fence)]

            if typical.empty:
                typical = values

            # For fields whose names begin with "minimum_", retain the dataset's
            # true minimum. Only trim the upper tail to avoid unrealistic maxima.
            # Other numeric fields use both robust lower and upper bounds.
            lower_bound = (
                actual_min if feature.startswith("minimum_")
                else float(typical.min())
            )
            upper_bound = float(typical.max())
            ranges[feature] = (lower_bound, upper_bound)

        return ranges

    numeric_input_ranges = cached_numeric_input_ranges(
        snapshot_key, listings, tuple(sorted(numeric_features))
    )

    def placeholder_for_feature(field):
        """Give each free-text/numeric field a useful, attribute-specific hint."""
        hints = {
            "host_location": f"e.g. {DATASET_LOCATION}",
            "host_neighbourhood": "e.g. local neighbourhood or suburb",
            "host_response_time": "e.g. within an hour",
            "host_response_rate": "e.g. 95%",
            "host_acceptance_rate": "e.g. 98%",
            "host_listings_count": "e.g. 2",
            "host_total_listings_count": "e.g. 3",
            "accommodates": "e.g. 4 guests",
            "bathrooms": "e.g. 1.5",
            "bedrooms": "e.g. 2",
            "beds": "e.g. 3",
            "minimum_nights": "e.g. 2 nights",
            "maximum_nights": "e.g. 30 nights",
            "number_of_reviews_ltm": "e.g. 5",
            "number_of_reviews_l30d": "e.g. 1",
            "availability_30": "e.g. 12 available days",
            "availability_60": "e.g. 25 available days",
            "availability_90": "e.g. 40 available days",
            "availability_365": "e.g. 180 available days",
            "availability_eoy": "e.g. 60 available days",
            "review_scores_rating": "e.g. 4.85",
            "review_scores_accuracy": "e.g. 4.9",
            "review_scores_cleanliness": "e.g. 4.8",
            "review_scores_checkin": "e.g. 5.0",
            "review_scores_communication": "e.g. 4.9",
            "review_scores_location": "e.g. 4.7",
            "review_scores_value": "e.g. 4.6",
            "reviews_per_month": "e.g. 0.8",
            "review_history_years": "e.g. 3.5 years",
            "price": "e.g. $125.00",
            "minimum_minimum_nights": "e.g. 1",
            "maximum_minimum_nights": "e.g. 7",
            "minimum_maximum_nights": "e.g. 30",
            "maximum_maximum_nights": "e.g. 365",
            "minimum_nights_avg_ntm": "e.g. 2.5",
            "maximum_nights_avg_ntm": "e.g. 90",
            "estimated_occupancy_l365d": "e.g. 0.65",
            "estimated_revenue_l365d": "e.g. $12,000",
            "calculated_host_listings_count": "e.g. 1",
            "calculated_host_listings_count_entire_homes": "e.g. 1",
            "calculated_host_listings_count_private_rooms": "e.g. 0",
            "calculated_host_listings_count_shared_rooms": "e.g. 0",
            "hosts_time_as_user_years": "e.g. 5",
            "hosts_time_as_user_months": "e.g. 2",
            "hosts_time_as_host_years": "e.g. 4",
            "hosts_time_as_host_months": "e.g. 6",
        }
        return hints.get(field, f"Enter {friendly_label(field).lower()}")

    # Group the model's input fields into readable sections without changing
    # the feature schema or the prediction pipeline.
    def prediction_section(field):
        if field.startswith("host_") or field.startswith("hosts_time_as_host_") or field.startswith("calculated_host_listings_count"):
            return "Host Information"
        if (
            field.startswith("neighbourhood")
            or field in {"latitude", "longitude", "host_neighbourhood", "host_location"}
        ):
            return "Property Location"
        if field in {
            "property_type", "room_type", "accommodates", "bathrooms",
            "bathrooms_text", "bedrooms", "beds",
        }:
            return "Property Characteristics"
        if field in {
            "price", "minimum_nights", "maximum_nights",
            "minimum_minimum_nights", "maximum_minimum_nights",
            "minimum_maximum_nights", "maximum_maximum_nights",
            "minimum_nights_avg_ntm", "maximum_nights_avg_ntm",
        }:
            return "Pricing and Stay Rules"
        if (
            field.startswith("review_")
            or field.startswith("number_of_reviews")
            or field in {"reviews_per_month", "review_history_years"}
        ):
            return "Reviews and Ratings"
        if field.startswith("availability_"):
            return "Availability Details"
        return "Other Details"

    section_order = [
        "Host Information",
        "Property Location",
        "Property Characteristics",
        "Pricing and Stay Rules",
        "Reviews and Ratings",
        "Availability Details",
        "Other Details",
    ]
    grouped_features = {
        section: [
            feature for feature in all_features
            if prediction_section(feature) == section
        ]
        for section in section_order
    }
    ordered_features = [
        (section, feature)
        for section in section_order
        for feature in grouped_features[section]
    ]

    input_values = {}
    with st.form("research_prediction_form"):
        st.markdown("**Enter the available property details**")
        active_section = None
        section_columns = None
        section_field_index = 0

        for section, field in ordered_features:
            if section != active_section:
                active_section = section
                st.markdown(f"#### {section}")
                st.divider()
                section_columns = st.columns(3)
                section_field_index = 0

            column = section_columns[section_field_index % 3]
            section_field_index += 1
            label = friendly_label(field)

            with column:
                if field in categorical_features or (
                    field not in numeric_features and field in listings.columns
                    and (
                        pd.api.types.is_object_dtype(listings[field])
                        or pd.api.types.is_string_dtype(listings[field])
                        or pd.api.types.is_categorical_dtype(listings[field])
                        or pd.api.types.is_bool_dtype(listings[field])
                    )
                ):
                    options = options_for_feature(field)
                    if options:
                        selected = st.selectbox(
                            label,
                            [""] + options,
                            index=0,
                            key=f"ml_attr_{field}",
                            format_func=lambda value: (
                                "Leave blank" if value == "" else display_model_name(value)
                            )
                        )
                        input_values[field] = np.nan if selected == "" else selected
                    else:
                        input_values[field] = st.text_input(
                            label, value="", key=f"ml_attr_{field}",
                            placeholder=placeholder_for_feature(field)
                        )
                        if input_values[field] == "":
                            input_values[field] = np.nan
                elif field in numeric_features or field in listings.columns and pd.api.types.is_numeric_dtype(listings[field]):
                    # Bounds are precomputed and cached once per active dataset.
                    dataset_min, dataset_max = numeric_input_ranges.get(
                        field, (None, None)
                    )

                    if (
                        dataset_min is not None
                        and dataset_max is not None
                        and np.isfinite(dataset_min)
                        and np.isfinite(dataset_max)
                        and dataset_min <= dataset_max
                    ):
                        is_integer_range = (
                            float(dataset_min).is_integer()
                            and float(dataset_max).is_integer()
                            and pd.api.types.is_integer_dtype(listings[field])
                        )
                        if is_integer_range:
                            raw_value = st.number_input(
                                label,
                                min_value=int(dataset_min),
                                max_value=int(dataset_max),
                                value=None,
                                step=1,
                                key=f"ml_attr_{field}",
                                help=(
                                    f"Typical range in the active dataset (excluding statistical outliers): "
                                    f"{f'${int(dataset_min):,}' if field in {'price', 'estimated_revenue_l365d'} else int(dataset_min)} "
                                    f"to {f'${int(dataset_max):,}' if field in {'price', 'estimated_revenue_l365d'} else int(dataset_max)}."
                                ),
                                placeholder=placeholder_for_feature(field),
                            )
                        else:
                            raw_value = st.number_input(
                                label,
                                min_value=dataset_min,
                                max_value=dataset_max,
                                value=None,
                                step=0.1,
                                format="%.4f",
                                key=f"ml_attr_{field}",
                                help=(
                                    f"Typical range in the active dataset (excluding statistical outliers): "
                                    f"{f'${dataset_min:,.2f}' if field in {'price', 'estimated_revenue_l365d'} else f'{dataset_min:g}'} "
                                    f"to {f'${dataset_max:,.2f}' if field in {'price', 'estimated_revenue_l365d'} else f'{dataset_max:g}'}."
                                ),
                                placeholder=placeholder_for_feature(field),
                            )
                        input_values[field] = np.nan if raw_value is None else float(raw_value)
                    else:
                        # If the active CSV has no usable values for this feature,
                        # retain an optional free-entry field rather than guessing bounds.
                        raw_value = st.text_input(
                            label, value="", key=f"ml_attr_{field}",
                            placeholder=placeholder_for_feature(field),
                            help="No numeric range could be calculated from the active dataset.",
                        )
                        if raw_value.strip() == "":
                            input_values[field] = np.nan
                        else:
                            try:
                                input_values[field] = float(raw_value)
                            except ValueError:
                                st.warning(f"{label}: enter a valid number or leave it blank.")
                                input_values[field] = np.nan
                else:
                    raw_value = st.text_input(
                        label, value="", key=f"ml_attr_{field}",
                        placeholder=placeholder_for_feature(field)
                    )
                    input_values[field] = raw_value if raw_value.strip() else np.nan

        submitted = st.form_submit_button("Predict property", type="primary")

    if submitted:
        # Every predictor is supplied in the exact model feature schema.
        # Blank values remain NaN so the fitted imputers can process them.
        raw_values = {feature: np.nan for feature in set(cls_features + reg_features)}
        raw_values.update(input_values)
        input_raw = pd.DataFrame([raw_values])
        try:
            prepared_cls = prepare_listing_features(
                input_raw, cls_features, selected_classifier
            )
            prepared_reg = prepare_listing_features(
                input_raw, reg_features, selected_regressor
            )

            probabilities = selected_classifier.predict_proba(prepared_cls)[0]
            classes = list(selected_classifier.classes_)
            if 1 not in classes:
                raise ValueError("Selected classifier does not contain positive class 1.")

            summer_probability = float(probabilities[classes.index(1)])
            prediction = int(summer_probability >= threshold)
            predicted_price = float(selected_regressor.predict(prepared_reg)[0])

            label = "Summer-focused" if prediction == 1 else "Not summer-focused"
            a, b, c = st.columns(3)
            a.metric("Availability", label)
            b.metric("Summer probability", f"{summer_probability:.1%}")
            c.metric("Predicted nightly price ($)", f"${predicted_price:,.2f}")

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

# 7. PROPERTY RECOMMENDATIONS

elif page == "Property Recommendations":
    st.title(f"{APP_LOCATION_TITLE} — Property Recommendations")
    st.caption(
        f"Browse listings from the {DATASET_SNAPSHOT} dataset for {DATASET_LOCATION}, "
        "ranked using the research pipeline's predictions."
    )

    if "pipeline_availability_classification" not in properties:
        st.warning(
            "Recommendations based on the trained model require the exported "
            "classification and regression pipelines in the models/ folder."
        )
        st.stop()

    # Select the best matching location column available in this city's CSV.
    neighbourhood_field = next(
        (field for field in [
            "neighbourhood_cleansed", "neighbourhood", "neighbourhood_group_cleansed",
            "suburb", "district", "city",
        ] if field in properties.columns),
        None,
    )
    property_type_field = next(
        (field for field in ["property_type", "property_category", "property_kind"]
         if field in properties.columns),
        None,
    )
    room_type_field = next(
        (field for field in ["room_type", "room_category"] if field in properties.columns),
        None,
    )

    # Let users choose which saved regression pipeline estimates nightly price.
    regressor_folder = Path("models/regressors")
    recommendation_regressor_files = {
        artifact.stem: artifact
        for artifact in sorted(regressor_folder.glob("*.joblib"))
    } if regressor_folder.exists() else {}
    if not recommendation_regressor_files and REGRESSOR_PATH.exists():
        recommendation_regressor_files[REGRESSOR_PATH.stem] = REGRESSOR_PATH

    if not recommendation_regressor_files:
        st.error("No regression model artifacts were found in models/regressors/.")
        st.stop()

    def recommendation_model_label(model_stem):
        return " ".join(
            {"bu": "BU", "rmse": "RMSE"}.get(word.lower(), word.capitalize())
            for word in model_stem.replace("_", " ").replace("-", " ").split()
        )

    recommendation_model_options = {
        recommendation_model_label(stem): path
        for stem, path in recommendation_regressor_files.items()
    }
    recommended_model_name = next(
        (
            label for label, path in recommendation_model_options.items()
            if path.stem == "bu_random_forest_absolute_error_criterion"
        ),
        next(iter(recommendation_model_options)),
    )

    st.markdown("### Nightly price prediction model")
    st.caption(
        "Recommended: **BU Random Forest Regressor (Absolute Error)**. "
        "Its recorded validation MAE was 98.80 and RMSE was 211.71. "
        "The recommendation is set to this model as the project's preferred regressor."
    )
    selected_recommendation_model_name = st.selectbox(
        "Choose the regression model",
        options=list(recommendation_model_options),
        index=list(recommendation_model_options).index(recommended_model_name),
        key="recommendation_regressor_choice",
        help="The selected model will generate the nightly-price estimates shown below.",
    )
    selected_recommendation_model_path = recommendation_model_options[
        selected_recommendation_model_name
    ]
    st.caption(f"Currently using: **{selected_recommendation_model_name}**")

    @st.cache_resource
    def load_recommendation_regressor(path_string, modified_time_ns):
        return joblib.load(path_string)

    try:
        selected_recommendation_regressor = load_recommendation_regressor(
            str(selected_recommendation_model_path),
            selected_recommendation_model_path.stat().st_mtime_ns,
        )

        @st.cache_data(show_spinner="Predicting nightly prices with the selected model...")
        def cached_recommendation_prices(cache_key, _frame, _regressor, feature_names):
            model_input = prepare_listing_features(
                _frame, feature_names, _regressor
            )
            return pd.Series(
                _regressor.predict(model_input),
                index=_frame.index,
                name="selected_model_predicted_price",
            )

        recommendation_prediction_key = (
            snapshot_key,
            str(selected_recommendation_model_path),
            selected_recommendation_model_path.stat().st_mtime_ns,
        )
        properties["selected_model_predicted_price"] = cached_recommendation_prices(
            recommendation_prediction_key,
            properties,
            selected_recommendation_regressor,
            model_metadata["regression_features"],
        )
    except Exception as exc:
        st.error(f"Could not generate prices with the selected regression model: {exc}")
        st.stop()

    with st.form("recommendation_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            neighbourhoods = st.multiselect(
                f"Preferred {neighbourhood_field.replace('_', ' ').title()}" if neighbourhood_field else "Location filter",
                available_values(snapshot_key, properties, neighbourhood_field) if neighbourhood_field else [],
                disabled=neighbourhood_field is None,
            )
        with c2:
            property_types = st.multiselect(
                "Property types",
                available_values(snapshot_key, properties, property_type_field) if property_type_field else [],
                disabled=property_type_field is None,
            )
        with c3:
            room_types = st.multiselect(
                "Room types",
                available_values(snapshot_key, properties, room_type_field) if room_type_field else [],
                disabled=room_type_field is None,
            )

        c4, c5, c6 = st.columns(3)
        with c4:
            min_guests = st.number_input(
                "Minimum guest capacity", min_value=1, max_value=30, value=2
            )
        with c5:
            preference = st.selectbox(
                "Pipeline-predicted availability",
                [
                    "Any classification",
                    "Summer-concentrated availability",
                    "Not summer-concentrated",
                ],
            )
        with c6:
            min_probability = st.slider(
                "Minimum summer probability",
                min_value=0.0, max_value=1.0, value=0.0, step=0.05,
            )
        submitted = st.form_submit_button("Find recommended properties", type="primary")

    if submitted:
        recs = properties
        if neighbourhoods and neighbourhood_field:
            recs = recs[recs[neighbourhood_field].isin(neighbourhoods)]
        if property_types and property_type_field:
            recs = recs[recs[property_type_field].isin(property_types)]
        if room_types and room_type_field:
            recs = recs[recs[room_type_field].isin(room_types)]
        if "accommodates" in recs:
            recs = recs[safe_numeric(recs["accommodates"]) >= min_guests]
        if preference != "Any classification":
            recs = recs[
                recs["pipeline_availability_classification"] == preference
            ]
        recs = recs[
            recs["pipeline_summer_probability"] >= min_probability
        ]

        sort_ascending = preference == "Not summer-concentrated"
        recs = recs.sort_values(
            ["pipeline_summer_probability", "accommodates"],
            ascending=[sort_ascending, False], na_position="last",
        )

        # Keep the filtered results across Streamlit reruns so pagination works.
        st.session_state["recommendation_results"] = recs.reset_index(drop=True)
        st.session_state["recommendation_page"] = 0

    if "recommendation_results" in st.session_state:
        recs = st.session_state["recommendation_results"]
        page_size = 5
        total_results = len(recs)
        total_pages = max(1, (total_results + page_size - 1) // page_size)
        current_page = min(
            st.session_state.get("recommendation_page", 0), total_pages - 1
        )
        st.session_state["recommendation_page"] = current_page

        st.markdown(f"### {total_results:,} matching properties")
        if "listing_url" not in recs.columns:
            st.warning("The listings dataset does not contain a listing_url column.")
        elif recs.empty:
            st.info("No properties match those filters. Try broadening your search.")
        else:
            start_index = current_page * page_size
            end_index = min(start_index + page_size, total_results)
            page_recs = recs.iloc[start_index:end_index]

            for _, item in page_recs.iterrows():
                with st.container(border=True):
                    listing_id = item.get("id", "")
                    listing_url = str(item.get("listing_url", "")).strip()
                    title = item.get("name")
                    if pd.isna(title) or not str(title).strip():
                        title = f"Airbnb listing {listing_id}"
                    # Put the clickable URL immediately after the listing ID.
                    id_col, link_col = st.columns([1, 3])
                    with id_col:
                        st.caption(f"Listing ID: {listing_id}")
                    with link_col:
                        if listing_url and listing_url.lower() != "nan":
                            st.markdown(f"[Open Airbnb listing]({listing_url})")
                        else:
                            st.caption("Listing URL unavailable")
                    st.markdown(f"**{title}**")
                    details = []
                    for field, label in [
                        (neighbourhood_field, "Location"),
                        (property_type_field, "Property"),
                        (room_type_field, "Room"),
                        ("accommodates", "Guests"),
                        ("bedrooms", "Bedrooms"),
                    ]:
                        if field is None:
                            continue
                        value = item.get(field)
                        if pd.notna(value):
                            details.append(f"{label}: {value}")
                    st.caption(" · ".join(details))
                    metric1, metric2, metric3 = st.columns(3)
                    raw_prediction = item.get("pipeline_availability_classification", "N/A")
                    short_prediction = {
                        "Summer-concentrated availability": "Summer-focused",
                        "Not summer-concentrated": "Not summer-focused",
                    }.get(raw_prediction, raw_prediction)
                    metric1.metric("Availability", short_prediction)
                    metric2.metric("Summer probability", f"{float(item.get('pipeline_summer_probability', 0)):.0%}")

                    predicted_price = item.get("selected_model_predicted_price")
                    metric3.metric(
                        "Predicted nightly price ($)",
                        f"${float(predicted_price):,.2f}" if pd.notna(predicted_price) else "N/A"
                    )

            # Pagination controls appear below the five displayed listings.
            previous_col, page_col, next_col = st.columns([1, 2, 1])
            with previous_col:
                if st.button(
                    "← Previous",
                    disabled=current_page == 0,
                    use_container_width=True,
                    key="recommendations_previous",
                ):
                    st.session_state["recommendation_page"] = current_page - 1
                    st.rerun()
            with page_col:
                st.caption(
                    f"Page {current_page + 1} of {total_pages} "
                    f"· Showing {start_index + 1}–{end_index} of {total_results}"
                )
            with next_col:
                if st.button(
                    "Next →",
                    disabled=current_page >= total_pages - 1,
                    use_container_width=True,
                    key="recommendations_next",
                ):
                    st.session_state["recommendation_page"] = current_page + 1
                    st.rerun()

        display_columns = [
            "id", "name", neighbourhood_field, property_type_field,
            room_type_field, "accommodates", "bedrooms",
            "pipeline_availability_classification",
            "pipeline_summer_probability", "selected_model_predicted_price",
            "listing_url",
        ]
        display_columns = [column for column in display_columns if column is not None]
        display_columns = [c for c in display_columns if c in recs.columns]
        display_df = recs[display_columns].rename(columns={
            "id": "Listing ID", "name": "Property Name",
            "neighbourhood_cleansed": "Neighbourhood",
            "property_type": "Property Type", "room_type": "Room Type",
            "accommodates": "Guest Capacity", "bedrooms": "Bedrooms",
            "pipeline_availability_classification": "Pipeline Prediction",
            "pipeline_summer_probability": "Summer Probability",
            "selected_model_predicted_price": "Predicted Nightly Price ($)",
            "listing_url": "Airbnb Listing",
        })
        st.download_button(
            "Download recommendations (CSV)",
            data=display_df.to_csv(index=False).encode("utf-8"),
            file_name="airbnb_pipeline_recommendations.csv",
            mime="text/csv",
        )
    else:
        st.info("Choose your preferences and select **Find recommended properties**.")

# 8. FOOTER

st.divider()
st.caption(
    f"{DATASET_LOCATION} Airbnb Analytics | Inside Airbnb snapshot: "
    f"{DATASET_SNAPSHOT} | Observed labels are calendar-derived; "
    "model outputs are predictions."
)
