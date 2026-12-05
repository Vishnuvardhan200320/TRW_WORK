"""
Explainable Deep Learning-Based Network Intrusion Detection
Datasets: NSL-KDD and UNSW-NB15
Models: DNN, 1D-CNN, 2D-CNN
XAI: SHAP, LIME, Integrated Gradients

Run from the project root:
    streamlit run app.py
"""


from pathlib import Path
import json
import warnings
import sys
import importlib.util

import streamlit as st

# Configure Streamlit before displaying anything
st.set_page_config(
    page_title="Explainable AI | Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Temporary deployment diagnostics
st.subheader("Deployment Diagnostics")
st.write("Python version:", sys.version)

joblib_spec = importlib.util.find_spec("joblib")
st.write("Joblib module:", joblib_spec)

if joblib_spec is None:
    st.error("Joblib is not installed in the Streamlit environment.")
    st.stop()

# Import joblib after checking its availability
import joblib

# Remaining project dependencies
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------
# PAGE CONFIGURATION AND THEME
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Explainable AI | Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palette 3: White & Teal
st.markdown(
    """
    <style>
    :root {
        --teal-dark: #134E4A;
        --teal: #0F766E;
        --teal-bright: #14B8A6;
        --teal-pale: #E6FFFB;
        --page-white: #FFFFFF;
    }
    .stApp { background: #FFFFFF; }
    [data-testid="stSidebar"] {
        background: #E6FFFB;
        border-right: 1px solid #BFE8E2;
    }
    [data-testid="stSidebar"] * { color: #134E4A; }
    h1, h2, h3 { color: #134E4A; }
    .hero {
        background: linear-gradient(110deg, #134E4A, #0F766E);
        color: white;
        padding: 1.45rem 1.7rem;
        border-radius: 16px;
        margin-bottom: 1rem;
    }
    .hero h1, .hero p { color: white !important; }
    .metric-card {
        background: #F0FDFA;
        border: 1px solid #BFE8E2;
        padding: 1rem;
        border-radius: 12px;
    }
    .small-muted { color: #55716E; font-size: 0.88rem; }
    .attack-box {
        background: #FFF7F7;
        border: 1px solid #F3B4B4;
        border-left: 5px solid #DC2626;
        border-radius: 10px;
        padding: 1rem;
    }
    .normal-box {
        background: #F0FDFA;
        border: 1px solid #99E6D7;
        border-left: 5px solid #0F766E;
        border-radius: 10px;
        padding: 1rem;
    }
    div.stButton > button[kind="primary"] {
        background: #0F766E;
        border-color: #0F766E;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT / "deployment_package"
METADATA_PATH = PACKAGE_DIR / "metadata.json"
PREPROCESS_PATH = PACKAGE_DIR / "preprocessing_objects.joblib"
BACKGROUND_PATH = PACKAGE_DIR / "explanation_background.npz"

MODEL_FILES = {
    "NSL-KDD": {
        "DNN": "kdd_dnn.keras",
        "1D-CNN": "kdd_1d_cnn.keras",
        "2D-CNN": "kdd_2d_cnn.keras",
    },
    "UNSW-NB15": {
        "DNN": "unsw_dnn.keras",
        "1D-CNN": "unsw_1d_cnn.keras",
        "2D-CNN": "unsw_2d_cnn.keras",
    },
}

FEATURE_DESCRIPTIONS = {
    "duration": "Duration of the network connection.",
    "src_bytes": "Number of bytes sent from the source to the destination.",
    "dst_bytes": "Number of bytes sent from the destination back to the source.",
    "logged_in": "Indicates whether the connection successfully logged in.",
    "count": "Number of connections to the same host in the observation window.",
    "srv_count": "Number of connections to the same service in the observation window.",
    "serror_rate": "Percentage of connections with SYN errors.",
    "srv_serror_rate": "Percentage of connections to the same service with SYN errors.",
    "rerror_rate": "Percentage of connections with REJ errors.",
    "srv_rerror_rate": "Percentage of connections to the same service with REJ errors.",
    "same_srv_rate": "Percentage of connections to the same service.",
    "diff_srv_rate": "Percentage of connections to different services.",
    "srv_diff_host_rate": "Percentage of same-service connections to different hosts.",
    "dst_host_count": "Number of connections to the destination host.",
    "dst_host_srv_count": "Number of connections to the same service at the destination host.",
    "dst_host_same_srv_rate": "Percentage of destination-host connections using the same service.",
    "dst_host_diff_srv_rate": "Percentage of destination-host connections using different services.",
    "dst_host_same_src_port_rate": "Percentage of destination-host connections using the same source port.",
    "dst_host_srv_diff_host_rate": "Percentage of same-service connections to different destination hosts.",
    "dst_host_serror_rate": "SYN error rate for connections to the destination host.",
    "dst_host_srv_serror_rate": "SYN error rate for the same service at the destination host.",
    "dst_host_rerror_rate": "REJ error rate for connections to the destination host.",
    "dst_host_srv_rerror_rate": "REJ error rate for the same service at the destination host.",
    "dur": "Duration of the network flow.",
    "spkts": "Number of packets sent from the source.",
    "dpkts": "Number of packets sent from the destination.",
    "sbytes": "Number of bytes sent from the source.",
    "dbytes": "Number of bytes sent from the destination.",
    "rate": "Packet or flow rate recorded for the connection.",
    "sttl": "Source-to-destination time-to-live value.",
    "dttl": "Destination-to-source time-to-live value.",
    "sload": "Source bits per second.",
    "dload": "Destination bits per second.",
    "dloss": "Number of packets lost in the destination direction.",
    "sinpkt": "Source inter-packet arrival time.",
    "dinpkt": "Destination inter-packet arrival time.",
    "sjit": "Source packet jitter.",
    "djit": "Destination packet jitter.",
    "tcprtt": "TCP round-trip time.",
    "synack": "Time between the SYN and SYN-ACK packets.",
    "ackdat": "Time between the ACK and data packets.",
    "smean": "Mean size of source packets.",
    "dmean": "Mean size of destination packets.",
    "ct_srv_src": "Count of connections involving the same service and source.",
    "ct_state_ttl": "Count of connections with the same state and TTL characteristics.",
    "ct_dst_ltm": "Count of connections to the same destination in the recent time window.",
    "ct_src_dport_ltm": "Count of connections from the source to the same destination port in the recent time window.",
    "ct_dst_sport_ltm": "Count of connections to the destination from the same source port in the recent time window.",
    "ct_dst_src_ltm": "Count of connections between the same destination and source in the recent time window.",
    "ct_src_ltm": "Count of recent connections from the same source.",
    "ct_srv_dst": "Count of connections involving the same service and destination.",
    "proto_udp": "Indicates that the network protocol is UDP.",
    "protocol_type_tcp": "Indicates that the network protocol is TCP.",
    "service_domain_u": "Indicates use of the domain_u network service.",
    "service_eco_i": "Indicates use of the eco_i network service.",
    "service_http": "Indicates use of the HTTP network service.",
    "service_private": "Indicates use of the private network service.",
    "service_dns": "Indicates use of the DNS network service.",
}


def human_feature_name(feature):
    """Convert encoded/technical feature names into readable labels."""
    if feature in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[feature]
    readable = str(feature).replace("_", " ")
    if readable.startswith("proto "):
        return "Network protocol: " + readable[6:]
    if readable.startswith("service "):
        return "Network service: " + readable[8:]
    if readable.startswith("flag "):
        return "Connection flag: " + readable[5:]
    return readable[:1].upper() + readable[1:] + "."


# ---------------------------------------------------------------------
# LOAD SAVED ARTIFACTS
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading trained models and preprocessing objects...")
def load_artifacts():
    required = [
        METADATA_PATH,
        PREPROCESS_PATH,
        BACKGROUND_PATH,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required deployment files are missing:\n" + "\n".join(missing)
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    preprocessing = joblib.load(PREPROCESS_PATH)

    models = {}
    for dataset, model_map in MODEL_FILES.items():
        models[dataset] = {}
        for model_name, filename in model_map.items():
            model_path = PACKAGE_DIR / filename
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            models[dataset][model_name] = tf.keras.models.load_model(
                model_path, compile=False
            )

    background_archive = np.load(BACKGROUND_PATH, allow_pickle=False)
    backgrounds = {key: background_archive[key] for key in background_archive.files}
    return metadata, preprocessing, models, backgrounds


def get_background(backgrounds, dataset):

    background_mapping = {
        "NSL-KDD": "kdd_background",
        "KDD": "kdd_background",
        "CICIDS2017": "cicids_background",
        "UNSW-NB15": "unsw_background"
    }

    dataset_key = dataset.upper()

    # Find the intended background
    selected_key = None

    for name, key in background_mapping.items():
        if dataset_key == name.upper():
            selected_key = key
            break

    if selected_key and selected_key in backgrounds:
        return backgrounds[selected_key]

    # Fallback: identify matching backgrounds
    matches = [
        key for key in backgrounds
        if dataset.lower() in key.lower()
    ]

    if len(matches) == 1:
        return backgrounds[matches[0]]

    if len(matches) == 0:
        raise ValueError(
            f"No explanation background found for {dataset}"
        )

    raise ValueError(
        f"Multiple possible explanation backgrounds found for "
        f"{dataset}: {matches}"
    )

# ---------------------------------------------------------------------
# FEATURE ORDER CHECK AND PREPROCESSING
# ---------------------------------------------------------------------

def validate_selector_feature_order(metadata, preprocessing, dataset):
    if dataset == "NSL-KDD":
        selector_name, encoder_name = "selector_kdd", "kdd_encoder"
    else:
        selector_name, encoder_name = "selector_unsw", "unsw_encoder"

    info = metadata[dataset]
    selector = preprocessing[selector_name]
    encoder = preprocessing[encoder_name]
    numeric_columns = info["numeric_columns"]
    categorical_columns = info["categorical_columns"]

    encoded_names = list(encoder.get_feature_names_out(categorical_columns))
    complete_names = list(numeric_columns) + encoded_names
    selected_names = [
        complete_names[index]
        for index in selector.get_support(indices=True)
    ]
    expected_names = list(info["selected_features"])

    if selected_names != expected_names:
        mismatches = []
        for i, (actual, expected) in enumerate(
            zip(selected_names, expected_names), start=1
        ):
            if actual != expected:
                mismatches.append(
                    f"Position {i}: selector={actual!r}, metadata={expected!r}"
                )
        if len(selected_names) != len(expected_names):
            mismatches.append(
                f"Selector returned {len(selected_names)} features; "
                f"metadata lists {len(expected_names)}."
            )
        raise ValueError(
            "Feature order verification failed. Prediction has been stopped "
            "to prevent incorrect results.\n" + "\n".join(mismatches[:20])
        )

    if len(selected_names) != 30:
        raise ValueError(
            f"Expected 30 selected features, but selector returned {len(selected_names)}."
        )
    return selected_names


def preprocess_csv(df, metadata, preprocessing, dataset):
    """Transform raw test CSV records using the saved fitted preprocessing objects."""
    info = metadata[dataset]
    raw_columns = info["raw_feature_columns"]
    numeric_columns = info["numeric_columns"]
    categorical_columns = info["categorical_columns"]

    # Target/identifier fields may be present in public test CSV files.
    ignored_target_columns = {
        "label", "attack_cat", "difficulty", "id", "unnamed: 0"
    }
    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    lower_to_original = {col.lower(): col for col in cleaned.columns}

    # Drop known target and identifier columns, but never silently drop required inputs.
    drop_columns = [
        original for lower, original in lower_to_original.items()
        if lower in ignored_target_columns
    ]
    if drop_columns:
        cleaned = cleaned.drop(columns=drop_columns)

    missing = [col for col in raw_columns if col not in cleaned.columns]
    if missing:
        raise ValueError(
            "The uploaded CSV does not contain all required raw input columns.\n"
            f"Missing columns ({len(missing)}): {missing}\n"
            "Please upload the raw test CSV for the selected dataset."
        )

    # Keep only the expected raw columns in the exact training-time order.
    X_raw = cleaned[raw_columns].copy()

    numeric_frame = X_raw[numeric_columns].copy()
    for col in numeric_columns:
        numeric_frame[col] = pd.to_numeric(numeric_frame[col], errors="coerce")

    categorical_frame = X_raw[categorical_columns].copy()
    for col in categorical_columns:
        categorical_frame[col] = categorical_frame[col].astype("object")
        categorical_frame[col] = categorical_frame[col].where(
            pd.notna(categorical_frame[col]), np.nan
        )

    if dataset == "NSL-KDD":
        scaler = preprocessing["kdd_scaler"]
        encoder = preprocessing["kdd_encoder"]
        if numeric_frame.isna().any().any():
            bad = numeric_frame.columns[numeric_frame.isna().any()].tolist()
            raise ValueError(
                f"Missing or non-numeric values found in NSL-KDD numeric columns: {bad}. "
                "Please check the uploaded CSV."
            )
        numeric_scaled = scaler.transform(numeric_frame)
        categorical_encoded = encoder.transform(categorical_frame)
        if hasattr(categorical_encoded, "toarray"):
            categorical_encoded = categorical_encoded.toarray()
        full_matrix = np.concatenate(
            [numeric_scaled, categorical_encoded], axis=1
        )

        selector = preprocessing["selector_kdd"]
        selected = selector.transform(full_matrix)

    else:
        num_imputer = preprocessing["unsw_num_imputer"]
        cat_imputer = preprocessing["unsw_cat_imputer"]
        scaler = preprocessing["unsw_scaler"]
        encoder = preprocessing["unsw_encoder"]

        numeric_imputed = num_imputer.transform(numeric_frame)
        categorical_imputed = cat_imputer.transform(categorical_frame)
        numeric_scaled = scaler.transform(numeric_imputed)
        categorical_encoded = encoder.transform(categorical_imputed)
        if hasattr(categorical_encoded, "toarray"):
            categorical_encoded = categorical_encoded.toarray()
        full_matrix = np.concatenate(
            [numeric_scaled, categorical_encoded], axis=1
        )

        selector = preprocessing["selector_unsw"]
        selected = selector.transform(full_matrix)

    selected = np.asarray(selected, dtype=np.float32)
    if selected.ndim != 2 or selected.shape[1] != 30:
        raise ValueError(
            f"Preprocessing produced shape {selected.shape}; expected (rows, 30)."
        )
    if not np.isfinite(selected).all():
        raise ValueError(
            "Preprocessing produced NaN or infinite values. Check the uploaded CSV."
        )
    return selected


# ---------------------------------------------------------------------
# MODEL INPUT, PREDICTIONS, AND EXPLANATIONS
# ---------------------------------------------------------------------

def shape_for_model(X, model_name):
    if model_name == "DNN":
        return X.astype(np.float32)
    if model_name == "1D-CNN":
        return X.reshape(-1, 30, 1).astype(np.float32)
    if model_name == "2D-CNN":
        return X.reshape(-1, 5, 6, 1).astype(np.float32)
    raise ValueError(f"Unsupported model: {model_name}")


def predict_probabilities(model, X, model_name):
    model_input = shape_for_model(X, model_name)
    probabilities = model.predict(model_input, verbose=0)
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2:
        raise ValueError(
            f"Model returned unexpected prediction shape: {probabilities.shape}"
        )
    return probabilities


def get_class_names(preprocessing, dataset):
    encoder_key = "kdd_label_encoder" if dataset == "NSL-KDD" else "unsw_label_encoder"
    return [str(value) for value in preprocessing[encoder_key].classes_]


def get_feature_names(metadata, dataset):
    return list(metadata[dataset]["selected_features"])


def explain_with_ig(model, x_row, baseline, model_name, class_index, steps=128):
    """Integrated Gradients for one record and one selected output class."""
    x = tf.convert_to_tensor(shape_for_model(x_row.reshape(1, -1), model_name))
    base = tf.convert_to_tensor(
        shape_for_model(baseline.reshape(1, -1), model_name)
    )
    difference = x - base
    accumulated_gradients = tf.zeros_like(x)

    for alpha in tf.linspace(0.0, 1.0, steps + 1):
        interpolated = base + alpha * difference
        with tf.GradientTape() as tape:
            tape.watch(interpolated)
            output = model(interpolated, training=False)
            target = output[:, class_index]
        gradients = tape.gradient(target, interpolated)
        accumulated_gradients += gradients

    average_gradients = accumulated_gradients / tf.cast(steps + 1, tf.float32)
    attributions = difference * average_gradients
    return np.asarray(attributions.numpy()).reshape(-1)


def get_shap_values(model, background, x_row, model_name, class_index):
    """Kernel SHAP for one selected row and predicted class."""
    # Limit the reference sample count to keep an interactive demo practical.
    if len(background) > 40:
        rng = np.random.default_rng(42)
        chosen = rng.choice(len(background), size=40, replace=False)
        background_small = background[chosen]
    else:
        background_small = background

    def probability_function(batch):
        batch = np.asarray(batch, dtype=np.float32)
        return predict_probabilities(model, batch, model_name)

    explainer = shap.KernelExplainer(probability_function, background_small)
    values = explainer.shap_values(
        np.asarray(x_row, dtype=np.float32).reshape(1, -1),
        nsamples=100,
        silent=True,
    )

    if isinstance(values, list):
        class_values = np.asarray(values[class_index])
        return class_values.reshape(-1)
    values = np.asarray(values)
    if values.ndim == 3:
        # Common SHAP layouts: (rows, features, classes) or (classes, rows, features)
        if values.shape[-1] > class_index and values.shape[1] == 30:
            return values[0, :, class_index].reshape(-1)
        if values.shape[0] > class_index and values.shape[-1] == 30:
            return values[class_index, 0, :].reshape(-1)
    if values.ndim == 2:
        return values[0].reshape(-1)
    raise ValueError(f"Unrecognized SHAP output shape: {values.shape}")


def explain_with_lime(background, x_row, feature_names, class_names, model, model_name):
    lime_explainer = LimeTabularExplainer(
        training_data=np.asarray(background, dtype=np.float32),
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )

    def probability_function(batch):
        return predict_probabilities(
            model, np.asarray(batch, dtype=np.float32), model_name
        )

    prediction = probability_function(np.asarray(x_row).reshape(1, -1))[0]
    class_index = int(np.argmax(prediction))
    explanation = lime_explainer.explain_instance(
        data_row=np.asarray(x_row, dtype=np.float32),
        predict_fn=probability_function,
        labels=(class_index,),
        num_features=10,
        num_samples=1000,
    )
    return explanation.as_list(label=class_index)


def plot_attributions(values, feature_names, title, top_n=12):
    values = np.asarray(values).reshape(-1)
    if len(values) != len(feature_names):
        raise ValueError("Attribution count does not match feature count.")
    order = np.argsort(np.abs(values))[-top_n:]
    labels = [feature_names[i] for i in order]
    scores = values[order]

    fig, ax = plt.subplots(figsize=(9, max(4.2, 0.38 * len(order))))
    ax.barh(labels, scores)
    ax.axvline(0, linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Feature attribution (direction and magnitude)")
    ax.set_ylabel("Selected input feature")
    fig.tight_layout()
    return fig


def build_human_summary(dataset, attack_name, confidence, method_values, feature_names):
    """Create a cautious explanation from actual attribution values."""
    combined = []
    for method, values in method_values.items():
        if values is None:
            continue
        arr = np.asarray(values).reshape(-1)
        if len(arr) == len(feature_names):
            combined.append((method, arr))

    lines = [
        f"The selected model classified this {dataset} network record as "
        f"'{attack_name}' with a model confidence of {confidence:.1%}.",
        "",
        "The feature explanations below describe which input characteristics "
        "influenced the model's output. They are model explanations, not proof "
        "that an attack occurred or evidence of the attacker's real-world intent.",
    ]

    if not combined:
        lines.append(
            "No valid feature-attribution result was available to generate a "
            "feature-specific explanation."
        )
        return "\n".join(lines)

    # Use the SHAP vector as the primary signed contribution when available;
    # otherwise use the first available method.
    primary_name, primary_values = next(
        ((name, vals) for name, vals in combined if name == "SHAP"),
        combined[0],
    )
    order = np.argsort(np.abs(primary_values))[::-1][:5]
    lines.extend(["", f"Most influential features according to {primary_name}:"])
    for idx in order:
        feature = feature_names[idx]
        direction = (
            "supported the selected class"
            if primary_values[idx] > 0
            else "pushed away from the selected class"
            if primary_values[idx] < 0
            else "had approximately no signed contribution"
        )
        lines.append(
            f"- {human_feature_name(feature)} "
            f"(feature: {feature}) {direction} in this explanation."
        )

    method_names = ", ".join(name for name, _ in combined)
    lines.extend([
        "",
        f"Available explanation methods for this record: {method_names}. "
        "Differences between methods are possible because they use different "
        "explanation approaches and reference assumptions.",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------
# USER INTERFACE
# ---------------------------------------------------------------------

def main():
    st.markdown(
        """
        <div class="hero">
          <h1>🛡️ Explainable AI Network Intrusion Detection</h1>
          <p>Deep learning-based network traffic classification with SHAP, LIME
          and Integrated Gradients explanations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        metadata, preprocessing, models, backgrounds = load_artifacts()
    except Exception as exc:
        st.error("The application could not load its deployment files.")
        st.exception(exc)
        st.info(
            "Check that deployment_package is in the same folder as app.py "
            "and contains all six .keras files, metadata.json, "
            "preprocessing_objects.joblib and explanation_background.npz."
        )
        st.stop()

    with st.sidebar:
        st.title("Navigation")
        page = st.radio(
            "Go to",
            ["Dashboard", "Run Detection", "About the Project"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Dataset and model settings")
        dataset = st.selectbox("Select dataset", ["NSL-KDD", "UNSW-NB15"])
        model_name = st.selectbox("Select deep learning model", ["DNN", "1D-CNN", "2D-CNN"])
        st.divider()
        st.caption("Explainability methods")
        st.write("✓ SHAP")
        st.write("✓ LIME")
        st.write("✓ Integrated Gradients")

    if page == "Dashboard":
        st.subheader("Project Dashboard")
        st.write(
            "Upload a test CSV, choose a dataset and trained model, and inspect "
            "the predicted network-traffic classes with human-readable explanations."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Datasets", "2")
        c2.metric("Trained models", "6")
        c3.metric("XAI methods", "3")
        c4.metric("Selected features", "30")

        st.markdown("### Available datasets")
        d1, d2 = st.columns(2)
        with d1:
            st.markdown(
                '<div class="metric-card"><h3>NSL-KDD</h3>'
                '<p>Network intrusion dataset with 5 output classes.</p>'
                '<p><b>Classes:</b> DoS, Normal, Probe, R2L and U2R.</p></div>',
                unsafe_allow_html=True,
            )
        with d2:
            st.markdown(
                '<div class="metric-card"><h3>UNSW-NB15</h3>'
                '<p>Network traffic dataset with 10 output classes.</p>'
                '<p><b>Classes:</b> Normal and 9 attack categories.</p></div>',
                unsafe_allow_html=True,
            )

        st.markdown("### Detection workflow")
        st.info(
            "Select a dataset and model in the sidebar → open Run Detection → "
            "upload the corresponding raw test CSV → run predictions → select "
            "a record to inspect SHAP, LIME and Integrated Gradients."
        )

    elif page == "Run Detection":
        st.subheader("Network Traffic Detection")
        st.caption(
            f"Selected dataset: {dataset}  |  Selected model: {model_name}"
        )

        try:
            feature_names = validate_selector_feature_order(
                metadata, preprocessing, dataset
            )
            st.success(
                "Saved feature selector and metadata agree: 30 selected features "
                "in the verified order."
            )
        except Exception as exc:
            st.error("Feature-order verification failed. Prediction is disabled.")
            st.exception(exc)
            st.stop()

        uploaded_file = st.file_uploader(
            "Upload the raw test CSV for the selected dataset",
            type=["csv"],
            help=(
                "Upload the raw NSL-KDD test CSV when NSL-KDD is selected, "
                "or the raw UNSW-NB15 test CSV when UNSW-NB15 is selected. "
                "Known target columns such as label/attack_cat are ignored."
            ),
        )

        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                st.markdown("#### Uploaded file preview")
                st.caption(
                    f"{len(raw_df):,} rows × {len(raw_df.columns)} columns"
                )
                st.dataframe(raw_df.head(8), use_container_width=True)

                if st.button("Run Intrusion Detection", type="primary", use_container_width=True):
                    with st.spinner("Preprocessing network traffic and generating predictions..."):
                        X = preprocess_csv(
                            raw_df, metadata, preprocessing, dataset
                        )
                        model = models[dataset][model_name]
                        probabilities = predict_probabilities(
                            model, X, model_name
                        )
                        class_names = get_class_names(preprocessing, dataset)

                        if probabilities.shape[1] != len(class_names):
                            raise ValueError(
                                f"Model returned {probabilities.shape[1]} output "
                                f"classes but label encoder contains {len(class_names)}."
                            )

                        predicted_indices = np.argmax(probabilities, axis=1)
                        predicted_labels = [
                            class_names[index] for index in predicted_indices
                        ]
                        confidence = np.max(probabilities, axis=1)

                        result_df = raw_df.copy()
                        result_df["predicted_class"] = predicted_labels
                        result_df["prediction_confidence"] = confidence
                        result_df["prediction_confidence_percent"] = (
                            confidence * 100
                        ).round(2)

                        for class_index, class_name in enumerate(class_names):
                            result_df[f"probability_{class_name}"] = probabilities[:, class_index]

                        st.session_state["detection_results"] = {
                            "dataset": dataset,
                            "model_name": model_name,
                            "raw_df": raw_df,
                            "X": X,
                            "probabilities": probabilities,
                            "predicted_indices": predicted_indices,
                            "predicted_labels": predicted_labels,
                            "confidence": confidence,
                            "result_df": result_df,
                            "feature_names": feature_names,
                            "class_names": class_names,
                        }
                    st.success("Predictions completed successfully.")

            except Exception as exc:
                st.error("The uploaded CSV could not be processed.")
                st.exception(exc)

        results = st.session_state.get("detection_results")
        if results is not None:
            # Prevent showing old results under a newly selected dataset/model.
            if results["dataset"] != dataset or results["model_name"] != model_name:
                st.warning(
                    "The sidebar dataset/model selection has changed. Run detection "
                    "again to generate results for the current selection."
                )
                st.stop()

            st.divider()
            st.markdown("### Prediction summary")
            total = len(results["predicted_labels"])
            normal_count = sum(
                str(label).strip().lower() == "normal"
                for label in results["predicted_labels"]
            )
            attack_count = total - normal_count

            m1, m2, m3 = st.columns(3)
            m1.metric("Total records", f"{total:,}")
            m2.metric("Predicted attacks", f"{attack_count:,}")
            m3.metric("Predicted normal", f"{normal_count:,}")

            summary_df = (
                pd.Series(results["predicted_labels"])
                .value_counts()
                .rename_axis("Predicted class")
                .reset_index(name="Records")
            )
            left, right = st.columns([1, 1])
            with left:
                st.markdown("#### Predicted class distribution")
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
            with right:
                st.markdown("#### Class distribution chart")
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.bar(summary_df["Predicted class"], summary_df["Records"])
                ax.set_ylabel("Number of records")
                ax.set_xlabel("Predicted class")
                ax.tick_params(axis="x", rotation=35)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            st.markdown("### Prediction results")
            st.dataframe(
                results["result_df"].head(100),
                use_container_width=True,
                height=330,
            )
            csv_bytes = results["result_df"].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download all prediction results (CSV)",
                data=csv_bytes,
                file_name=f"{dataset.lower().replace('-', '_')}_{model_name.lower()}_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

            st.divider()
            st.markdown("### Explain an individual prediction")
            record_index = st.selectbox(
                "Select a record number to explain",
                options=list(range(len(results["predicted_labels"]))),
                format_func=lambda i: (
                    f"Record {i + 1} — {results['predicted_labels'][i]} "
                    f"({results['confidence'][i]:.1%})"
                ),
            )

            predicted_class = results["predicted_labels"][record_index]
            predicted_class_index = int(results["predicted_indices"][record_index])
            predicted_confidence = float(results["confidence"][record_index])

            st.markdown(f"#### Record {record_index + 1}: {predicted_class}")
            if str(predicted_class).strip().lower() == "normal":
                st.markdown(
                    '<div class="normal-box"><b>Predicted class: Normal</b><br>'
                    'The selected model classified this record as normal traffic. '
                    'This is a model prediction, not a guarantee that the traffic is safe.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="attack-box"><b>Predicted attack category: '
                    f'{predicted_class}</b><br>Model confidence: '
                    f'{predicted_confidence:.1%}</div>',
                    unsafe_allow_html=True,
                )

            prob_df = pd.DataFrame({
                "Class": results["class_names"],
                "Probability": results["probabilities"][record_index],
            }).sort_values("Probability", ascending=False)
            st.markdown("#### Model class probabilities")
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

            if st.button("Generate SHAP, LIME and IG explanations", type="primary", use_container_width=True):
                try:
                    X = results["X"]
                    x_row = X[record_index]
                    feature_names = results["feature_names"]
                    model = models[dataset][model_name]
                    background = get_background(backgrounds, dataset)

                    if background.shape[1] != 30:
                        raise ValueError(
                            f"Explanation background has {background.shape[1]} "
                            "features; expected 30."
                        )

                    method_values = {}

                    explanation_tabs = st.tabs(
                        ["SHAP", "LIME", "Integrated Gradients", "Human-readable explanation"]
                    )

                    with explanation_tabs[0]:
                        with st.spinner("Calculating Kernel SHAP values..."):
                            shap_values = get_shap_values(
                                model, background, x_row, model_name,
                                predicted_class_index
                            )
                            method_values["SHAP"] = shap_values
                        st.write(
                            "SHAP estimates how each selected feature contributes "
                            "to the predicted class score relative to the saved "
                            "background records."
                        )
                        fig = plot_attributions(
                            shap_values, feature_names,
                            f"SHAP feature contributions — {predicted_class}"
                        )
                        st.pyplot(fig)
                        plt.close(fig)
                        shap_table = pd.DataFrame({
                            "Feature": feature_names,
                            "Human-readable meaning": [
                                human_feature_name(f) for f in feature_names
                            ],
                            "SHAP value": shap_values,
                        })
                        shap_table["Absolute contribution"] = shap_table["SHAP value"].abs()
                        st.dataframe(
                            shap_table.sort_values(
                                "Absolute contribution", ascending=False
                            ).head(15),
                            use_container_width=True,
                            hide_index=True,
                        )

                    with explanation_tabs[1]:
                        with st.spinner("Generating LIME local explanation..."):
                            lime_values = explain_with_lime(
                                background, x_row, feature_names,
                                results["class_names"], model, model_name
                            )
                        st.write(
                            "LIME fits a local interpretable approximation around "
                            "this record. Positive/negative weights show the local "
                            "direction of influence in LIME's explanation."
                        )
                        lime_df = pd.DataFrame(
                            lime_values, columns=["Feature condition", "LIME weight"]
                        )
                        st.dataframe(lime_df, use_container_width=True, hide_index=True)
                        fig, ax = plt.subplots(figsize=(8, 4.5))
                        plot_df = lime_df.copy()
                        ax.barh(plot_df["Feature condition"], plot_df["LIME weight"])
                        ax.axvline(0, linewidth=0.8)
                        ax.set_title(f"LIME local explanation — {predicted_class}")
                        ax.set_xlabel("Local explanation weight")
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)

                        # Approximate feature-level vector from LIME's displayed conditions
                        lime_feature_vector = np.zeros(len(feature_names), dtype=float)
                        for condition, weight in lime_values:
                            for i, feature in enumerate(feature_names):
                                if feature in condition:
                                    lime_feature_vector[i] += float(weight)
                        method_values["LIME"] = lime_feature_vector

                    with explanation_tabs[2]:
                        with st.spinner("Calculating Integrated Gradients..."):
                            ig_values = explain_with_ig(
                                model,
                                x_row,
                                np.mean(background, axis=0).astype(np.float32),
                                model_name,
                                predicted_class_index,
                                steps=128,
                            )
                            method_values["IG"] = ig_values
                        st.write(
                            "Integrated Gradients attributes the selected class score "
                            "to input features by integrating gradients from the "
                            "saved-background mean baseline to this record."
                        )
                        fig = plot_attributions(
                            ig_values, feature_names,
                            f"Integrated Gradients — {predicted_class}"
                        )
                        st.pyplot(fig)
                        plt.close(fig)
                        ig_table = pd.DataFrame({
                            "Feature": feature_names,
                            "Human-readable meaning": [
                                human_feature_name(f) for f in feature_names
                            ],
                            "IG attribution": ig_values,
                        })
                        ig_table["Absolute attribution"] = ig_table["IG attribution"].abs()
                        st.dataframe(
                            ig_table.sort_values(
                                "Absolute attribution", ascending=False
                            ).head(15),
                            use_container_width=True,
                            hide_index=True,
                        )

                    with explanation_tabs[3]:
                        summary = build_human_summary(
                            dataset,
                            predicted_class,
                            predicted_confidence,
                            method_values,
                            feature_names,
                        )
                        st.markdown("#### What the model's decision means")
                        st.write(summary)
                        st.caption(
                            "The explanation describes model behaviour. It does not "
                            "establish causation or independently confirm an intrusion."
                        )

                    st.session_state["last_explanation"] = {
                        "record_index": record_index,
                        "predicted_class": predicted_class,
                        "confidence": predicted_confidence,
                    }

                except Exception as exc:
                    st.error(
                        "An explanation could not be generated. The prediction "
                        "may still be available, but this XAI result must not be "
                        "presented as verified."
                    )
                    st.exception(exc)

    else:
        st.subheader("About the Project")
        st.markdown(
            """
            **Project title:** Explainable Deep Learning-Based Network Intrusion
            Detection Using NSL-KDD and UNSW-NB15 Datasets.

            **Objective:** Develop a deep learning-based network intrusion
            detection system and improve transparency by explaining model
            predictions using three Explainable AI techniques.

            **Datasets**
            - NSL-KDD
            - UNSW-NB15

            **Deep learning models**
            - Deep Neural Network (DNN)
            - One-Dimensional Convolutional Neural Network (1D-CNN)
            - Two-Dimensional Convolutional Neural Network (2D-CNN)

            **Explainable AI methods**
            - SHAP: feature contributions using Shapley-value-based explanations.
            - LIME: local interpretable approximation for an individual prediction.
            - Integrated Gradients: gradient-based feature attribution for deep models.

            **Important:** This is a research demonstration tool. Its outputs
            should be interpreted as model predictions and explanations, not as
            definitive forensic confirmation of malicious activity.
            """
        )

    st.divider()
    st.caption(
        "Explainable AI-Based Network Intrusion Detection | Research demonstration"
    )


if __name__ == "__main__":
    main()
