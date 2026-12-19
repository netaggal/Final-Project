from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# Configuration
# ============================================================

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "Data"
TABLES = DATA

MODALITIES = {
    "Audio only": "audio",
    "Visual only": "visual",
    "Audiovisual": "audiovisual",
}

EMOTIONS = [
    "anger", "disgust", "fear",
    "happy", "neutral", "sad"
]

VOTE_COLUMNS = [f"votes_{e}" for e in EMOTIONS]

st.set_page_config(
    page_title="AI emotions Explorer",
    page_icon=str(PROJECT / "logo.png"),
    layout="wide", 
)

st.title("CREMA-D Dataset Explorer")
st.caption(
    "Explore recordings, intended emotions, "
    "human perceptions, and modality differences."
)


# ============================================================
# Load data
# ============================================================

@st.cache_data
def load_tables():
    clips = pd.read_excel(TABLES / "clips.xlsx")
    consensus = pd.read_excel(TABLES / "human_consensus.xlsx")
    ratings = pd.read_excel(TABLES / "human_ratings.xlsx")

    return clips, consensus, ratings


try:
    clips, consensus, ratings = load_tables()
except Exception as exc:
    st.error(f"Unable to load dataset: {exc}")
    st.stop()

# ============================================================
# Helpers
# ============================================================

def resolve_media_path(row):
    relative = Path(str(row["media_path"]))

    if row["path_root"] == "CREMA-D":
        return ORIGINAL / relative

    if row["path_root"] == "EmotionAI_Project/data":
        return DATA / relative

    raise ValueError(
        f"Unknown media path root: {row['path_root']}"
    )


def show_value(value):
    return "Not available" if pd.isna(value) else str(value)


def get_consensus(clip_id, modality):
    result = consensus[
        (consensus["clip_id"] == clip_id)
        & (consensus["modality"] == modality)
    ]

    if result.empty:
        return None

    return result.iloc[0]


def get_manifest(clip_id, modality):
    result = manifest[
        (manifest["clip_id"] == clip_id)
        & (manifest["modality"] == modality)
    ]

    if result.empty:
        return None

    return result.iloc[0]


def play_media(clip_id, modality):
    if modality == "audio":
        path = DATA / "AudioWAV" / f"{clip_id}.wav"
    elif modality == "visual":
        path = DATA / "videos_visual_only" / f"{clip_id}.mp4"
    else:
        path = DATA / "videos_mp4" / f"{clip_id}.mp4"

    if not path.is_file():
        st.error(f"Media file not found: {path}")
        return

    if modality == "audio":
        st.audio(str(path), format="audio/wav")
    else:
        st.video(str(path), format="video/mp4")

def show_consensus(clip_id, modality):
    result = get_consensus(clip_id, modality)

    if result is None:
        st.warning("No consensus data available.")
        return

    n = result["n_ratings"]
    majority = result["majority_emotion"]
    agreement = result["agreement"]
    tied = result.get("is_tie", False)
    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Human ratings",
        int(n) if pd.notna(n) else 0
    )

    if pd.notna(tied) and bool(tied):
        c2.metric("Majority emotion", "Tie")
    else:
        c2.metric(
            "Majority emotion",
            show_value(majority)
        )

    c3.metric(
        "Agreement",
        f"{agreement:.1%}"
        if pd.notna(agreement)
        else "N/A"
    )

    def get_votes(emotion):
        for col_name in [f"votes_{emotion}", emotion, f"{emotion}_votes", f"count_{emotion}"]:
            if col_name in result.index and pd.notna(result[col_name]):
                return int(result[col_name])
        return 0

    vote_counts = pd.DataFrame({
        "Emotion": EMOTIONS,
        "Votes": [get_votes(e) for e in EMOTIONS]
    })
    st.bar_chart(
        vote_counts.set_index("Emotion"),
        y="Votes",
        horizontal=True,
    )

    if pd.notna(tied) and bool(tied):
        st.info(
            "Multiple emotions received the same "
            "highest number of votes. "
            "No unique majority label was assigned."
        )


# ============================================================
# Sidebar filters
# ============================================================

st.sidebar.header("Dataset filters")

emotion_options = sorted(
    clips["intended_emotion"].dropna().unique()
)

selected_emotions = st.sidebar.multiselect(
    "Intended emotion",
    emotion_options,
    default=emotion_options,
)

filtered = clips[
    clips["intended_emotion"].isin(selected_emotions)
].copy()

actor_options = sorted(
    filtered["actor_id"].dropna().unique()
)

selected_actors = st.sidebar.multiselect(
    "Actor ID",
    actor_options,
)

if selected_actors:
    filtered = filtered[
        filtered["actor_id"].isin(selected_actors)
    ]

sentence_options = sorted(
    filtered["sentence_code"].dropna().unique()
)

selected_sentences = st.sidebar.multiselect(
    "Sentence code",
    sentence_options,
)

if selected_sentences:
    filtered = filtered[
        filtered["sentence_code"].isin(
            selected_sentences
        )
    ]

if "split" in filtered.columns:
    split_options = sorted(
        filtered["split"].dropna().unique()
    )

    selected_splits = st.sidebar.multiselect(
        "Dataset split",
        split_options,
        default=split_options,
    )

    filtered = filtered[
        filtered["split"].isin(selected_splits)
    ]


# ============================================================
# Overview
# ============================================================

st.subheader("Dataset overview")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Filtered recordings", len(filtered))
m2.metric("Actors", filtered["actor_id"].nunique())
m3.metric("Available modalities", 3)
m4.metric("Original response rows", len(ratings))

if filtered.empty:
    st.warning("No recordings match the selected filters.")
    st.stop()


# ============================================================
# Clip selection
# ============================================================

st.divider()
st.subheader("Recording explorer")

clip_id = st.selectbox(
    "Select recording",
    sorted(filtered["clip_id"].unique()),
)

clip = filtered[
    filtered["clip_id"] == clip_id
].iloc[0]

details = {
    "Clip ID": clip["clip_id"],
    "Actor ID": clip["actor_id"],
    "Intended emotion": clip["intended_emotion"],
    "Intensity": clip.get("intensity_code", clip.get("intensity", "Not available")),
    "Sentence": clip["sentence_code"],
}

for col in ["age", "sex", "race", "ethnicity", "split"]:
    if col in clip.index:
        details[col.capitalize()] = clip[col]

with st.expander("Recording metadata", expanded=True):
    st.dataframe(
        pd.DataFrame(
            [
                {"Field": key, "Value": show_value(value)}
                for key, value in details.items()
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )


# ============================================================
# Modality playback and labels
# ============================================================

tab_audio, tab_visual, tab_av = st.tabs(
    ["🔊 Audio only", "🎥 Visual only", "🎬 Audiovisual"]
)

for tab, modality in [
    (tab_audio, "audio"),
    (tab_visual, "visual"),
    (tab_av, "audiovisual"),
]:
    with tab:
        st.subheader(
            {
                "audio": "Audio-only condition",
                "visual": "Visual-only condition",
                "audiovisual": "Audiovisual condition",
            }[modality]
        )

        play_media(clip_id, modality)

        st.markdown("#### Human emotion judgments")
        show_consensus(clip_id, modality)


# ============================================================
# Compare modalities
# ============================================================

st.divider()
st.subheader("Modality comparison")

comparison = consensus[
    consensus["clip_id"] == clip_id
].copy()

comparison_columns = [
    "modality",
    "n_ratings",
    "majority_emotion",
    "agreement",
    "is_tie",
]

existing_cols = [c for c in comparison_columns if c in comparison.columns]
st.dataframe(
    comparison[existing_cols],
    hide_index=True,
    use_container_width=True,
)

st.caption(
    "Agreement is the fraction of valid votes "
    "received by the most frequently selected emotion. "
    "It is not model accuracy."
)


# ============================================================
# Individual human ratings
# ============================================================

st.divider()
st.subheader("Individual human responses")

selected_modality_name = st.selectbox(
    "Filter responses by modality",
    ["All modalities"] + list(MODALITIES.keys()),
)

clip_ratings = ratings[
    ratings["clip_id"] == clip_id
].copy()

if selected_modality_name != "All modalities":
    selected_modality = MODALITIES[
        selected_modality_name
    ]

    clip_ratings = clip_ratings[
        clip_ratings["modality"] == selected_modality
    ]

st.write(
    f"Showing {len(clip_ratings):,} original response rows."
)

st.dataframe(
    clip_ratings,
    hide_index=True,
    use_container_width=True,
)

st.download_button(
    "Download responses for this recording",
    data=clip_ratings.to_csv(index=False).encode(
        "utf-8-sig"
    ),
    file_name=f"{clip_id}_human_responses.csv",
    mime="text/csv",
)


# ============================================================
# Raw dataset preview
# ============================================================

with st.expander("Preview filtered clip metadata"):
    st.dataframe(
        filtered,
        hide_index=True,
        use_container_width=True,
    )

st.caption(
    "Source: CREMA-D. Original human responses are "
    "preserved separately from aggregated consensus labels."
)
