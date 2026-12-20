import csv
import io
import os
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import streamlit as st
import torch
from PIL import Image
from torchvision import models

st.set_page_config(
    page_title="VISION-FRAME AI",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 VISION-FRAME AI")
st.subheader("PyTorch-powered video analysis and visual research")
st.caption(
    "A computer-vision prototype combining ImageNet classification, "
    "optional CLIP zero-shot matching, and optional OCR."
)

DEFAULT_LABELS = """a person
a group of people
a dog
a cat
a bird
a car
a building
a landscape
food
a computer screen
a cartoon illustration
a comic book page
a Christmas tree
a Christmas decoration
text or a document
a sports scene
a street scene
an indoor room
a product
an animal"""

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="Loading the ResNet18 baseline model...")
def load_resnet():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.eval()
    model.to(DEVICE)
    return model, weights.transforms(), weights.meta["categories"]


@st.cache_resource(show_spinner="Downloading/loading CLIP model (first run may take a while)...")
def load_clip():
    from transformers import CLIPModel, CLIPProcessor

    model_id = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id)
    model.eval()
    model.to(DEVICE)
    return model, processor


def read_video_frames(video_bytes, suffix, interval, max_frames):
    temp_path = None
    frames = []
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(video_bytes)
            temp_path = temp.name

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise ValueError("OpenCV could not open this video file.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not fps or fps <= 0 or not total_frames or total_frames <= 0:
            cap.release()
            raise ValueError("The video duration or frame rate could not be read.")

        duration = total_frames / fps
        timestamps = list(range(0, max(1, int(duration) + 1), interval))
        if len(timestamps) > max_frames:
            step = max(1, len(timestamps) // max_frames)
            timestamps = timestamps[::step][:max_frames]

        for timestamp in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append((timestamp, Image.fromarray(frame)))

        cap.release()
        return duration, frames
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def resnet_predict(model, transform, categories, image):
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits[0], dim=0)
        values, indices = torch.topk(probs, k=3)
    return [
        (categories[index.item()], round(value.item() * 100, 2))
        for value, index in zip(values, indices)
    ]


def clip_predict(model, processor, image, labels):
    inputs = processor(
        text=[f"a photo of {label}" for label in labels],
        images=image,
        return_tensors="pt",
        padding=True,
    )
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0]
        values, indices = torch.topk(probs, k=min(3, len(labels)))
    return [
        (labels[index.item()], round(value.item() * 100, 2))
        for value, index in zip(values, indices)
    ]


def configure_tesseract():
    """Find the Tesseract executable on Windows or use an explicit environment path."""
    import pytesseract

    configured = os.environ.get("TESSERACT_CMD")
    candidates = [
        configured,
        r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe",
        r"C:\\Program Files (x86)\\Tesseract-OCR\\tesseract.exe",
    ]

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            pytesseract.pytesseract.tesseract_cmd = candidate
            break

    # Raises a clear error here if Tesseract is not installed or discoverable.
    pytesseract.get_tesseract_version()
    return pytesseract


def extract_ocr(image, language="eng"):
    """Extract text using Tesseract; language needs matching traineddata files."""
    pytesseract = configure_tesseract()
    return pytesseract.image_to_string(image, lang=language).strip()


with st.sidebar:
    st.header("Analysis settings")
    interval = st.slider(
        "Sample one frame every (seconds)",
        min_value=1,
        max_value=15,
        value=2,
    )
    max_frames = st.slider(
        "Maximum frames to analyse",
        min_value=5,
        max_value=100,
        value=30,
        step=5,
    )
    use_clip = st.checkbox("Enable CLIP semantic matching", value=True)
    use_ocr = st.checkbox("Try OCR text extraction", value=False)
    ocr_language_label = st.selectbox(
        "OCR text language",
        [
            "Hindi + English + Japanese",
            "Hindi + English",
            "Japanese + English",
            "Hindi + Japanese",
            "Hindi only",
            "English only",
            "Japanese only",
        ],
        index=0,
        disabled=not use_ocr,
        help=(
            "Install the matching Tesseract language data: Hindi=hin, "
            "English=eng, Japanese=jpn."
        ),
    )
    ocr_language = {
        "Hindi + English + Japanese": "hin+eng+jpn",
        "Hindi + English": "hin+eng",
        "Japanese + English": "jpn+eng",
        "Hindi + Japanese": "hin+jpn",
        "Hindi only": "hin",
        "English only": "eng",
        "Japanese only": "jpn",
    }[ocr_language_label]
    labels_text = st.text_area(
        "CLIP candidate descriptions (one per line)",
        value=DEFAULT_LABELS,
        height=220,
        help="CLIP ranks these descriptions. Use clear, distinct labels.",
    )

st.info(
    f"Running on **{DEVICE.type.upper()}**. "
    "The first run may download pretrained model weights."
)

uploaded = st.file_uploader(
    "Upload a video",
    type=["mp4", "mov", "avi", "m4v"],
)

if uploaded is not None:
    st.video(uploaded)
    if st.button("🚀 Analyse video", type="primary", use_container_width=True):
        labels = [line.strip() for line in labels_text.splitlines() if line.strip()]
        if use_clip and len(labels) < 2:
            st.error("Enter at least two CLIP descriptions, one per line.")
            st.stop()

        try:
            resnet, transform, categories = load_resnet()
            clip_model = clip_processor = None
            clip_error = None

            if use_ocr:
                try:
                    pytesseract = configure_tesseract()
                    installed_languages = pytesseract.get_languages(config="")
                    needed = set(ocr_language.split("+"))
                    missing = sorted(needed - set(installed_languages))
                    if missing:
                        raise RuntimeError(
                            "Tesseract language data missing: "
                            + ", ".join(missing)
                            + ". Install the matching traineddata files (hin, eng, jpn), "
                              "then restart the app."
                        )
                except Exception as exc:
                    st.error(
                        "OCR setup problem. Install the Tesseract OCR application "
                        "and the selected language data. Details: " + str(exc)
                    )
                    st.stop()

            if use_clip:
                try:
                    clip_model, clip_processor = load_clip()
                except Exception as exc:
                    clip_error = str(exc)
                    st.warning(
                        "CLIP could not be loaded. ResNet18 analysis will still run. "
                        f"Details: {clip_error}"
                    )

            with st.spinner("Extracting video frames..."):
                duration, frames = read_video_frames(
                    uploaded.getvalue(),
                    Path(uploaded.name).suffix or ".mp4",
                    interval,
                    max_frames,
                )

            if not frames:
                st.error("No readable frames were extracted from this video.")
                st.stop()

            st.write(f"**Video duration:** {duration:.1f} seconds")
            progress = st.progress(0, text="Analysing sampled frames...")
            results = []

            for i, (timestamp, image) in enumerate(frames):
                baseline = resnet_predict(resnet, transform, categories, image)
                semantic = None
                if clip_model is not None:
                    semantic = clip_predict(
                        clip_model, clip_processor, image, labels
                    )
                ocr_text = extract_ocr(image, language=ocr_language) if use_ocr else ""

                results.append({
                    "timestamp": timestamp,
                    "image": image,
                    "resnet": baseline,
                    "clip": semantic,
                    "ocr": ocr_text,
                })
                progress.progress(
                    (i + 1) / len(frames),
                    text=f"Analysed {i + 1} of {len(frames)} frames",
                )

            progress.empty()
            st.success("Analysis completed.")

            st.header("Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Frames analysed", len(results))
            col2.metric("Video duration", f"{duration:.1f} sec")
            most_common = Counter(
                item["resnet"][0][0] for item in results
            ).most_common(1)[0][0]
            col3.metric("Most common ResNet18 label", most_common)

            if clip_model is not None:
                st.caption(
                    "CLIP results are similarity-based rankings among your "
                    "candidate descriptions, not calibrated probabilities."
                )

            st.header("Frame-by-frame results")
            for item in results:
                with st.expander(f"Frame at {item['timestamp']} seconds"):
                    left, right = st.columns([1, 1])
                    with left:
                        st.image(item["image"], caption="Sampled frame", use_container_width=True)
                    with right:
                        st.markdown("**ResNet18 — ImageNet baseline**")
                        for label, score in item["resnet"]:
                            st.write(f"- {label}: **{score:.2f}%**")

                        if item["clip"]:
                            st.markdown("**CLIP — semantic matching**")
                            for label, score in item["clip"]:
                                st.write(f"- {label}: **{score:.2f}%**")

                        if use_ocr:
                            st.markdown(f"**OCR text ({ocr_language_label})**")
                            st.text(item["ocr"] or "No text detected in this frame.")

            st.header("Export results")
            csv_buffer = io.StringIO()
            writer = csv.writer(csv_buffer)
            header = [
                "timestamp_seconds",
                "resnet_top1",
                "resnet_top1_score_percent",
                "resnet_top2",
                "resnet_top2_score_percent",
                "resnet_top3",
                "resnet_top3_score_percent",
            ]
            if clip_model is not None:
                header += [
                    "clip_top1",
                    "clip_top1_score_percent",
                    "clip_top2",
                    "clip_top2_score_percent",
                    "clip_top3",
                    "clip_top3_score_percent",
                ]
            if use_ocr:
                header.append(f"ocr_text_{ocr_language.replace('+', '_')}")
            writer.writerow(header)

            for item in results:
                row = [item["timestamp"]]
                for label, score in item["resnet"]:
                    row += [label, score]
                if clip_model is not None:
                    for label, score in item["clip"]:
                        row += [label, score]
                if use_ocr:
                    row.append(item["ocr"].replace("\n", " "))
                writer.writerow(row)

            st.download_button(
                "⬇️ Download CSV research report",
                data=csv_buffer.getvalue().encode("utf-8-sig"),
                file_name="vision_frame_analysis.csv",
                mime="text/csv",
                use_container_width=True,
            )

            st.caption(
                "Research note: ResNet18 is a supervised ImageNet classifier. "
                "CLIP performs zero-shot image–text similarity against the "
                "candidate descriptions entered in the sidebar. Results should "
                "be evaluated against manually labelled ground truth before "
                "making accuracy claims."
            )

        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.exception(exc)
else:
    st.markdown(
        """
        ### What this prototype can do
        - Extract frames from an uploaded video at a configurable interval.
        - Run a pretrained PyTorch ResNet18 baseline classifier.
        - Optionally compare frames with text descriptions using CLIP.
        - Optionally extract printed Hindi, English, Japanese, or mixed Hindi-English-Japanese text using Tesseract OCR (after installing the required language data).
        - Export frame-level results as a CSV report.
        """
    )
