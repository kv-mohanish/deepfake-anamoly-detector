import streamlit as st
from detector import DEFAULT, InvalidImage, ModelBusy, ModelUnavailable

st.set_page_config(page_title="Verity | Image Anomaly Lab",page_icon="🔍",layout="centered")
st.title("Verity · Visual Anomaly Lab")
metadata=DEFAULT.metadata()
st.caption(f"{metadata['feature_extractor']} • One-Class SVM • {metadata['model_version']}")
st.warning(metadata["limitations"]+" Do not use as a sole basis for decisions about people.")
mode=st.radio("Image source",["Upload","Camera"],horizontal=True)
image=st.file_uploader("Image",type=["jpg","jpeg","png","webp"]) if mode=="Upload" else st.camera_input("Take a photo")
if image is not None:
    # Avoid decoding an unvalidated image in the preview path.
    try:
        from detector import decode_image
        preview=decode_image(image.getvalue())
        st.image(preview,width=320)
        if st.button("Analyze image"):
            with st.spinner("Extracting features and scoring…"):
                score=DEFAULT.predict(image.getvalue())
            threshold=metadata["threshold"]
            st.metric("Anomaly score",f"{score:.4f}")
            if score<threshold:
                st.warning("Statistical outlier")
            else:
                st.success("Within learned distribution (not proof of authenticity)")
            st.json({"score":score,"threshold":threshold,"model_version":metadata["model_version"]})
    except InvalidImage as exc:
        st.error(str(exc))
    except (ModelUnavailable,ModelBusy):
        st.error("Inference unavailable or busy. Please retry after checking model readiness.")
