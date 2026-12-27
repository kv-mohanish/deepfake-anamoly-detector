import streamlit as st
from detector import predict, InvalidImage

st.set_page_config(page_title="Image Anomaly Detector",page_icon="🔍",layout="centered")
st.markdown("# Image anomaly detector")
st.caption("VGG16 image embeddings • StandardScaler • One-Class SVM")
st.warning("Research prototype: an anomaly score is not a deepfake probability or proof that an image is authentic. Do not use as a sole basis for decisions about people.")
mode=st.radio("Image source",["Upload","Camera"],horizontal=True)
image=st.file_uploader("Image",type=["jpg","jpeg","png","webp"]) if mode=="Upload" else st.camera_input("Take a photo")
if image is not None:
    st.image(image,width=320)
    if st.button("Analyze image"):
        try:
            with st.spinner("Extracting features and scoring…"):
                score=predict(image.getvalue())
            st.metric("Anomaly score",f"{score:.4f}")
            if score<0:
                st.warning("Outside the model's learned distribution")
            else:
                st.success("Within the model's learned distribution")
        except InvalidImage as exc:
            st.error(str(exc))
        except Exception:
            st.error("Inference unavailable. Check model files, dependencies, and access to VGG16 weights.")
