import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision import models, transforms

st.set_page_config(page_title="강아지 품종 분류기", page_icon="🐶", layout="centered")

KOREAN = {
    "Beagle": "비글",
    "Boxer": "복서",
    "Bulldog": "불독",
    "Dachshund": "닥스훈트",
    "German_Shepherd": "저먼 셰퍼드",
    "Golden_Retriever": "골든 리트리버",
    "Labrador_Retriever": "래브라도 리트리버",
    "Poodle": "푸들",
    "Rottweiler": "로트와일러",
    "Yorkshire_Terrier": "요크셔 테리어",
}


@st.cache_resource(show_spinner="모델을 불러오는 중입니다...")
def load_models():
    # 1) Orange3에서 만든 로지스틱 회귀 가중치 (dog_model.npz)
    data = np.load("dog_model.npz")
    clf = {
        "coef": data["coef"].astype(np.float64),
        "intercept": data["intercept"].astype(np.float64),
        "classes": [str(c) for c in data["classes"]],
    }
    # 2) 이미지 임베더: Inception v3 (2048차원, Orange의 Image Embedding과 동일 계열)
    net = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval()
    return clf, net


PREPROCESS = transforms.Compose(
    [
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def predict(image: Image.Image):
    clf, net = load_models()
    x = PREPROCESS(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        emb = net(x).numpy().astype(np.float64)  # (1, 2048)
    z = emb @ clf["coef"].T + clf["intercept"]
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return clf["classes"], p[0]


st.title("🐶 강아지 품종 분류기")
st.caption("Orange3로 학습한 로지스틱 회귀 모델 기반 · 10개 품종 분류")

tab_upload, tab_camera = st.tabs(["📁 사진 업로드", "📷 카메라"])
with tab_upload:
    uploaded = st.file_uploader("강아지 사진을 올려주세요", type=["jpg", "jpeg", "png", "webp"])
with tab_camera:
    shot = st.camera_input("사진 찍기")

source = uploaded or shot
if source is not None:
    image = Image.open(source)
    st.image(image, caption="입력 이미지", use_container_width=True)

    with st.spinner("분석 중..."):
        classes, probs = predict(image)

    order = np.argsort(probs)[::-1]
    best = order[0]
    st.subheader(f"결과: {KOREAN.get(classes[best], classes[best])}")
    st.metric("확률", f"{probs[best] * 100:.1f}%")
    if probs[best] < 0.5:
        st.warning("확신도가 낮습니다. 강아지가 잘 보이는 다른 사진으로 다시 시도해보세요.")

    st.write("상위 3개 후보")
    for i in order[:3]:
        name = f"{KOREAN.get(classes[i], classes[i])} ({classes[i].replace('_', ' ')})"
        st.write(name)
        st.progress(float(probs[i]))

    with st.expander("전체 확률 보기"):
        st.bar_chart({KOREAN.get(c, c): float(p) for c, p in zip(classes, probs)})
else:
    st.info("사진을 업로드하거나 카메라로 촬영하면 품종을 예측합니다.")

st.divider()
st.caption("이 앱은 학습한 10개 품종만 구분합니다. 다른 품종은 가장 비슷한 품종으로 표시될 수 있습니다.")
