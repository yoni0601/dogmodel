"""Orange3 .pkcls -> dog_model.npz 변환 스크립트 (Orange3가 설치된 환경에서 실행).
앱 배포 시에는 Orange3 없이 변환된 npz만 사용합니다."""
import pickle
import numpy as np

with open("Dog_model.pkcls", "rb") as f:
    model = pickle.load(f)

sk = model.skl_model
classes = model.domain.class_var.values
np.savez_compressed(
    "dog_model.npz",
    coef=sk.coef_.astype(np.float32),
    intercept=sk.intercept_.astype(np.float32),
    classes=np.array(classes),
)
print("saved:", sk.coef_.shape, list(classes))
