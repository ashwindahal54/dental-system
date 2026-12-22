ifeq ($(OS),Windows_NT)
PY := venv/Scripts/python.exe
ACTIVATE := venv/Scripts/activate
else
PY := venv/bin/python
ACTIVATE := source venv/bin/activate
endif

.PHONY: setup audit eda split convert detect classify api web clean

setup:
	python -m venv venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

audit:
	$(PY) -m src.data.audit

eda:
	$(PY) -m jupyter notebook notebooks/01_eda.ipynb

split:
	$(PY) -m src.data.split

convert:
	$(PY) -m src.data.convert

detect:
	$(PY) -m src.detection.train --weights yolo11n.pt --name yolo11n --epochs 15 --patience 8
	$(PY) -m src.detection.train --weights yolo11s.pt --name yolo11s --epochs 12 --batch 8 --patience 6
	$(PY) -m src.detection.train --weights rtdetr-l.pt --name rtdetr_l --epochs 5 --batch 4 --patience 4
	$(PY) -m src.detection.evaluate --weights runs/detect/yolo11s/weights/best.pt --name yolo11s --split val
	$(PY) -m src.detection.evaluate --weights runs/detect/yolo11s/weights/best.pt --name yolo11s --split test
	$(PY) -m src.detection.export --weights runs/detect/yolo11s/weights/best.pt

classify:
	$(PY) -m src.classification.train --model resnet50 --name resnet50 --epochs 15 --batch 32
	$(PY) -m src.classification.train --model vit_small_patch16_224 --name vit_small --epochs 12 --batch 16 --lr 0.0002
	$(PY) -m src.classification.evaluate --weights models/classification/vit_small/best.pt --name vit_small --split val
	$(PY) -m src.classification.evaluate --weights models/classification/vit_small/best.pt --name vit_small --split test
	$(PY) -m src.classification.gradcam --weights models/classification/vit_small/best.pt --name vit_small

api:
	$(PY) -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000

web:
	$(PY) -m streamlit run app/app.py

clean:
	$(PY) -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('src/__pycache__'), pathlib.Path('src/data/__pycache__'), pathlib.Path('src/utils/__pycache__')]]"
