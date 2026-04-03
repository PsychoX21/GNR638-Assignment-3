.PHONY: setup mock train train-sgd compare compare-sgd report clean clean-report

ifeq ($(OS),Windows_NT)
    RM_DIR  = if exist $(1) rmdir /s /q $(1)
    RM_FILE = if exist $(1) del /q $(1)
else
    RM_DIR  = rm -rf $(1)
    RM_FILE = rm -f $(1)
endif

setup:
	pip install -r requirements.txt

mock:
	python compare.py --mock --epochs 2 --batch-size 2

train:
	python main.py --epochs 12 --batch-size 16 --image-set trainval

train-sgd:
	python main.py --epochs 12 --batch-size 16 --image-set trainval --optimizer sgd --lr 0.01

compare:
	python compare.py --epochs 12 --batch-size 16 --image-set trainval

compare-sgd:
	python compare.py --epochs 12 --batch-size 16 --image-set trainval --optimizer sgd --lr 0.01

report:
	pdflatex report.tex
	pdflatex report.tex

clean:
	$(call RM_DIR,__pycache__)

clean-data:
	$(call RM_DIR,data)

clean-results:
	$(call RM_DIR,results)

clean-report:
	$(call RM_FILE,report.aux)
	$(call RM_FILE,report.log)
	$(call RM_FILE,report.out)
	$(call RM_FILE,report.toc)
	$(call RM_FILE,report.pdf)