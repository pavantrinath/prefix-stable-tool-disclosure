.PHONY: all assets pdf clean

all: pdf

assets:
	python3 ../scripts/generate_paper_assets.py \
	  --main-results ../results/iclr_final_main.json \
	  --per-turn-results ../results/iclr_final_main_per_turn.json \
	  --ablation-glob '../results/ablation4_toolout_*.json' \
	  --gpu-overlay data/gpu_vllm_main.json \
	  --paper-dir .

pdf:
	pdflatex -interaction=nonstopmode main.tex
	bibtex main || true
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.pdf
