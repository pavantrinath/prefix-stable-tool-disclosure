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
	pdflatex -interaction=nonstopmode main_anon.tex
	bibtex main_anon || true
	pdflatex -interaction=nonstopmode main_anon.tex
	pdflatex -interaction=nonstopmode main_anon.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.pdf \
	      main_anon.aux main_anon.bbl main_anon.blg main_anon.log main_anon.out main_anon.toc main_anon.pdf
