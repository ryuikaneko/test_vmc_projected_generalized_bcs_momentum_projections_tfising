#!/bin/bash

source ${HOME}/miniconda3/etc/profile.d/conda.sh ; conda activate ml

python plot_tfising_size_scaling.py \
  ../2d_square_tfising \
  --reference-2d _exact_ene_2d \
  --outdir vmc_tfising_size_scaling | tee _log

conda deactivate

