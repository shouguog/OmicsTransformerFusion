#!/bin/bash
#SBATCH --job-name=main_program
#SBATCH --output=main_program_%j.log    # Redirects stdout to results_JOBID.log

#sbatch --partition=gpu --gres=gpu:v100:1 runScript.sh
#sbatch --partition=gpu --gres=gpu:v100:1 --mem=100gb --time=200:00:00 runScript.sh
source /data/gaos2/spatial/condaenv/etc/profile.d/conda.sh && source /data/gaos2/spatial/condaenv/etc/profile.d/mamba.sh
mamba activate HiOmicsFormer
#python run_single_withPathology.py --dataset BRCA_mogonet_mRNAMethPA --encoder GAT
#python run_single_withPathology.py --dataset BRCA_mogonet_mRNAMethPA --encoder SAGE
#python run_single_withPathology.py --dataset BRCA_mogonet_mRNAMethPA --encoder GIN
#python run_single_withPathology.py --dataset LGG_mogonet_mRNAMethPA --encoder GAT
#python run_single_withPathology.py --dataset LGG_mogonet_mRNAMethPA --encoder SAGE
#python run_single_withPathology.py --dataset LGG_mogonet_mRNAMethPA --encoder GIN

python run_single_withPathology_recordtest.py --dataset BRCA_mogonet_mRNAMethPA --encoder GAT
python run_single_withPathology_recordtest.py --dataset BRCA_mogonet_mRNAMethPA --encoder SAGE
python run_single_withPathology_recordtest.py --dataset BRCA_mogonet_mRNAMethPA --encoder GIN
python run_single_withPathology_recordtest.py --dataset LGG_mogonet_mRNAMethPA --encoder GAT
python run_single_withPathology_recordtest.py --dataset LGG_mogonet_mRNAMethPA --encoder SAGE
python run_single_withPathology_recordtest.py --dataset LGG_mogonet_mRNAMethPA --encoder GIN

mamba deactivate

