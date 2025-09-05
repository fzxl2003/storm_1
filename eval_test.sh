env_name=Freeway

CUDA_VISIBLE_DEVICES=0 \
python -u eval.py \
    -env_name "ALE/${env_name}-v5" \
    -run_name "test" \
    -seed "1" \
    -config_path "config_files/STORM.yaml"