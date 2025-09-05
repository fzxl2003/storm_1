#只调用cuda1
export CUDA_VISIBLE_DEVICES=1
env_name=Freeway
python -u train.py \
    -n "test" \
    -seed 1 \
    -config_path "config_files/STORM.yaml" \
    -env_name "ALE/${env_name}-v5" \
    -trajectory_path "D_TRAJ/${env_name}.pkl" 