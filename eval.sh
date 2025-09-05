
# 创建数组
ckpt_path=(
"BankHeist/addv_0.0_entropy1e-3/4"
# "BankHeistNoFrameskip/addv_0.0_entropy3e-4/1"
# "BankHeistNoFrameskip/addv_0.0_entropy3e-4/2"
# "BankHeistNoFrameskip/addv_0.0_entropy3e-4/3"
# "BankHeistNoFrameskip/addv_0.0_entropy3e-4/4"
# "BankHeistNoFrameskip/addv_0.0_entropy3e-4/5"

# "BankHeistNoFrameskip/addv_0.5_entropy3e-4/1"
# "BankHeistNoFrameskip/addv_0.5_entropy3e-4/2"
# "BankHeistNoFrameskip/addv_0.5_entropy3e-4/3"
# "BankHeistNoFrameskip/addv_0.5_entropy3e-4/4"
# "BankHeistNoFrameskip/addv_0.5_entropy3e-4/5"

# "DemonAttackNoFrameskip/addv_0.0_entropy3e-4/1"
# "DemonAttackNoFrameskip/addv_0.0_entropy3e-4/2"
# "DemonAttackNoFrameskip/addv_0.0_entropy3e-4/3"
# "DemonAttackNoFrameskip/addv_0.0_entropy3e-4/4"
# "DemonAttackNoFrameskip/addv_0.0_entropy3e-4/5"

# "DemonAttackNoFrameskip/addv_0.5_entropy3e-4/1"
# "DemonAttackNoFrameskip/addv_0.5_entropy3e-4/2"
# "DemonAttackNoFrameskip/addv_0.5_entropy3e-4/3"
# "DemonAttackNoFrameskip/addv_0.5_entropy3e-4/4"
# "DemonAttackNoFrameskip/addv_0.5_entropy3e-4/5"

# "BankHeistNoFrameskip/addv_0.0_entropy1e-3/1"
# "BankHeistNoFrameskip/addv_0.0_entropy1e-3/2"
# "BankHeistNoFrameskip/addv_0.0_entropy1e-3/3"
# "BankHeistNoFrameskip/addv_0.0_entropy1e-3/4"
# "BankHeistNoFrameskip/addv_0.0_entropy1e-3/5"

# "BankHeistNoFrameskip/addv_0.5_entropy1e-3/1"
# "BankHeistNoFrameskip/addv_0.5_entropy1e-3/2"
# "BankHeistNoFrameskip/addv_0.5_entropy1e-3/3"
# "BankHeistNoFrameskip/addv_0.5_entropy1e-3/4"
# "BankHeistNoFrameskip/addv_0.5_entropy1e-3/5"
)

MAX_JOBS=15
job_count=0
GPU_INDEX=1
for path in "${ckpt_path[@]}"; do
    env_name=$(echo $path | cut -d'/' -f1)
    #提取种子（最后的/之后的内容）
    seed=$(echo $path | awk -F'/' '{print $NF}')
    echo "Evaluating $env_name from path: $path with seed $seed"
    CUDA_VISIBLE_DEVICES=$GPU_INDEX \
    python -u eval.py \
        -env_name "ALE/${env_name}-v5" \
        -run_name "$path" \
        -seed "$seed" \
        -config_path "config_files/STORM.yaml" &
    ((job_count++))
    # 每10秒检查一次后台任务数
    while true; do
      running_jobs=$(jobs -rp | wc -l)
      if (( running_jobs < MAX_JOBS )); then
        break
      fi
      sleep 10
    done
done
# 等待所有剩余任务结束
wait