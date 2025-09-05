
#!/bin/bash

# ====== GPU进程数量侦测，进程数小于3才继续 ======
get_gpu1_processes(){
  local index=$1
  #返回指定GPU的进程数
  gpu_proc_count=$(nvidia-smi | grep -E "^\| *${index} " | grep -Eo 'N/A  N/A' | wc -l)
  echo $gpu_proc_count
}
check_gpu_processes() {
  local max_num=$1
  while true; do
    # 统计所有GPU的进程数（排除无关行）
    gpu_proc_count=$(nvidia-smi | grep -Eo 'N/A  N/A' | wc -l)
    if (( gpu_proc_count < ${max_num} )); then
      echo "当前GPU总进程数: $gpu_proc_count，开始执行脚本。"
      break
    else
      echo "当前GPU总进程数: $gpu_proc_count，等待进程数降到${max_num}以下再继续..."
      sleep 10
    fi
  done
}

# check_gpu_processes



# 指定可用的GPU
GPUS=("0" "1" "2" "3")  # 根据实际可用GPU修改
GPU_COUNT=${#GPUS[@]}  
declare -A env_config

# 环境及其对应的参数配置
# 每个环境包含多个种子、value_scalar 和 entropy_coef 的组合


#BankHeist
BankHeist1="seed=1,value_scalar=0.0,entropy_coef=3e-4"
BankHeist2="seed=2,value_scalar=0.0,entropy_coef=3e-4"
BankHeist3="seed=3,value_scalar=0.0,entropy_coef=3e-4"
BankHeist4="seed=4,value_scalar=0.0,entropy_coef=3e-4"
BankHeist5="seed=5,value_scalar=0.0,entropy_coef=3e-4"

BankHeist6="seed=1,value_scalar=0.5,entropy_coef=3e-4"
BankHeist7="seed=2,value_scalar=0.5,entropy_coef=3e-4"
BankHeist8="seed=3,value_scalar=0.5,entropy_coef=3e-4"
BankHeist9="seed=4,value_scalar=0.5,entropy_coef=3e-4"
BankHeist10="seed=5,value_scalar=0.5,entropy_coef=3e-4"

env_config["BankHeist"]="$BankHeist5|$BankHeist6|$BankHeist7|$BankHeist8|$BankHeist9|$BankHeist10"
# env_config["BankHeist"]="$BankHeist1|$BankHeist2|$BankHeist3|$BankHeist4"

#BattleZone
BattleZone1="seed=1,value_scalar=0.0,entropy_coef=3e-4"
BattleZone2="seed=2,value_scalar=0.0,entropy_coef=3e-4"
BattleZone3="seed=3,value_scalar=0.0,entropy_coef=3e-4"
BattleZone4="seed=4,value_scalar=0.0,entropy_coef=3e-4"
BattleZone5="seed=5,value_scalar=0.0,entropy_coef=3e-4"

BattleZone6="seed=1,value_scalar=0.5,entropy_coef=3e-4"
BattleZone7="seed=2,value_scalar=0.5,entropy_coef=3e-4"
BattleZone8="seed=3,value_scalar=0.5,entropy_coef=3e-4"
BattleZone9="seed=4,value_scalar=0.5,entropy_coef=3e-4"
BattleZone10="seed=5,value_scalar=0.5,entropy_coef=3e-4"

env_config["BattleZone"]="$BattleZone1|$BattleZone2|$BattleZone3|$BattleZone4|$BattleZone5|$BattleZone6|$BattleZone7|$BattleZone8|$BattleZone9|$BattleZone10"


# 记录已运行的tensorboard_log_dir
log_file="addv.txt"

# 最大并发数
MAX_JOBS=8

run_deir() {
  local seed=$1
  local env_name=$2
  local gpu=$3
  local value_scalar=$4
  local entropy_coef=$5
  log_name="${env_name}/addv_${value_scalar}_entropy${entropy_coef}/${seed}"
  echo $log_dir
  # 检查是否已经记录过该tensorboard_log_dir
  if grep -q "$log_name" "$log_file"; then
    echo "跳过已运行的 tensorboard_log_dir: $log_name"
    return
  fi
  if grep -q "exit" "$log_file"; then
    echo "自动跳过"
    return
  fi

  CUDA_VISIBLE_DEVICES=$gpu \
  python -u train.py \
    -n "${env_name}/addv_${value_scalar}_entropy${entropy_coef}/${seed}" \
    -seed "${seed}" \
    -value_scalar "${value_scalar}" \
    -config_path "config_files/STORM.yaml" \
    -env_name "ALE/${env_name}-v5" \
    -trajectory_path "D_TRAJ/${env_name}.pkl" \
    -entropy_coef "${entropy_coef}" 
  # 记录日志
  # echo "$log_name" >> "$log_file"
}

export -f run_deir



job_count=0
for env_name in "${!env_config[@]}"; do
  IFS='|' read -r -a configs <<< "${env_config[$env_name]}"
  for config in "${configs[@]}"; do
    IFS=',' read -r -a params <<< "$config"
    seed=$(echo "${params[0]}" | cut -d'=' -f2)
    value_scalar=$(echo "${params[1]}" | cut -d'=' -f2)
    entropy_coef=$(echo "${params[2]}" | cut -d'=' -f2)

    echo "$env_name: seed=$seed, value_scalar=$value_scalar, entropy_coef=$entropy_coef"
    # gpu_index=$((job_count % GPU_COUNT))
    #监测所有GPU的进程数，选择一个进程最少的跑
    declare -A gpu_proc_counts
    min_proc=1000
    selected_gpu=0
    for ((i=0; i<GPU_COUNT; i++)); do
      gpu_index=$i
      proc_count=$(get_gpu1_processes $gpu_index)
      gpu_proc_counts[$gpu_index]=$proc_count
      if (( proc_count < min_proc )); then
        min_proc=$proc_count
        selected_gpu=$gpu_index
      fi
    done
    check_gpu_processes $MAX_JOBS
    run_deir "$seed" "$env_name" "${GPUS[$selected_gpu]}" "$value_scalar" "$entropy_coef" &
    ((job_count++))
    sleep 30


    # 每10秒检查一次后台任务数
    # while true; do
    #   running_jobs=$(jobs -rp | wc -l)
    #   if (( running_jobs < MAX_JOBS )); then
    #     break
    #   fi
    #   sleep 10
    # done
    
  done
done

wait