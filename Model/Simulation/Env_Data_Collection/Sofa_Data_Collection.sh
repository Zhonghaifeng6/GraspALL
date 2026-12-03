#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT" || exit 1

random_flag=True   # define whether to use random stir (random pick random place) or random pick model place
model_path=None   # if random pick model place, define the model path, else set 'None'
rgb_flag=True   # define whether to collect rgb image
gif_flag=False   # define whether to collect gif image

collect_epoch=800  # define the number of epochs to collect data




for ((i=0; i<collect_epoch; i++))
do
    echo "正在执行第 $((i+1)) 个epoch（总共有 $collect_epoch 个）"
    
    /home/hanwenshuo/isaacsim_2023/python.sh Env_Data_Collection/Sofa_Data_Collection.py $random_flag $model_path $rgb_flag $gif_flag

    sleep 5
done
