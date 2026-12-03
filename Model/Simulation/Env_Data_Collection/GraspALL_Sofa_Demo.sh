#!/bin/bash

# six intensities in desired order
intensities=(6000 3000 6000 3000 2300 1300)

# set whether to collect gif images: "True" or "False"
GIF_FLAG="False"

# define the number of epochs to collect data
# (this value will be rounded up to the nearest multiple of 6)
collect_epoch=600   # <- 修改为你想要的 epoch，总数会被向上调整为 6 的倍数

# enforce multiple-of-6
if (( collect_epoch % 6 != 0 )); then
    new_epoch=$(( ((collect_epoch + 5) / 6) * 6 ))
    echo "collect_epoch ($collect_epoch) is not a multiple of 6. Rounding up to $new_epoch."
    collect_epoch=$new_epoch
fi

echo "Running $collect_epoch epochs, cycling through intensities: ${intensities[*]}"

# path to your IsaacSim python launcher (adjust if needed)
PYTHON_LAUNCHER="/home/hanwenshuo/isaacsim_2023/python.sh"
PYTHON_SCRIPT="Env_Data_Collection/GraspALL_Sofa_Demo_sh.py"

for ((i=0; i<collect_epoch; i++))
do
    idx=$(( i % 6 ))
    intensity=${intensities[$idx]}

    echo "====== Epoch $((i+1)) / $collect_epoch  -- using intensity: $intensity ======"

    # export environment variables so Python script can read them
    export LIGHT_INTENSITY="$intensity"
    export GIF_FLAG="$GIF_FLAG"

    # optionally, you can also pass command line args instead:
    # $PYTHON_LAUNCHER $PYTHON_SCRIPT --light_intensity $intensity --gif_flag $GIF_FLAG

    # run the python script
    $PYTHON_LAUNCHER $PYTHON_SCRIPT

    # short pause between runs
    sleep 5
done

echo "All epochs finished."