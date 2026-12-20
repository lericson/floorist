#!/bin/bash

while IFS=' ' read -r index utilization
do
    KEY=cuda:$index
    TEXT="GPU #$index ($utilization% use)"
    DEVICE_KEYS+=("$KEY")
    DEVICE_TEXT+=("$TEXT")
    DEVICE_LIST+=("$KEY" "$TEXT")
done < <(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | sed 's/,//g' | sort -k2n -k1n)

KEY=cpu
TEXT="Run on CPU"
DEVICE_KEYS+=("$KEY")
DEVICE_TEXT+=("$TEXT")
DEVICE_LIST+=("$KEY" "$TEXT")

#dialog=yes

# Switch stdout and stderr with temporary file number 3.
exec 3>&2 2>&1 1>&3-

if [[ -n $dialog ]]; then

    dialog --clear \
           --backtitle "Choose a device" \
           --title "Devices by Utilization" \
           --menu "Choose a device:" 15 40 4 \
           "${DEVICE_LIST[@]}"

    rc=$?

    clear

    exit $rc

else

    for ind in "${!DEVICE_KEYS[@]}"; do
        printf "  %d. %-10s %s\n" "$ind" "${DEVICE_KEYS[$ind]}" "${DEVICE_TEXT[$ind]}"
    done

    printf '\n'

    while true; do
        read -rp 'Select a number {0..'"${#DEVICE_KEYS[@]}"'} [0]: ' choice 2>&1
        [[ -z "$choice" ]] && choice=0
        if [[ $choice =~ ^[0-9]+$ ]]; then
            if ((0 <= choice && choice < ${#DEVICE_KEYS[@]})); then
                echo "${DEVICE_KEYS[$choice]}" >&2
                exit
            fi
        fi
    done

fi
