export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=memory.free,index \
                --format=csv,nounits,noheader \
                | sort -t ',' -k1,1nr -k2,2n \
                | head -1 \
                | awk '{ print $NF }')
python train_net.py --first-config-file configs/ContactHands.yaml --eval-only