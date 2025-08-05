# For TransE
CUDA_VISIBLE_DEVICES=0 python code/main.py -c \
 -b 500 -d 100 -g 15 -a 0.5 -adv -lr 0.02 \
 --neg_ratio 256 --max_steps 250000 \
 --cpu_num 24 --test_batch_size 32 \
 --use_init=0 -model TransE \
 -save models/TransE_FB15k-237 \
 --data_path data/FB15k-237 \
 --do_test 1 \
 --epochs 10 \
  --batch_size 32

# For ConvKB
CUDA_VISIBLE_DEVICES=0 python code/main.py -c \
 -b 500 -d 100 -g 15 -a 0.5 -adv -lr 0.02 \
 --neg_ratio 256 --max_steps 250000 \
 --cpu_num 24 --test_batch_size 16 \
 --use_init=0 -model ConvKB \
 -save models/ConvKB_FB15k-237 \
 --data_path data/FB15k-237 \
 --do_test 1 \
 --epochs 10 \
 --batch_size 32

# For RotatE
CUDA_VISIBLE_DEVICES=0 python code/main.py -c \
 -b 500 -d 100 -g 15 -a 0.5 -adv -lr 0.02 \
 --neg_ratio 256 --max_steps 250000 \
 --cpu_num 24 --test_batch_size 16 \
 --use_init=0 -model RotatE \
 -save models/RotatE_FB15k-237 \
 --data_path data/FB15k-237 \
 --do_test 1 \
 --epochs 10 \
 --batch_size 32