# python -u train.py > acc_128_batch_norm.txt
# python -u train.py --no_batch_norm > acc_128_no_batch_norm.txt
python -u train.py --feat_vec_size 64 > acc_64_batch_norm.txt
# python -u train.py --feat_vec_size 64  --no_batch_norm  > acc_64_no_batch_norm.txt
python -u train.py --feat_vec_size 256 > acc_256_batch_norm.txt
# python -u train.py --feat_vec_size 256  --no_batch_norm  > acc_256_no_batch_norm.txt