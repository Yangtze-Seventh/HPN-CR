import pandas as pd

train_csv = "/remote-home/shr/HPN-CR-main/SMILE-CR/train/train_data.csv"
val_csv = "/remote-home/shr/HPN-CR-main/SMILE-CR/val/val_data.csv"
test_csv = "/remote-home/shr/HPN-CR-main/SMILE-CR/test/test_data.csv"

# 读入三个 CSV（无表头）
df_train = pd.read_csv(train_csv, header=None)
df_val = pd.read_csv(val_csv, header=None)
df_test = pd.read_csv(test_csv, header=None)

# 直接拼接
df_all = pd.concat([df_train, df_val, df_test], axis=0)

# 保存为一个总 CSV
output_csv = "/remote-home/shr/HPN-CR-main/SMILE-CR/datasetfilelist.csv"
df_all.to_csv(output_csv, index=False, header=False)

print("合并完成:", output_csv)
