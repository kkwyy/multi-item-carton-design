import pandas as pd
import pickle
import os
import re

def save_rec_with_params(rec1, param_N, param_SEED, param_stoprandom, param_randomK, folder_path='pkl_data'):
    # 构建文件名，包含参数信息
    filename = f'random_N{param_N}_SEED{param_SEED}_stoprandom{param_stoprandom}_randomK{param_randomK}.pkl'
    file_path = os.path.join(folder_path, filename)
    
    # 确保目标文件夹存在，如果不存在则创建
    os.makedirs(folder_path, exist_ok=True)

    # 打开文件并将数据保存为 pkl 格式
    try:
        with open(file_path, 'wb') as f:
            pickle.dump(rec1, f)
            print(f"File saved: {file_path}")
    except Exception as e:
        print(f"Error saving file: {e}")

def load_rec_with_params(file_path):
    # 提取文件名
    filename = os.path.basename(file_path)

    # 使用正则表达式从文件名中提取参数值
    pattern = r'random_N(\d+)_SEED(\d+)_stoprandom(\d+)_randomK(\d+)\.pkl'
    match = re.match(pattern, filename)
    
    if match:
        # 提取参数值
        param_N = int(match.group(1))
        param_SEED = int(match.group(2))
        param_stoprandom = int(match.group(3))
        param_randomK = int(match.group(4))

        # 创建一个字典存储参数
        params = {
            'param_N': param_N,
            'param_SEED': param_SEED,
            'param_stoprandom': param_stoprandom,
            'param_randomK': param_randomK
        }

        # 读取 pkl 文件内容
        try:
            with open(file_path, 'rb') as f:
                rec1 = pickle.load(f)
            print(f"File loaded: {file_path}")
            return rec1, params
        except Exception as e:
            print(f"Error loading file: {e}")
            return None, None
    else:
        print("Filename format is incorrect.")
        return None, None


class SKU:
    def __init__(self, size, count, skuId):
        self.skuId = str(skuId)
        self.count = count
        size = sorted(size)
        self.a = size[0]
        self.b = size[1]
        self.c = size[2]
        self.vol = self.a * self.b * self.c
        self.boxId = -1
        self.total_vol = self.vol*self.count

    def __repr__(self):
        return self.skuId + "-" + str(self.a) + "," + str(self.b) + "," + str(self.c) + "-" + str(self.count)

    def convert_row(self):
        return (self.a, self.b, self.c, self.count, self.skuId)

    def setBoxId(self, idx):
        # 分配某个箱子给这个sku
        self.boxId = idx

class AllSKU:
    def __init__(self,df,N=1e10):
        # 读取数据框的前N项
        # N=1e10 时，默认全部读取
        self.skus = {}
        self.total_vol = 0
        for idx, row in df.iterrows():
            if idx>=N:
                break
            self.skus[str(row.skuId)] = SKU([row.a, row.b, row.c], row["count"], row.skuId)
            self.total_vol += self.skus[str(row.skuId)].vol*self.skus[str(row.skuId)].count
        self.N = len(self.skus)

    def __repr__(self):
        str1 = "total skus: "+str(len(self.skus))+", total vol(m**3): "+str(self.total_vol/1e6)
        return str1

    def datasetCopy(self,fileName = "default"):
        items = []
        if fileName == "default":
            fileName = "Data_"+str(self.N)
        for sku in self.skus:
            items.append(sku.convert_row())
        df = pd.DataFrame(items,columns=["a","b","c","count","skuId"])
        df.to_csv(fileName+".csv", index=False)