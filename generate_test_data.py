import random
import json
from typing import List, Dict, Set

def categorize_orders(order_dict: Dict) -> Dict[str, List[str]]:
    """将订单分类为单商品和多商品订单"""
    single_product_orders = []
    multi_product_orders = []
    
    for order_id, products in order_dict.items():
        if len(products) > 1:
            multi_product_orders.append(order_id)
        else:
            single_product_orders.append(order_id)
    
    categorized = {
        'single_product_orders': single_product_orders,
        'multi_product_orders': multi_product_orders,
        'total_orders': len(order_dict),
        'single_count': len(single_product_orders),
        'multi_count': len(multi_product_orders)
    }
    
    return categorized

def save_categorized_orders(categorized: Dict, filename: str = 'categorized_orders.json'):
    """保存分类后的订单ID到文件"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(categorized, f, indent=2, ensure_ascii=False)
    print(f"分类订单已保存到 {filename}")
    print(f"单商品订单数: {categorized['single_count']}")
    print(f"多商品订单数: {categorized['multi_count']}")
    print(f"总订单数: {categorized['total_orders']}")

def sample_instance_with_seed(
    single_orders: List[str],
    multi_orders: List[str],
    sample_size: int,
    instance_seed: int,
    ensure_multi: bool = True
) -> List[str]:
    """
    根据随机种子采样一个实例
    
    参数:
    - single_orders: 单商品订单列表
    - multi_orders: 多商品订单列表
    - sample_size: 需要采样的订单数
    - instance_seed: 随机种子
    - ensure_multi: 是否确保至少一个多商品订单
    
    返回:
    - 采样的order_id列表
    """
    # 设置随机种子
    random.seed(instance_seed)
    
    sampled_orders = []
    
    # 步骤1: 如果确保有多商品订单，先采样一个
    if ensure_multi and multi_orders:
        if len(multi_orders) > 0:
            # 从多商品订单中随机选一个
            multi_order = random.choice(multi_orders)
            sampled_orders.append(multi_order)
    
    # 步骤2: 计算还需要采样的数量
    remaining_needed = sample_size - len(sampled_orders)
    
    if remaining_needed <= 0:
        return sampled_orders[:sample_size]  # 如果已经够了，直接返回
    
    # 步骤3: 合并单商品和多商品订单（排除已经选中的）
    all_available_orders = single_orders.copy()
    
    # 添加多商品订单（排除已选中的）
    if ensure_multi and multi_orders:
        remaining_multi = [o for o in multi_orders if o not in sampled_orders]
        all_available_orders.extend(remaining_multi)
    else:
        all_available_orders.extend(multi_orders)
    
    # 确保有足够的订单可供采样
    if len(all_available_orders) < remaining_needed:
        print(f"警告: 可用订单数({len(all_available_orders)}) < 需要数({remaining_needed})")
        # 如果不够，允许重复采样（虽然这种情况很少）
        additional_orders = random.choices(all_available_orders, k=remaining_needed)
    else:
        # 不放回均匀抽样
        additional_orders = random.sample(all_available_orders, remaining_needed)
    
    # 合并结果
    sampled_orders.extend(additional_orders)
    
    # 验证采样结果
    actual_multi_count = sum(1 for order in sampled_orders if order in set(multi_orders))
    if ensure_multi and actual_multi_count == 0:
        print(f"警告: 实例未包含多商品订单，种子: {instance_seed}")
    
    return sampled_orders

def generate_all_instances(
    order_dict: Dict,
    sample_sizes: List[int],
    instances_per_size: int = 10,
    base_seed: int = 42,
    output_file: str = 'sampled_instances.json'
) -> Dict:
    """
    生成所有规模的实例
    
    参数:
    - order_dict: 原始订单字典
    - sample_sizes: 采样规模列表
    - instances_per_size: 每个规模的实例数
    - base_seed: 基础随机种子
    - output_file: 输出文件名
    
    返回:
    - 包含所有实例的字典
    """
    # 步骤1: 分类订单
    print("步骤1: 分类订单...")
    categorized = categorize_orders(order_dict)
    
    # 步骤2: 保存分类结果
    save_categorized_orders(categorized, 'categorized_orders.json')
    
    single_orders = categorized['single_product_orders']
    multi_orders = categorized['multi_product_orders']
    
    # 步骤3: 生成所有实例
    print("\n步骤3: 生成所有实例...")
    all_instances = {}
    
    for size in sample_sizes:
        print(f"\n生成规模 {size} 的实例...")
        
        # 检查是否有足够的订单
        total_available = len(single_orders) + len(multi_orders)
        if size > total_available:
            print(f"  跳过: 需要 {size} 个订单，但只有 {total_available} 个可用订单")
            continue
        
        size_instances = []
        
        for instance_idx in range(instances_per_size):
            # 为每个实例创建独立的种子
            # 使用 base_seed + size * 10000 + instance_idx * 100 确保唯一性
            instance_seed = base_seed + size * 10000 + (instance_idx + 1) * 100
            
            # 采样实例
            sampled_orders = sample_instance_with_seed(
                single_orders=single_orders,
                multi_orders=multi_orders,
                sample_size=size,
                instance_seed=instance_seed,
                ensure_multi=True
            )
            
            # 收集实例信息
            instance_info = {
                'instance_id': f"size_{size}_inst_{instance_idx+1}",
                'size': size,
                'seed': instance_seed,
                'sampled_orders': sampled_orders,
                #'order_count': len(sampled_orders),
                'multi_order_count': sum(1 for order in sampled_orders if order in set(multi_orders))
            }
            
            size_instances.append(instance_info)
            
            # 进度显示
            if (instance_idx + 1) % 5 == 0:
                print(f"  已生成 {instance_idx+1}/{instances_per_size} 个实例")
        
        all_instances[size] = size_instances
        
        # 打印统计信息
        multi_counts = [inst['multi_order_count'] for inst in size_instances]
        avg_multi = sum(multi_counts) / len(multi_counts)
        print(f"  完成: {len(size_instances)} 个实例，平均多商品订单数: {avg_multi:.2f}")
    
    # 步骤4: 保存所有实例
    print(f"\n步骤4: 保存实例到 {output_file}...")
    
    # 整理输出结构
    output_data = {
        'metadata': {
            'base_seed': base_seed,
            'instances_per_size': instances_per_size,
            'sample_sizes': sample_sizes,
            'total_categories': {
                'single_orders': len(single_orders),
                'multi_orders': len(multi_orders),
                'total_orders': len(single_orders) + len(multi_orders)
            }
        },
        'instances': all_instances
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"完成! 共生成 {sum(len(instances) for instances in all_instances.values())} 个实例")
    
    return output_data

def analyze_generated_instances(data: Dict):
    """分析生成的实例数据"""
    print("\n" + "="*50)
    print("实例数据分析")
    print("="*50)
    
    metadata = data['metadata']
    instances = data['instances']
    
    print(f"基础种子: {metadata['base_seed']}")
    print(f"每个规模实例数: {metadata['instances_per_size']}")
    print(f"采样规模: {metadata['sample_sizes']}")
    print(f"总订单数: {metadata['total_categories']['total_orders']}")
    print(f"单商品订单: {metadata['total_categories']['single_orders']}")
    print(f"多商品订单: {metadata['total_categories']['multi_orders']}")
    
    print("\n各规模实例统计:")
    print("-"*40)
    print(f"{'规模':<10} {'实例数':<10} {'平均多订单数':<15} {'总订单数':<10}")
    print("-"*40)
    
    for size, size_instances in instances.items():
        if size_instances:
            multi_counts = [inst['multi_order_count'] for inst in size_instances]
            avg_multi = sum(multi_counts) / len(multi_counts)
            total_orders = sum(inst['order_count'] for inst in size_instances)
            print(f"{size:<10} {len(size_instances):<10} {avg_multi:<15.2f} {total_orders:<10}")
    
    # 检查是否所有实例都有多商品订单
    all_have_multi = all(
        inst['multi_order_count'] > 0
        for size_instances in instances.values()
        for inst in size_instances
    )
    
    if all_have_multi:
        print("\n✓ 所有实例都包含至少一个多商品订单")
    else:
        print("\n⚠ 警告: 有实例不包含多商品订单")

# 主程序
if __name__ == "__main__":
    # 示例数据 - 替换为你的实际 order_dict
    # ---------------------- 第三步：从pickle文件读取字典 ----------------------
    import json
    import pickle

    def load_valid_keys_from_json(json_file):
        """从JSON文件加载非null的key"""
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 筛选value不为null的key
        valid_keys = {key for key, value in data.items() if value is not None}
        return valid_keys

    def load_dict_from_pickle(pickle_file):
        """从pickle文件加载字典"""
        with open(pickle_file, 'rb') as f:
            return pickle.load(f)

    # 1. 从JSON文件加载有效key
    valid_keys = load_valid_keys_from_json("order_box_results.json")
    print(f"从JSON中找到的有效key数量: {len(valid_keys)}")

    # 2. 从pickle文件加载原始字典
    raw_order_dict = load_dict_from_pickle("order_dict.pkl")
    print(f"原始pickle字典长度: {len(raw_order_dict)}")

    # 3. 过滤字典，只保留key在valid_keys中的项
    order_dict = {key: value for key, value in raw_order_dict.items() if key in valid_keys}

    print(f"过滤后字典长度: {len(order_dict)}")
    exit()
    # 定义采样规模（根据你的数据量调整）
    #sample_sizes = [5, 10, 20, 30, 40, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    sample_sizes = [250, 750, 1250, 1500, 1750, 2000]
    #sample_sizes = [5, 10, 20, 30,]
    # 过滤掉超过总订单数的规模
    total_orders = len(order_dict)
    sample_sizes = [size for size in sample_sizes if size <= total_orders]
    
    print(f"总订单数: {total_orders}")
    print(f"将生成的采样规模: {sample_sizes}")
    
    # 生成所有实例
    result = generate_all_instances(
        order_dict=order_dict,
        sample_sizes=sample_sizes,
        instances_per_size=10,
        base_seed=42,
        output_file='sampled_instances_final12.json'
    )
    
    # 分析结果
    analyze_generated_instances(result)
    
    # 验证前几个实例
    print("\n" + "="*50)
    print("验证前3个实例:")
    print("="*50)
    
    first_size = sample_sizes[0] if sample_sizes else None
    if first_size and first_size in result['instances']:
        for i, instance in enumerate(result['instances'][first_size][:3]):
            print(f"\n实例 {i+1}:")
            print(f"  ID: {instance['instance_id']}")
            print(f"  规模: {instance['size']}")
            print(f"  种子: {instance['seed']}")
            #print(f"  订单数: {instance['order_count']}")
            print(f"  多商品订单数: {instance['multi_order_count']}")
            print(f"  前5个订单ID: {instance['sampled_orders'][:5]}")