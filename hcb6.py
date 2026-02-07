import random
import copy
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

random.seed(42)
# ===================== 基础工具函数 =====================
def norm_box(dims):
    return tuple(sorted(dims, reverse=True))

def surface(b) -> int:
    L, W, H = b
    return 2 * (L*W + L*H + W*H)

def volume(b) -> int:
    L, W, H = b
    return L * W * H

@dataclass
class Order:
    id: str
    items: List[Tuple[int, int, int]]
    candidates: List[Tuple[int, int, int]]
    current_idx: int = 0
    item_vol: int = 0

    def __post_init__(self):
        self.candidates = [norm_box(b) for b in self.candidates]
        self.items = [norm_box(b) for b in self.items]
        self.item_vol = sum([volume(b) for b in self.items])

    @property
    def current_box(self):
        return self.candidates[self.current_idx]

# ===================== 核心簇类 =====================
class Cluster:
    def __init__(self, cluster_id, dims=(0, 0, 0)):
        self.id = cluster_id
        self.member_ids = set()
        self.dims = dims
        self.total_itemvols = 0

    @property
    def Q(self):
        return len(self.member_ids)

    def update_dims(self, all_orders):
        if not self.member_ids:
            self.dims = (0, 0, 0)
            self.total_itemvols = 0
            return
        boxes = [all_orders[oid].current_box for oid in self.member_ids]
        self.dims = (max(b[0] for b in boxes), 
                     max(b[1] for b in boxes), 
                     max(b[2] for b in boxes))
        self.total_itemvols = sum([all_orders[oid].item_vol for oid in self.member_ids])

    def get_unit_cost(self, alpha, beta):
        L, W, H = self.dims
        s = 2 * (L*W + L*H + W*H)
        v = L * W * H
        return alpha * s + beta * v

    def total_cost(self, alpha, beta):
        return self.Q * self.get_unit_cost(alpha, beta)
    
    def actual_cost(self, alpha, beta):
        return self.total_cost(alpha, beta) - beta * self.total_itemvols

# ===================== 执行引擎 =====================
class PackingEngine:
    def __init__(self, orders, K, alpha, beta):
        self.orders = orders  
        self.K = K
        self.alpha = alpha
        self.beta = beta
        self.clusters = []    
        self.distance_cache = {}


    def _calc_cost(self, dims, Q):
        if Q == 0: return 0.0
        L, W, H = dims
        s = 2 * (L*W + L*H + W*H)
        v = L * W * H
        return Q * (self.alpha * s + self.beta * v)

    def _get_merge_increase(self, c1, c2):
        merged_dims = (max(c1.dims[0], c2.dims[0]),
                       max(c1.dims[1], c2.dims[1]),
                       max(c1.dims[2], c2.dims[2]))
        merged_total_cost = self._calc_cost(merged_dims, c1.Q + c2.Q)
        original_total_cost = c1.total_cost(self.alpha, self.beta) + c2.total_cost(self.alpha, self.beta)
        return merged_total_cost - original_total_cost

    def _init_distance_cache(self):
        self.distance_cache = {}
        for i in range(len(self.clusters)):
            for j in range(i + 1, len(self.clusters)):
                c1, c2 = self.clusters[i], self.clusters[j]
                pair = tuple(sorted((str(c1.id), str(c2.id))))
                self.distance_cache[pair] = self._get_merge_increase(c1, c2)

    def _update_distance_cache(self, new_cluster, removed_ids):
        keys_to_del = [k for k in self.distance_cache.keys() if any(cid in k for cid in removed_ids)]
        for k in keys_to_del:
            del self.distance_cache[k]
        for other in self.clusters:
            if other.id != new_cluster.id:
                pair = tuple(sorted((str(new_cluster.id), str(other.id))))
                self.distance_cache[pair] = self._get_merge_increase(new_cluster, other)

    def global_rematch(self):
        unit_costs = {c.id: self._calc_cost(c.dims, 1) for c in self.clusters}
        new_assignments = {c.id: set() for c in self.clusters}
        
        for oid, order in self.orders.items():
            best_cid, min_unit_cost = None, float('inf')
            for c in self.clusters:
                if (order.current_box[0] <= c.dims[0] and 
                    order.current_box[1] <= c.dims[1] and 
                    order.current_box[2] <= c.dims[2]):
                    if unit_costs[c.id] < min_unit_cost:
                        min_unit_cost = unit_costs[c.id]
                        best_cid = c.id
            if best_cid is not None:
                new_assignments[best_cid].add(oid)
        
        for c in self.clusters:
            c.member_ids = new_assignments[c.id]

    def merge_to_K(self, verbose=0):
        self._init_distance_cache()
        while len(self.clusters) > self.K:
            if not self.distance_cache: break
            best_pair = min(self.distance_cache, key=self.distance_cache.get)
            cost_inc = self.distance_cache[best_pair]
            
            c1 = next(c for c in self.clusters if str(c.id) == best_pair[0])
            c2 = next(c for c in self.clusters if str(c.id) == best_pair[1])
            
            if verbose >= 2:
                print(f"      [Merge] Combine Cluster({c1.id}, Q={c1.Q}) & Cluster({c2.id}, Q={c2.Q}) | Cost Inc: +{cost_inc:.2f}")

            new_id = f"m{random.randint(0,9999)}"
            new_cluster = Cluster(new_id)
            new_cluster.member_ids = c1.member_ids | c2.member_ids
            new_cluster.update_dims(self.orders)
            
            removed_ids = {c1.id, c2.id}
            self.clusters = [c for c in self.clusters if c.id not in removed_ids]
            self.clusters.append(new_cluster)
            self._update_distance_cache(new_cluster, removed_ids)

    def update_dims(self):
        for c in self.clusters:
            c.update_dims(self.orders)


    def get_total_cost(self, whether_actual=False):
        if whether_actual:
            return sum(c.actual_cost(self.alpha, self.beta) for c in self.clusters)
        return sum(c.total_cost(self.alpha, self.beta) for c in self.clusters)

    def take_snapshot(self):
        return copy.deepcopy(self.clusters)
    

    def restore_snapshot(self, snapshot):
        self.clusters = snapshot
        self.distance_cache = {}

# ===================== 优化器 =====================
class TabuOptimizer:
    def __init__(self, engine, tabu_size=15):
        self.engine = engine
        self.tabu_list = []
        self.tabu_size = tabu_size
        self.adjustable_order_ids = [oid for oid, o in engine.orders.items() if len(o.candidates) > 1]
        self.best_overall_cost = float('inf')
        self.best_config = {}
        self.best_clusters = []
        self.current_iter = 0
        self.iter_costs = []

    def solve(self, max_iter=20, verbose=1):
        """
        verbose=1: 记录迭代进度
        verbose=2: 记录详细扰动和合并过程
        """
        if not self.adjustable_order_ids: return

        for i in range(max_iter):
            self.current_iter = i+1
            available = [oid for oid in self.adjustable_order_ids if oid not in self.tabu_list]
            if not available: available = self.adjustable_order_ids
            
            target_id = random.choice(available)
            target_order = self.engine.orders[target_id]
            
            if verbose >= 1:
                print(f"\n>>> Iteration {i} | Target Order: {target_id} | Candidates: {len(target_order.candidates)}")

            best_cand_idx = target_order.current_idx
            min_iter_cost = float('inf')
            original_idx = target_order.current_idx
            
            # 试算所有候选
            for cand_idx in range(len(target_order.candidates)):
                if verbose >= 2:
                    print(f"   --- Testing Candidate {cand_idx} {target_order.candidates[cand_idx]} ---")
                
                snapshot = self.engine.take_snapshot()
                target_order.current_idx = cand_idx
                self._run_trial_cycle(target_id, verbose=verbose)
                
                cost = self.engine.get_total_cost()
                if verbose >= 2:
                    print(f"   Result Cost for Cand {cand_idx}: {cost:.2f}")

                if cost < min_iter_cost:
                    min_iter_cost = cost
                    best_cand_idx = cand_idx
                self.engine.restore_snapshot(snapshot)

            # 执行最优切换
            if verbose >= 1:
                print(f"   Decision: Switch {target_id} to Candidate {best_cand_idx} (Best Cost: {min_iter_cost:.2f})")
            
            target_order.current_idx = best_cand_idx
            self._run_trial_cycle(target_id, verbose=0) # 最终执行不再重复打印细节
            
            final_cost = self.engine.get_total_cost()
            self.iter_costs.append(final_cost)
            if final_cost < self.best_overall_cost:
                self.best_overall_cost = final_cost
                self.best_config = {oid: o.current_idx for oid, o in self.engine.orders.items()}
                self.best_clusters = self.engine.take_snapshot()
                if verbose >= 1:
                    print(f"*** NEW GLOBAL BEST: {final_cost:.2f} ***")

            self.tabu_list.append(target_id)
            if len(self.tabu_list) > self.tabu_size: self.tabu_list.pop(0)

    def _run_trial_cycle(self, target_id, verbose=0):
        order = self.engine.orders[target_id]
        temp_cl_id = f"T_{random.randint(0,999)}"
        temp_cl = Cluster(temp_cl_id, dims=order.current_box)
        temp_cl.member_ids.add(target_id)
        
        self.engine.clusters.append(temp_cl)
        
        if verbose >= 2:
            print(f"      [Rematch] Injecting Temp Cluster {temp_cl_id} with size {order.current_box}")
            
        self.engine.global_rematch()
        
        for c in self.engine.clusters: 
            c.update_dims(self.engine.orders)
            
        self.engine.merge_to_K(verbose=verbose)

# ===================== 测试运行 =====================
def run_test_cases():
    ALPHA, BETA = 0.0005, 0.0003
    K_TARGET = 3

    print(">>> Initializing Test Data...")
    orders_data = {}
    for i in range(10): # 减少订单量以便清晰观察打印
        oid = f"Order_{i}"
        candidates = [
            (random.randint(20, 30), random.randint(20, 30), random.randint(20, 30)),
            (25, 25, 10)
        ]
        orders_data[oid] = Order(oid, [(10,10,10)], candidates)

    for o in orders_data.values(): o.current_idx = 0

    engine = PackingEngine(orders_data, K=K_TARGET, alpha=ALPHA, beta=BETA)
    
    # 初始聚类
    for oid in orders_data:
        c = Cluster(f"i_{oid}")
        c.member_ids.add(oid)
        c.update_dims(orders_data)
        engine.clusters.append(c)
    engine.merge_to_K(verbose=0)
    
    print(f"Initial Cost: {engine.get_total_cost():.2f}")
    
    # 运行优化器
    optimizer = TabuOptimizer(engine, tabu_size=3)
    
    # 你可以修改 verbose=2 来查看最细致的信息
    optimizer.solve(max_iter=5, verbose=2) 

if __name__ == "__main__":
    run_test_cases()