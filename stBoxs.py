import itertools
import random
import math

# ==============================
# 配置输入
# ==============================

items_cm = [
    (23.4, 17.2, 8.0),
    (10.0, 10.0, 10.0),
    (40.0, 12.0, 6.0),
    (18.0, 9.0, 5.0),
    (16.0, 14.0, 7.0),
    (22.0, 8.0, 8.0),
    (12.0, 12.0, 4.0),
]

items_cm = [
    (23.4, 17.2, 8.0),
]

# 统一单位为 mm
items = [(x * 10, y * 10, z * 10) for x, y, z in items_cm]

stBoxes = [
    (530, 290, 370),
    (530, 230, 290),
    (430, 210, 270),
    (350, 190, 230),
    (290, 170, 190),
    (260, 150, 180),
    (230, 130, 160),
    (210, 110, 140),
    (195, 105, 135),
    (175, 95, 115),
    (145, 85, 105),
    (130, 80, 90)
]


# ==============================
# 工具函数
# ==============================

def volume(dim):
    x, y, z = dim
    return x * y * z

def can_fit_single(item, box):
    """单件物品能否放入箱子（考虑旋转）"""
    for p in itertools.permutations(item):
        if all(p[i] <= box[i] for i in range(3)):
            return True
    return False


# ==============================
# 启发式装箱算法（空闲空间划分法）
# ==============================

def greedy_pack(items, box):
    """启发式装箱：按最大边排序逐个放入"""
    free_spaces = [(0, 0, 0, box[0], box[1], box[2])]  # (x,y,z,dx,dy,dz)
    items_sorted = sorted(items, key=lambda d: max(d), reverse=True)

    for item in items_sorted:
        placed = False
        for fs in free_spaces[:]:
            fx, fy, fz, fw, fh, fd = fs
            for rot in itertools.permutations(item):
                iw, ih, id_ = rot
                if iw <= fw and ih <= fh and id_ <= fd:
                    # 放入该空位
                    free_spaces.remove(fs)
                    # 切割新空间
                    free_spaces.append((fx + iw, fy, fz, fw - iw, fh, fd))
                    free_spaces.append((fx, fy + ih, fz, iw, fh - ih, fd))
                    free_spaces.append((fx, fy, fz + id_, iw, ih, fd - id_))
                    placed = True
                    break
            if placed:
                break
        if not placed:
            return False
    return True


# ==============================
# 元启发式算法：遗传 + 模拟退火
# ==============================

def genetic_pack(items, box, generations=100, pop_size=30):
    """遗传算法优化排列与旋转"""
    def random_chromosome():
        order = random.sample(range(len(items)), len(items))
        rotations = [random.choice(list(itertools.permutations(items[i]))) for i in range(len(items))]
        return order, rotations

    def fitness(order, rotations):
        seq = [rotations[i] for i in order]
        if greedy_pack(seq, box):
            return 1.0
        return 0.0

    population = [random_chromosome() for _ in range(pop_size)]
    for _ in range(generations):
        scores = [fitness(*p) for p in population]
        if any(s == 1.0 for s in scores):
            return True
        # 选择
        selected = random.choices(population, weights=[s + 0.01 for s in scores], k=pop_size)
        # 交叉 & 变异
        new_pop = []
        for i in range(pop_size):
            a, b = random.sample(selected, 2)
            order = list(a[0])
            if random.random() < 0.5:
                cut = random.randint(1, len(items) - 2)
                order[:cut] = b[0][:cut]
            rotations = [random.choice([a[1][i], b[1][i]]) for i in range(len(items))]
            if random.random() < 0.3:
                random.shuffle(order)
            new_pop.append((order, rotations))
        population = new_pop
    return False


def annealing_pack(items, box, steps=2000, temp=1.0, cooling=0.995):
    """模拟退火搜索"""
    def random_state():
        order = random.sample(range(len(items)), len(items))
        rotations = [random.choice(list(itertools.permutations(items[i]))) for i in range(len(items))]
        return order, rotations

    def energy(state):
        order, rotations = state
        seq = [rotations[i] for i in order]
        return 0 if greedy_pack(seq, box) else 1

    state = random_state()
    best = state
    best_E = energy(state)

    for _ in range(steps):
        new_state = (
            list(state[0]),
            list(state[1])
        )
        if random.random() < 0.5:
            i, j = random.sample(range(len(items)), 2)
            new_state[0][i], new_state[0][j] = new_state[0][j], new_state[0][i]
        else:
            idx = random.randint(0, len(items) - 1)
            new_state[1][idx] = random.choice(list(itertools.permutations(items[idx])))

        E = energy(new_state)
        dE = E - best_E
        if dE < 0 or math.exp(-dE / temp) > random.random():
            state = new_state
            if E < best_E:
                best, best_E = new_state, E
        temp *= cooling

        if best_E == 0:
            return True
    return False


# ==============================
# 主函数
# ==============================

def evaluate_box(items, box):
    """判断给定箱子能否装下所有物品"""
    # 体积与最大边预筛
    if sum(volume(i) for i in items) > volume(box):
        return False
    if any(not can_fit_single(i, box) for i in items):
        return False

    # 小规模问题 → 精确搜索
    if len(items) <= 3:
        if exact_pack(items, box):
            return True

    # 尝试启发式装箱
    if greedy_pack(items, box):
        return True

    if len(items) > 2:
        #print(items)
        # 尝试遗传算法
        if genetic_pack(items, box):
            print("genetic_pack")
            return True

        # 尝试模拟退火
        if annealing_pack(items, box):
            print("anneal_pack")
            return True

    return False


def find_possible_boxes(items, boxes):
    results = []
    for box in boxes:
        if evaluate_box(items, box):
            results.append(box)
    return sorted(results, key=lambda b: volume(b))

def exact_pack(items, box, max_depth=8):
    """暴力 + 剪枝搜索（适用于 ≤8 件货物）"""
    from itertools import permutations, product

    if len(items) > max_depth:
        return False

    box_sorted = tuple(sorted(box))
    items = [tuple(sorted(i)) for i in items]

    for order in permutations(items):
        # 枚举所有旋转组合
        all_rots = product(*[list(itertools.permutations(i)) for i in order])
        for rots in all_rots:
            if greedy_pack(rots, box_sorted):
                return True
    return False


# ==============================
# 主程序入口
# ==============================

if __name__ == "__main__":
    possible = find_possible_boxes(items, stBoxes)
    print("\n可装下所有货物的箱子尺寸（mm）：")
    for b in possible:
        print(b)
